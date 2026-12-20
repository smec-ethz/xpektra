# Copyright (C) 2025 ETH Zurich (SMEC)
#
# This file is part of xpektra.
#
# xpektra is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# xpektra is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with xpektra.  If not, see <https://www.gnu.org/licenses/>.

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.sharding import NamedSharding
from jax.typing import DTypeLike

from xpektra import linalg
from xpektra.extension import (
    ExtensionKind,
    extend_1d,
    get_extension_kind,
    images_1d,
    restrict_1d,
    weights_1d,
)
from xpektra.solution_space import SolutionSpace
from xpektra.space import SpectralSpace

__all__ = [
    "BulkGreenOperator",
    "SurfaceGreenOperator",
]

type ResidualFn = Callable[[Array], Array]

_AXIS_MAP = {"x": 0, "y": 1, "z": 2}


def _resolve_axis(axis: str | int, ndim: int) -> int:
    ax_idx = _AXIS_MAP[axis] if isinstance(axis, str) else int(axis)
    if not (0 <= ax_idx < ndim):
        raise ValueError(f"Axis {axis!r} out of range for {ndim}D space.")
    return ax_idx


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _GenericSymbol:
    """Full Fourier-space inverse symbol ``G_hat`` of shape ``(*spatial, d, d)``."""

    G_hat: Array

    @jax.jit
    def apply_hat(self, r_hat: Array) -> Array:
        return linalg.contract("...ij,...j->...i", self.G_hat, r_hat)

    def symbol_column(self, col: int) -> Array:
        return self.G_hat[..., :, col]

    def astype(self, dtype: DTypeLike) -> "_GenericSymbol":
        complex_dtype = jnp.result_type(jnp.dtype(dtype), 1j)
        return _GenericSymbol(G_hat=self.G_hat.astype(complex_dtype))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _IsotropicSymbol:
    """Matrix-free isotropic Fourier-space inverse symbol."""

    g: Array
    h: Array
    alpha: Array
    ok: Array
    lam0: Array
    mu0: Array
    rtol: float = field(default=1e-12, metadata={"static": True})

    @jax.jit
    def apply_hat(self, r_hat: Array) -> Array:
        g, h = self.g, self.h
        gg = linalg.contract("...i,...i->...", g, g)
        hh = linalg.contract("...i,...i->...", h, h)
        gh = linalg.contract("...i,...i->...", g, h)

        a = self.alpha / (self.lam0 + self.mu0)
        s11, s22, s12 = a + gg, a + hh, gh
        det = s11 * s22 - s12 * s12

        p = linalg.contract("...i,...i->...", g, r_hat)
        q = linalg.contract("...i,...i->...", h, r_hat)
        c1 = (s22 * p - s12 * q) / det
        c2 = (s11 * q - s12 * p) / det

        z_hat = (r_hat - c1[..., None] * g - c2[..., None] * h) / self.alpha[..., None]
        return jnp.where(self.ok[..., None], z_hat, 0.0)

    def symbol_column(self, col: int) -> Array:
        e_col = jnp.zeros(self.g.shape, dtype=self.g.dtype).at[..., col].set(1.0)
        return self.apply_hat(e_col)

    def astype(self, dtype: DTypeLike) -> "_IsotropicSymbol":
        real_dtype = jnp.dtype(dtype)
        return _IsotropicSymbol(
            g=self.g.astype(real_dtype),
            h=self.h.astype(real_dtype),
            alpha=self.alpha.astype(real_dtype),
            ok=self.ok,
            lam0=self.lam0.astype(real_dtype),
            mu0=self.mu0.astype(real_dtype),
            rtol=self.rtol,
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class BulkGreenOperator:
    """Shift-invariant (or mirror-adapted) bulk Green operator ``G = K_0^{-1}``.

    Handles both periodic and non-periodic ``SolutionSpace``s under one type,
    and supports both generic (``from_residual``) and matrix-free isotropic
    (``from_isotropic``) Fourier symbols.
    """

    _symbol: _GenericSymbol | _IsotropicSymbol
    solution_space: SolutionSpace = field(metadata={"static": True})
    scale: float = field(default=1.0, metadata={"static": True})
    is_adapted: bool = field(default=False, metadata={"static": True})
    is_single_scalar: bool = field(default=False, metadata={"static": True})
    sharding: NamedSharding | None = field(default=None, metadata={"static": True})
    dtype: DTypeLike | None = field(default=None, metadata={"static": True})

    @property
    def space(self) -> SpectralSpace:
        """The underlying ``SpectralSpace``."""
        return self.solution_space.space

    @property
    def d(self) -> int:
        """Total components per node."""
        return self.solution_space.nb_components

    @property
    def G_hat(self) -> Array:
        """The Fourier-space Green symbol ``(*spatial, d, d)`` for generic operators."""
        if isinstance(self._symbol, _GenericSymbol):
            return self._symbol.G_hat
        raise AttributeError(
            f"{type(self).__name__} with isotropic symbol has no G_hat attribute."
        )

    def apply_hat(self, r_hat: Array) -> Array:
        """Apply the Fourier-space Green symbol to ``r_hat``."""
        return self._symbol.apply_hat(r_hat)

    def symbol_column(self, col: int) -> Array:
        """Return column ``col`` of the extended-grid Fourier symbol, shape ``(*freq, d)``."""
        return self._symbol.symbol_column(col)

    def in_fourier(self) -> Callable[[Array], Array]:
        """Return a pytree callable applying the Green symbol directly in Fourier space."""
        return jax.tree_util.Partial(type(self._symbol).apply_hat, self._symbol)

    def _apply_periodic(self, r_in: Array) -> Array:
        is_flat = r_in.ndim == 1
        canonical_shape = self.solution_space.canonical_shape
        r = r_in.reshape(canonical_shape)
        if self.sharding is not None:
            r = jax.reshard(r, self.sharding)
        if self.dtype is not None:
            r = r.astype(self.dtype)
        r_hat = self.solution_space.space.transform.forward(r)
        out = self.solution_space.space.transform.inverse(self.apply_hat(r_hat)).real
        if self.dtype is not None:
            out = out.astype(r_in.dtype)
        if is_flat:
            return out.reshape(-1)
        if (
            self.is_single_scalar
            and r_in.shape == self.solution_space.node_shape
        ):
            return out[..., 0]
        return out

    @jax.jit
    def __call__(self, r: Array) -> Array:
        """Apply ``G`` to a physical-space (or extended-space) residual."""
        if not self.is_adapted:
            return self._apply_periodic(r)

        is_flat = r.ndim == 1
        if is_flat:
            r_arr = r.reshape(self.solution_space.shape)
        elif self.is_single_scalar and r.shape == self.solution_space.node_shape:
            r_arr = r[..., None]
        else:
            r_arr = r

        r_masked = self.solution_space.apply_mask(r_arr)
        r_scaled = self.solution_space.apply_inv_weights(r_masked)
        r_ext_state = self.solution_space.primal_to_extended(r_scaled)

        if len(self.solution_space.fields) == 1:
            (r_ext,) = r_ext_state
            z_ext = self._apply_periodic(r_ext)
            z_phys = self.solution_space.dual_to_physical(z_ext)
        else:
            r_ext_stacked = jnp.concatenate(
                [
                    getattr(r_ext_state, name).reshape(
                        self.solution_space.space.extended_shape + (-1,)
                    )
                    for name in self.solution_space.fields
                ],
                axis=-1,
            )
            z_ext_stacked = self._apply_periodic(r_ext_stacked)
            z_phys = self.solution_space.dual_to_physical(z_ext_stacked)

        z_scaled = self.scale * self.solution_space.apply_inv_weights(z_phys)
        z_out = self.solution_space.apply_mask(z_scaled)

        if is_flat:
            return z_out.reshape(-1)
        if self.is_single_scalar and r.shape == self.solution_space.node_shape:
            return z_out[..., 0]
        return z_out

    @classmethod
    def from_residual(
        cls,
        residual_ref_fn: ResidualFn,
        solution_space: SolutionSpace,
        rtol: float = 1e-12,
        sharding: NamedSharding | None = None,
        dtype: DTypeLike | None = None,
    ) -> "BulkGreenOperator":
        """Build a generic bulk Green operator from ``d`` impulse responses of ``residual_ref_fn``."""
        nb_comp = solution_space.nb_components
        space = solution_space.space
        canonical_shape = solution_space.canonical_shape
        zero_node = (0,) * len(space.extended_shape)
        complex_dtype = (
            jnp.result_type(jnp.dtype(dtype), 1j) if dtype is not None else None
        )

        def _reshard(arr: Array) -> Array:
            if sharding is not None:
                return jax.reshard(arr, sharding)
            return arr

        @jax.jit
        def _impulse_column(comp_idx: Array) -> Array:
            u_ref = _reshard(jnp.zeros(canonical_shape)).reshape(-1)
            seed_i = _reshard(
                jnp.zeros(canonical_shape).at[zero_node + (comp_idx,)].set(1.0)
            )
            K_ref_i = jax.jvp(residual_ref_fn, (u_ref,), (seed_i.reshape(-1),))[1]
            K_ref_i_field = _reshard(K_ref_i.reshape(canonical_shape))
            return space.transform.forward(K_ref_i_field)

        columns = [_impulse_column(jnp.asarray(i)) for i in range(nb_comp)]

        if nb_comp <= 3:

            @jax.jit
            def _invert_fast(*cols: Array) -> tuple[Array, Array, Array, Array]:
                K_hat = jnp.stack(cols, axis=-1)
                scale = jnp.sqrt(jnp.sum(jnp.abs(K_hat) ** 2, axis=(-2, -1)))
                ok = scale > rtol * jnp.max(scale)
                eye = jnp.eye(nb_comp, dtype=K_hat.dtype)
                K_safe = jnp.where(ok[..., None, None], K_hat, eye)
                G_inv = linalg.inv(K_safe)
                finite_ok = ok & jnp.all(jnp.isfinite(G_inv), axis=(-2, -1))
                G_hat = jnp.where(finite_ok[..., None, None], G_inv, 0.0)
                all_ok = jnp.all(finite_ok | ~ok)
                if complex_dtype is not None:
                    G_hat = G_hat.astype(complex_dtype)
                return G_hat, ok, finite_ok, all_ok

            @jax.jit
            def _patch_pinv(
                G_hat_in: Array, ok: Array, finite_ok: Array, *cols: Array
            ) -> Array:
                K_hat = jnp.stack(cols, axis=-1)
                G_pinv = jnp.linalg.pinv(K_hat, rcond=rtol)
                if complex_dtype is not None:
                    G_pinv = G_pinv.astype(complex_dtype)
                return jnp.where(
                    finite_ok[..., None, None],
                    G_hat_in,
                    jnp.where(ok[..., None, None], G_pinv, 0.0),
                )

            G_hat, ok, finite_ok, all_ok = _invert_fast(*columns)
            if not bool(all_ok):
                G_hat = _patch_pinv(G_hat, ok, finite_ok, *columns)
            del ok, finite_ok
        else:

            @jax.jit
            def _invert_pinv(*cols: Array) -> Array:
                K_hat = jnp.stack(cols, axis=-1)
                scale = jnp.sqrt(jnp.sum(jnp.abs(K_hat) ** 2, axis=(-2, -1)))
                ok = scale > rtol * jnp.max(scale)
                G_hat = jnp.where(
                    ok[..., None, None], jnp.linalg.pinv(K_hat, rcond=rtol), 0.0
                )
                if complex_dtype is not None:
                    G_hat = G_hat.astype(complex_dtype)
                return G_hat

            G_hat = _invert_pinv(*columns)

        del columns

        is_adapted = bool(space.non_periodic_axes)
        is_single_scalar = (
            len(solution_space.fields) == 1
            and next(iter(solution_space.fields.values())).shape == ()
        )
        return cls(
            _symbol=_GenericSymbol(G_hat=G_hat),
            solution_space=solution_space,
            scale=float(2 ** len(space.non_periodic_axes)) if is_adapted else 1.0,
            is_adapted=is_adapted,
            is_single_scalar=is_single_scalar,
            sharding=sharding,
            dtype=dtype,
        )

    @classmethod
    def from_isotropic(
        cls,
        scheme,
        lam0: Array | float,
        mu0: Array | float,
        solution_space: SolutionSpace,
        rtol: float = 1e-12,
        sharding: NamedSharding | None = None,
        dtype: DTypeLike | None = None,
    ) -> "BulkGreenOperator":
        """Build a matrix-free isotropic elasticity bulk Green operator.

        Uses ``scheme.gradient_operator[..., 0, :]`` (quadrature point 0 only),
        so it is exact for 1-point schemes (``Quad1RScheme``, ``Hex1RScheme``,
        ``FourierScheme``) and an approximate preconditioner for multi-point
        schemes (``QuadFullScheme``, ``Tetra2Scheme``, ``HexFullScheme``).
        """
        a1 = scheme.gradient_operator[..., 0, :]
        g, h = a1.real, a1.imag
        cell_volume = scheme.space.cell_volume
        lam0_v, mu0_v = cell_volume * jnp.asarray(lam0), cell_volume * jnp.asarray(mu0)

        gg = linalg.contract("...i,...i->...", g, g)
        hh = linalg.contract("...i,...i->...", h, h)
        alpha = mu0_v * (gg + hh)
        ok = alpha > rtol * jnp.max(alpha)
        alpha = jnp.where(ok, alpha, 1.0)

        if dtype is not None:
            real_dtype = jnp.dtype(dtype)
            g = g.astype(real_dtype)
            h = h.astype(real_dtype)
            alpha = alpha.astype(real_dtype)
            lam0_v = lam0_v.astype(real_dtype)
            mu0_v = mu0_v.astype(real_dtype)

        space = solution_space.space
        is_adapted = bool(space.non_periodic_axes)
        is_single_scalar = (
            len(solution_space.fields) == 1
            and next(iter(solution_space.fields.values())).shape == ()
        )
        return cls(
            _symbol=_IsotropicSymbol(
                g=g, h=h, alpha=alpha, ok=ok, lam0=lam0_v, mu0=mu0_v, rtol=rtol
            ),
            solution_space=solution_space,
            scale=float(2 ** len(space.non_periodic_axes)) if is_adapted else 1.0,
            is_adapted=is_adapted,
            is_single_scalar=is_single_scalar,
            sharding=sharding,
            dtype=dtype,
        )


def _extract_face_metadata(
    V: SolutionSpace,
    ax_idx: int,
    plane_idx: int,
    components: tuple[int, ...],
) -> tuple[Array, Array, tuple[tuple[ExtensionKind | None, ...], ...]]:
    """Extract free_face, w_inv_face, and tangential extension kinds for a plane."""
    sp = V.space
    ndim = sp.dim
    tan_axes = [d for d in range(ndim) if d != ax_idx]

    free_mask = V.apply_mask(jnp.ones(V.shape, dtype=jnp.float64)) > 0.5
    w_inv_all = V.apply_inv_weights(jnp.ones(V.shape, dtype=jnp.float64))

    free_faces = []
    w_inv_faces = []
    tan_ext_kinds: list[tuple[ExtensionKind | None, ...]] = []
    for c in components:
        sl = [slice(None)] * (ndim + 1)
        sl[ax_idx] = plane_idx
        sl[-1] = c
        sl_t = tuple(sl)
        free_faces.append(free_mask[sl_t])
        w_inv_faces.append(w_inv_all[sl_t])
        tan_ext_kinds.append(
            tuple(
                None
                if d not in sp.non_periodic_axes
                else get_extension_kind(V.get_channel_bc(c, d))
                for d in tan_axes
            )
        )

    return (
        jnp.stack(free_faces, axis=-1),
        jnp.stack(w_inv_faces, axis=-1),
        tuple(tan_ext_kinds),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SurfaceGreenOperator:
    """Shift-invariant / mirror-folded surface Green operator ``S = B G B^T``.

    Owns the tangential Fourier symbol ``g_hat`` and applies the exact surface
    action via tangential FFTs + ``xpektra.extension`` mirror rules. Holds no
    reference to any 3D bulk operator, so the same object powers:
      - ``SurfaceWoodbury`` (matrix-free tangential-FFT CG or dense Cholesky)
      - Standalone 2D FFT-BEM contact / planar crack BIEM
      - Analytical Boussinesq-Cerruti / layered-slab surface kernels
    """

    g_hat: Array
    free_face: Array
    w_inv_face: Array

    scale: float = field(metadata={"static": True})
    tan_ext_shape: tuple[int, ...] = field(metadata={"static": True})
    tan_ext_kinds: tuple[tuple[ExtensionKind | None, ...], ...] = field(
        metadata={"static": True}
    )
    components: tuple[int, ...] = field(metadata={"static": True})
    free_face_src: Array | None = None
    w_inv_face_src: Array | None = None
    dtype: DTypeLike | None = field(default=None, metadata={"static": True})

    def astype(self, dtype: DTypeLike) -> "SurfaceGreenOperator":
        """Cast ``g_hat`` and ``w_inv_face`` (and ``w_inv_face_src``) to ``dtype``."""
        real_dtype = jnp.dtype(dtype)
        complex_dtype = jnp.result_type(real_dtype, 1j)
        return replace(
            self,
            g_hat=self.g_hat.astype(complex_dtype),
            w_inv_face=self.w_inv_face.astype(real_dtype),
            w_inv_face_src=(
                None
                if self.w_inv_face_src is None
                else self.w_inv_face_src.astype(real_dtype)
            ),
            dtype=dtype,
        )

    def _extend_comp(
        self, v_face: Array, kinds: tuple[ExtensionKind | None, ...]
    ) -> Array:
        arr = v_face
        for k, kind in enumerate(kinds):
            if kind is not None:
                arr = extend_1d(arr, kind, axis=k)
        return arr

    def _restrict_comp(
        self, y_ext: Array, kinds: tuple[ExtensionKind | None, ...]
    ) -> Array:
        arr = y_ext
        for k in reversed(range(len(kinds))):
            kind = kinds[k]
            if kind is not None:
                arr = restrict_1d(arr, kind, axis=k)
        return arr

    @jax.jit
    def apply(self, v_face: Array) -> Array:
        """Apply ``S @ v_face`` on ``(*tan_phys_shape, n_comp)`` via tangential FFT."""
        in_dtype = v_face.dtype
        v_in = v_face if self.dtype is None else v_face.astype(self.dtype)
        free_in = self.free_face if self.free_face_src is None else self.free_face_src
        w_inv_in = (
            self.w_inv_face if self.w_inv_face_src is None else self.w_inv_face_src
        )
        v_w = jnp.where(free_in, w_inv_in * v_in, 0.0)
        tan_axes = tuple(range(len(self.tan_ext_shape)))
        v_hat = jnp.stack(
            [
                jnp.fft.rfftn(
                    self._extend_comp(v_w[..., j], self.tan_ext_kinds[j]),
                    axes=tan_axes,
                )
                for j in range(len(self.components))
            ],
            axis=-1,
        )
        y_hat = linalg.contract("...ij,...j->...i", self.g_hat, v_hat)
        y_face = jnp.stack(
            [
                self._restrict_comp(
                    jnp.fft.irfftn(y_hat[..., i], s=self.tan_ext_shape, axes=tan_axes),
                    self.tan_ext_kinds[i],
                )
                for i in range(len(self.components))
            ],
            axis=-1,
        )
        out = jnp.where(self.free_face, self.scale * self.w_inv_face * y_face, 0.0)
        return out if self.dtype is None else out.astype(in_dtype)

    __call__ = apply

    def g_plane(self) -> Array:
        """Real-space extended surface kernel, shape ``(*tan_ext_shape, n_comp, n_comp)``."""
        tan_axes = tuple(range(len(self.tan_ext_shape)))
        return jnp.fft.irfftn(self.g_hat, s=self.tan_ext_shape, axes=tan_axes)

    def inverse(self, rtol: float = 1e-12) -> "SurfaceGreenOperator":
        """Return the Dirichlet-to-Neumann (DtN) operator ``S^+`` mapping ``u -> f``.

        Inverts the tangential Fourier symbol ``g_hat`` pointwise with ``rtol``
        null-mode projection and adjusts tangential weights and ``scale``. Exact
        algebraic inverse on ``free_face`` when tangential axes have periodic,
        pure Neumann, or pure Dirichlet BCs; exact mirror-space inverse for
        mixed tangential BCs.
        """
        g_c = self.g_hat.astype(jnp.complex128)
        n_comp = g_c.shape[-1]
        scale_k = jnp.sqrt(jnp.sum(jnp.abs(g_c) ** 2, axis=(-2, -1)))
        ok = scale_k > rtol * jnp.max(scale_k)
        if n_comp <= 3:
            eye = jnp.eye(n_comp, dtype=g_c.dtype)
            g_safe = jnp.where(ok[..., None, None], g_c, eye)
            g_inv = linalg.inv(g_safe)
            finite_ok = ok & jnp.all(jnp.isfinite(g_inv), axis=(-2, -1))
            g_hat_inv = jnp.where(finite_ok[..., None, None], g_inv, 0.0)
            if not bool(jnp.all(finite_ok | ~ok)):
                g_pinv = jnp.linalg.pinv(g_c, rcond=rtol)
                g_hat_inv = jnp.where(
                    finite_ok[..., None, None],
                    g_hat_inv,
                    jnp.where(ok[..., None, None], g_pinv, 0.0),
                )
        else:
            g_hat_inv = jnp.where(
                ok[..., None, None], jnp.linalg.pinv(g_c, rcond=rtol), 0.0
            )

        tan_phys_shape = self.free_face.shape[:-1]
        n_tan = len(tan_phys_shape)
        w_tan_list = []
        for i in range(n_comp):
            w_i = jnp.ones(tan_phys_shape, dtype=jnp.float64)
            for k, kind in enumerate(self.tan_ext_kinds[i]):
                if kind is None:
                    continue
                n_k = tan_phys_shape[k]
                if kind == "tile":
                    w_1d = jnp.full(n_k, 2.0).at[-1].set(0.0)
                else:
                    w_1d = jnp.full(n_k, 2.0).at[0].set(1.0).at[-1].set(1.0)
                shape_b = [1] * n_tan
                shape_b[k] = n_k
                w_i = w_i * w_1d.reshape(shape_b)
            w_tan_list.append(w_i)
        w_tan_face = jnp.stack(w_tan_list, axis=-1)

        prod = self.w_inv_face.astype(jnp.float64) * w_tan_face
        w_inv_face_new = jnp.where(prod > 0.0, 1.0 / prod, 0.0)
        op = replace(
            self,
            g_hat=g_hat_inv,
            w_inv_face=w_inv_face_new,
            scale=1.0 / self.scale,
            dtype=None,
        )
        return op.astype(self.dtype) if self.dtype is not None else op

    def to_dense(self, chunk_size: int = 1024) -> Array:
        """Materialize the dense ``(n_obs, n_src)`` surface matrix ``S``."""
        g_p = self.g_plane()
        n_tan = len(self.tan_ext_shape)
        tan_phys_shape = self.free_face.shape[:-1]

        def _build_comp_data(mask: Array, w_inv: Array):
            dof_coords = jnp.where(mask)
            n_dofs = int(dof_coords[0].shape[0])
            comp_arr = dof_coords[-1]
            data = {}
            for i in range(len(self.components)):
                idx = jnp.where(comp_arr == i)[0]
                if idx.size == 0:
                    continue
                coords = [dof_coords[k][idx] for k in range(n_tan)]
                w = w_inv[tuple(coords) + (i,)]
                tan_imgs = [
                    [
                        (im_idx.astype(jnp.int32), im_w)
                        for im_idx, im_w in images_1d(
                            coords[k],
                            tan_phys_shape[k] - 1,
                            self.tan_ext_shape[k],
                            self.tan_ext_kinds[i][k],
                        )
                    ]
                    for k in range(n_tan)
                ]
                data[i] = (idx, w, tan_imgs)
            return n_dofs, data

        n_obs, comp_obs = _build_comp_data(self.free_face, self.w_inv_face)
        if self.free_face_src is None:
            n_src, comp_src = n_obs, comp_obs
        else:
            w_inv_in = (
                self.w_inv_face if self.w_inv_face_src is None else self.w_inv_face_src
            )
            n_src, comp_src = _build_comp_data(self.free_face_src, w_inv_in)

        S = jnp.zeros((n_obs, n_src), dtype=jnp.float64)
        for i, (idx_a, w_a, tan_imgs_a) in comp_obs.items():
            for j, (idx_b, w_b, tan_imgs_b) in comp_src.items():
                g_ij = g_p[..., i, j]
                combos = list(
                    itertools.product(
                        *(
                            itertools.product(a, b)
                            for a, b in zip(tan_imgs_a, tan_imgs_b)
                        )
                    )
                )

                n_a, n_b = int(idx_a.size), int(idx_b.size)
                is_contiguous = (
                    int(idx_a[0]) == 0
                    and int(idx_b[0]) == 0
                    and n_a == n_obs
                    and n_b == n_src
                )

                def _eval_chunk(start: Array | int, length: int) -> Array:
                    blk = jnp.zeros((length, n_b), dtype=jnp.float64)
                    for combo in combos:
                        deltas = []
                        wt = jnp.ones((length, n_b), dtype=jnp.float64)
                        for k, ((ia, wa), (ib, wb)) in enumerate(combo):
                            ia_c = jax.lax.dynamic_slice(ia, (start,), (length,))
                            wa_c = jax.lax.dynamic_slice(wa, (start,), (length,))
                            deltas.append(
                                (ia_c[:, None] - ib[None, :]) % self.tan_ext_shape[k]
                            )
                            wt = wt * (wa_c[:, None] * wb[None, :])
                        blk = blk + wt * g_ij[tuple(deltas)]
                    w_a_c = jax.lax.dynamic_slice(w_a, (start,), (length,))
                    return self.scale * (w_a_c[:, None] * blk * w_b[None, :])

                @jax.jit
                def _fill_chunks(S_mat: Array) -> Array:
                    def _write(mat: Array, start: Array | int, length: int) -> Array:
                        rows = _eval_chunk(start, length)
                        if is_contiguous:
                            return jax.lax.dynamic_update_slice(mat, rows, (start, 0))
                        row_idx = jax.lax.dynamic_slice(idx_a, (start,), (length,))
                        return mat.at[jnp.ix_(row_idx, idx_b)].set(rows)

                    n_full = n_a // chunk_size
                    if n_full > 0:
                        S_mat = jax.lax.fori_loop(
                            0,
                            n_full,
                            lambda c_idx, mat: _write(
                                mat, c_idx * chunk_size, chunk_size
                            ),
                            S_mat,
                        )
                    rem = n_a - n_full * chunk_size
                    if rem > 0:
                        S_mat = _write(S_mat, n_full * chunk_size, rem)
                    return S_mat

                S = _fill_chunks(S)

        return S

    @classmethod
    def from_bulk(
        cls,
        G_bulk: BulkGreenOperator,
        axis: str | int,
        side: Literal["min", "max"] = "min",
        plane_idx: int | None = None,
        components: tuple[int, ...] | None = None,
        obs_plane_idx: int | None = None,
        dtype: DTypeLike | None = None,
    ) -> "SurfaceGreenOperator":
        """Fourier-space collapse of a homogeneous ``BulkGreenOperator`` onto a plane pair.

        When ``obs_plane_idx`` is provided and differs from the source plane
        ``plane_idx``, returns the cross-plane transfer operator
        ``S_{obs,src} = B_obs G B_src^T`` mapping nodal force on ``plane_idx``
        to displacement on ``obs_plane_idx``. Maps discrete nodal force ``f -> u``
        (matching ``BulkGreenOperator`` and ``SurfaceWoodburyPreconditioner``).
        """
        V = G_bulk.solution_space
        sp = V.space
        ndim = sp.dim
        ax_idx = _resolve_axis(axis, ndim)
        src_idx = (
            (0 if side == "min" else (V.node_shape[ax_idx] - 1))
            if plane_idx is None
            else plane_idx
        )
        obs_idx = src_idx if obs_plane_idx is None else obs_plane_idx
        if components is None:
            components = tuple(range(V.nb_components))

        tan_axes = [d for d in range(ndim) if d != ax_idx]
        ext_shape = sp.extended_shape
        tan_ext_shape = tuple(ext_shape[d] for d in tan_axes)
        free_obs, w_inv_obs, tan_ext_kinds = _extract_face_metadata(
            V, ax_idx, obs_idx, components
        )
        if obs_idx == src_idx:
            free_src, w_inv_src = None, None
        else:
            free_src, w_inv_src, _ = _extract_face_metadata(
                V, ax_idx, src_idx, components
            )

        rfft_last = tan_ext_shape[-1] // 2 + 1
        tan_rfft_shape = tan_ext_shape[:-1] + (rfft_last,)
        n_comp = len(components)
        g_hat = jnp.zeros((*tan_rfft_shape, n_comp, n_comp), dtype=jnp.complex128)
        norm_imgs_obs = [
            V.axis_images_1d(jnp.asarray([obs_idx]), ax_idx, c) for c in components
        ]
        norm_imgs_src = (
            norm_imgs_obs
            if obs_idx == src_idx
            else [
                V.axis_images_1d(jnp.asarray([src_idx]), ax_idx, c) for c in components
            ]
        )

        N_n = ext_shape[ax_idx]
        k_n = jnp.arange(N_n, dtype=jnp.float64)
        mid_end = (N_n + 1) // 2
        neg_tan_idx = [(-jnp.arange(n_t)) % n_t for n_t in tan_ext_shape]

        @jax.jit
        def _collapse(col_ab: Array, phi: Array) -> Array:
            col_c = col_ab.astype(jnp.complex128)
            is_full_fft = col_c.shape[:ndim] == ext_shape
            if not is_full_fft and ax_idx == ndim - 1:
                dc = col_c[..., 0] * phi[0]
                if N_n % 2 == 0:
                    dc = dc + col_c[..., N_n // 2] * phi[N_n // 2]
                mid = jnp.tensordot(
                    col_c[..., 1:mid_end], phi[1:mid_end], axes=([-1], [0])
                )
                mid_neg = mid
                for k_t, idx_neg in enumerate(neg_tan_idx):
                    mid_neg = jnp.take(mid_neg, idx_neg, axis=k_t)
                return (dc + mid + jnp.conj(mid_neg))[..., :rfft_last]
            if is_full_fft:
                sl = [slice(None)] * ndim
                sl[tan_axes[-1]] = slice(0, rfft_last)
                return jnp.tensordot(col_c[tuple(sl)], phi, axes=([ax_idx], [0]))
            return jnp.tensordot(col_c, phi, axes=([ax_idx], [0]))

        for j, b in enumerate(components):
            col_b = G_bulk.symbol_column(b)
            for i, a in enumerate(components):
                phi = jnp.zeros(N_n, dtype=jnp.complex128)
                for ia_n, wa_n in norm_imgs_obs[i]:
                    for ib_n, wb_n in norm_imgs_src[j]:
                        dn = int((ia_n[0] - ib_n[0]) % N_n)
                        wn = float(wa_n[0] * wb_n[0])
                        phi = phi + (wn / N_n) * jnp.exp(
                            2j * jnp.pi * k_n * dn / N_n
                        )
                g_hat = g_hat.at[..., i, j].set(_collapse(col_b[..., a], phi))

        op = cls(
            g_hat=g_hat,
            free_face=free_obs,
            w_inv_face=w_inv_obs,
            scale=G_bulk.scale,
            tan_ext_shape=tan_ext_shape,
            tan_ext_kinds=tan_ext_kinds,
            components=components,
            free_face_src=free_src,
            w_inv_face_src=w_inv_src,
        )
        target_dtype = G_bulk.dtype if dtype is None else dtype
        return op.astype(target_dtype) if target_dtype is not None else op

    @classmethod
    def from_surface_solve(
        cls,
        solve_fn: Callable[[Array], Array],
        V: SolutionSpace,
        axis: str | int,
        side: Literal["min", "max"] = "min",
        plane_idx: int | None = None,
        components: tuple[int, ...] | None = None,
        zero_mean: bool = False,
        obs_plane_idx: int | tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
    ) -> "SurfaceGreenOperator | tuple[SurfaceGreenOperator, ...]":
        """Extract ``g_hat`` via ``d`` surface-impulse solves (for layered/graded or traction-free slabs).

        Requires all tangential axes to be periodic. Exactness requires tangential
        translation invariance of the material/operator (not just periodic
        tangential BCs); for in-plane heterogeneous microstructures this yields a
        phase-pinned effective kernel. Maps discrete nodal force ``f -> u``
        (matching ``BulkGreenOperator`` and ``SurfaceWoodburyPreconditioner``).

        When ``obs_plane_idx`` is an ``int``, returns the cross-plane transfer
        operator from ``plane_idx`` to ``obs_plane_idx``. When ``obs_plane_idx``
        is a tuple of plane indices, extracts all requested planes from the
        **same** ``d`` 3D solves (zero extra solves) and returns a tuple of
        :class:`SurfaceGreenOperator` instances.
        """
        sp = V.space
        ndim = sp.dim
        ax_idx = _resolve_axis(axis, ndim)
        tan_axes = [d for d in range(ndim) if d != ax_idx]
        for d in tan_axes:
            if d in sp.non_periodic_axes:
                raise ValueError(
                    "SurfaceGreenOperator.from_surface_solve requires periodic tangential axes."
                )

        if plane_idx is None:
            plane_idx = 0 if side == "min" else (V.node_shape[ax_idx] - 1)
        if components is None:
            components = tuple(range(V.nb_components))

        return_tuple = isinstance(obs_plane_idx, tuple)
        obs_list = (
            (plane_idx,)
            if obs_plane_idx is None
            else (obs_plane_idx if return_tuple else (obs_plane_idx,))
        )

        tan_ext_shape = tuple(sp.shape[d] for d in tan_axes)
        free_src, _, _ = _extract_face_metadata(V, ax_idx, plane_idx, components)
        w_inv_src = jnp.ones_like(free_src, dtype=jnp.float64)
        tan_ext_kinds = tuple((None,) * len(tan_axes) for _ in components)

        tan_rfft_shape = tan_ext_shape[:-1] + (tan_ext_shape[-1] // 2 + 1,)
        n_comp = len(components)
        g_hats = [
            jnp.zeros((*tan_rfft_shape, n_comp, n_comp), dtype=jnp.complex128)
            for _ in obs_list
        ]
        n_tan_nodes = int(jnp.prod(jnp.asarray(tan_ext_shape)))

        for j, b in enumerate(components):
            f = jnp.zeros(V.shape, dtype=jnp.float64)
            if zero_mean:
                sl_plane = [slice(None)] * (ndim + 1)
                sl_plane[ax_idx] = plane_idx
                sl_plane[-1] = b
                f = f.at[tuple(sl_plane)].set(-1.0 / n_tan_nodes)
            impulse_idx = [0] * (ndim + 1)
            impulse_idx[ax_idx] = plane_idx
            impulse_idx[-1] = b
            f = f.at[tuple(impulse_idx)].add(1.0)

            u = solve_fn(f)
            for m, obs_idx in enumerate(obs_list):
                for i, a in enumerate(components):
                    u_face_a = jnp.take(u[..., a], obs_idx, axis=ax_idx)
                    g_hats[m] = g_hats[m].at[..., i, j].set(jnp.fft.rfftn(u_face_a))

        ops = []
        for obs_idx, g_hat in zip(obs_list, g_hats):
            free_obs, _, _ = _extract_face_metadata(V, ax_idx, obs_idx, components)
            op = cls(
                g_hat=g_hat,
                free_face=free_obs,
                w_inv_face=jnp.ones_like(free_obs, dtype=jnp.float64),
                scale=1.0,
                tan_ext_shape=tan_ext_shape,
                tan_ext_kinds=tan_ext_kinds,
                components=components,
                free_face_src=None if obs_idx == plane_idx else free_src,
                w_inv_face_src=None if obs_idx == plane_idx else w_inv_src,
            )
            ops.append(op.astype(dtype) if dtype is not None else op)

        return tuple(ops) if return_tuple else ops[0]

    @classmethod
    def _from_analytic_g_hat(
        cls,
        g_hat: Array,
        tan_ext_shape: tuple[int, ...],
        free_face: Array | None,
        w_inv_face: Array | None,
        tan_ext_kinds: tuple[tuple[ExtensionKind | None, ...], ...],
        components: tuple[int, ...],
        scale: float,
        dtype: DTypeLike | None,
    ) -> "SurfaceGreenOperator":
        if free_face is None:
            n_comp = g_hat.shape[-1]
            free_face = jnp.ones((*tan_ext_shape, n_comp), dtype=bool)
            w_inv_face = jnp.ones((*tan_ext_shape, n_comp), dtype=jnp.float64)
            tan_ext_kinds = tuple((None,) * len(tan_ext_shape) for _ in range(n_comp))
            components = tuple(range(n_comp))
        op = cls(
            g_hat=g_hat,
            free_face=free_face,
            w_inv_face=w_inv_face,
            scale=scale,
            tan_ext_shape=tan_ext_shape,
            tan_ext_kinds=tan_ext_kinds,
            components=components,
        )
        return op.astype(dtype) if dtype is not None else op

    @classmethod
    def from_symbol(
        cls,
        symbol_fn: Callable[[tuple[Array, ...]], Array],
        space_or_V: SpectralSpace | SolutionSpace,
        axis: str | int | None = None,
        side: Literal["min", "max"] = "min",
        plane_idx: int | None = None,
        components: tuple[int, ...] | None = None,
        nodal: bool = False,
        dtype: DTypeLike | None = None,
    ) -> "SurfaceGreenOperator":
        """Build from an analytical Fourier symbol ``G_hat(xi_tan)``.

        By default (``nodal=False``), the operator maps continuum traction/density
        ``p -> u`` with ``g_hat = symbol_fn(xi_tan)``. With ``nodal=True``, ``g_hat``
        is divided by the tangential cell area so the operator maps discrete nodal
        force ``f = p * cell_area -> u`` (compatible with ``from_bulk``,
        ``from_surface_solve``, and ``SurfaceWoodburyPreconditioner``).
        """
        (
            tan_ext_shape,
            tan_lengths,
            free_face,
            w_inv_face,
            tan_ext_kinds,
            components,
            scale,
        ) = _resolve_analytic_domain(space_or_V, axis, side, plane_idx, components)
        grids_1d = [
            2.0
            * jnp.pi
            * (
                jnp.fft.fftfreq(n, d=L / n)
                if k < len(tan_ext_shape) - 1
                else jnp.fft.rfftfreq(n, d=L / n)
            )
            for k, (n, L) in enumerate(zip(tan_ext_shape, tan_lengths))
        ]
        xi_tan = tuple(jnp.meshgrid(*grids_1d, indexing="ij"))
        g_hat = jnp.asarray(symbol_fn(xi_tan), dtype=jnp.complex128)
        rfft_shape = tuple(g.shape[0] for g in grids_1d)
        if g_hat.ndim == len(rfft_shape):
            g_hat = g_hat[..., None, None]

        if nodal:
            g_hat = g_hat / math.prod(L / n for n, L in zip(tan_ext_shape, tan_lengths))

        return cls._from_analytic_g_hat(
            g_hat,
            tan_ext_shape,
            free_face,
            w_inv_face,
            tan_ext_kinds,
            components,
            scale,
            dtype,
        )

    @classmethod
    def from_kernel(
        cls,
        kernel_fn: Callable[[tuple[Array, ...]], Array],
        space_or_V: SpectralSpace | SolutionSpace,
        axis: str | int | None = None,
        side: Literal["min", "max"] = "min",
        plane_idx: int | None = None,
        components: tuple[int, ...] | None = None,
        nodal: bool = False,
        dtype: DTypeLike | None = None,
    ) -> "SurfaceGreenOperator":
        """Build from an analytical real-space kernel ``G(dx_tan)`` on minimum-image offsets.

        By default (``nodal=False``), the operator maps continuum traction/density
        ``p -> u``. With ``nodal=True``, the kernel is not multiplied by the
        tangential cell area so the operator maps discrete nodal force
        ``f = p * cell_area -> u`` (compatible with ``from_bulk``,
        ``from_surface_solve``, and ``SurfaceWoodburyPreconditioner``).
        """
        (
            tan_ext_shape,
            tan_lengths,
            free_face,
            w_inv_face,
            tan_ext_kinds,
            components,
            scale,
        ) = _resolve_analytic_domain(space_or_V, axis, side, plane_idx, components)
        axes_1d = []
        for n, L in zip(tan_ext_shape, tan_lengths):
            h = L / n
            idx = jnp.arange(n, dtype=jnp.float64)
            axes_1d.append(jnp.where(idx <= n // 2, idx, idx - n) * h)

        dx_tan = tuple(jnp.meshgrid(*axes_1d, indexing="ij"))
        g_real = jnp.asarray(kernel_fn(dx_tan), dtype=jnp.float64)
        if not nodal:
            g_real = g_real * math.prod(
                L / n for n, L in zip(tan_ext_shape, tan_lengths)
            )
        if g_real.ndim == len(tan_ext_shape):
            g_real = g_real[..., None, None]

        tan_axes = tuple(range(len(tan_ext_shape)))
        g_hat = jnp.fft.rfftn(g_real, axes=tan_axes).astype(jnp.complex128)

        return cls._from_analytic_g_hat(
            g_hat,
            tan_ext_shape,
            free_face,
            w_inv_face,
            tan_ext_kinds,
            components,
            scale,
            dtype,
        )


def _resolve_analytic_domain(
    space_or_V: SpectralSpace | SolutionSpace,
    axis: str | int | None,
    side: Literal["min", "max"],
    plane_idx: int | None,
    components: tuple[int, ...] | None,
):
    if isinstance(space_or_V, SpectralSpace):
        if axis is not None:
            raise ValueError("Pass axis=None when constructing from a 2D SpectralSpace.")
        return (
            space_or_V.shape,
            space_or_V.lengths,
            None,
            None,
            (),
            (),
            1.0,
        )

    V = space_or_V
    sp = V.space
    if axis is None:
        raise ValueError("axis must be provided when constructing from a SolutionSpace.")
    ax_idx = _resolve_axis(axis, sp.dim)
    if plane_idx is None:
        plane_idx = 0 if side == "min" else (V.node_shape[ax_idx] - 1)
    if components is None:
        components = tuple(range(V.nb_components))

    tan_axes = [d for d in range(sp.dim) if d != ax_idx]
    tan_ext_shape = tuple(sp.extended_shape[d] for d in tan_axes)
    tan_lengths = tuple(
        (2.0 if d in sp.non_periodic_axes else 1.0) * sp.lengths[d] for d in tan_axes
    )
    free_face, _, tan_ext_kinds = _extract_face_metadata(
        V, ax_idx, plane_idx, components
    )

    n_tan = len(tan_axes)
    tan_phys_shape = tuple(V.node_shape[d] for d in tan_axes)
    w_inv_faces = []
    for c in components:
        w_inv_c = jnp.ones(tan_phys_shape, dtype=jnp.float64)
        for k, d in enumerate(tan_axes):
            if d in sp.non_periodic_axes:
                w_1d = weights_1d(V.node_shape[d], V.get_channel_bc(c, d))
                w_inv_1d = jnp.where(w_1d > 0.0, 1.0 / w_1d, 0.0)
                shape_b = [1] * n_tan
                shape_b[k] = V.node_shape[d]
                w_inv_c = w_inv_c * w_inv_1d.reshape(shape_b)
        w_inv_faces.append(w_inv_c)
    w_inv_face = jnp.stack(w_inv_faces, axis=-1)
    scale = float(2 ** sum(d in sp.non_periodic_axes for d in tan_axes))

    return (
        tan_ext_shape,
        tan_lengths,
        free_face,
        w_inv_face,
        tan_ext_kinds,
        components,
        scale,
    )
