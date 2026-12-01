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

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.sharding import NamedSharding
from jax.typing import DTypeLike

from xpektra import linalg
from xpektra.solution_space import SolutionSpace
from xpektra.space import SpectralSpace

__all__ = [
    "AdaptedGreenPreconditioner",
    "GenericGreenPreconditioner",
    "GreenPreconditioner",
    "IsotropicGreenPreconditioner",
    "JacobiGreenPreconditioner",
    "JacobiPreconditioner",
    "LMPPreconditioner",
    "SpectralView",
    "adapt_green_preconditioner",
    "estimate_diagonal",
    "make_generic_preconditioner",
    "make_isotropic_preconditioner",
    "make_jacobi_green_preconditioner",
    "make_jacobi_preconditioner",
    "make_lmp_preconditioner",
]


type ResidualFn = Callable[[Array], Array]


@dataclass(frozen=True, kw_only=True)
class GreenPreconditioner(ABC):
    """``M^-1`` as a Fourier symbol, plus the real-space wrapper around it.

    This base declares no dataclass fields of its own, only the two attributes it
    needs from every subclass.  A non-dataclass base contributes nothing to
    ``dataclasses.fields``, so each concrete class keeps its own field list --
    and its own ``@register_dataclass``, since registration is not inherited.

    Args:
        solution_space: the physical or computational SolutionSpace.
    """

    solution_space: SolutionSpace = field(metadata={"static": True})
    sharding: NamedSharding | None = field(default=None, metadata={"static": True})
    dtype: DTypeLike | None = field(default=None, metadata={"static": True})

    @property
    def space(self) -> SpectralSpace:
        """The underlying SpectralSpace."""
        return self.solution_space.space

    @property
    def d(self) -> int:
        """Total components per node."""
        return self.solution_space.nb_components

    @abstractmethod
    def apply_hat(self, r_hat: Array) -> Array:
        """``z_hat = M^-1_hat r_hat``: the symbol, applied where it lives.
        Applies the preconditioner to Fourier coefficients of the residual,
        returning Fourier coefficients of the preconditioned residual.  The shape is
        ``(*spatial, d)``, complex, and the transform is not involved.

        Args:
            r_hat: Fourier coefficients of the residual, shape ``(*spatial, d)``,
                complex.
        Returns:
            Fourier coefficients of the preconditioned residual, shape
                ``(*spatial, d)``, complex.

        """

    @jax.jit
    def __call__(self, r_in: Array) -> Array:
        """Applies ``M^-1`` to a residual, returning a preconditioned residual.

        Args:
            r_in: Flat or shaped residual array, real.
        Returns:
            Preconditioned residual, matching input shape, real.
        """
        is_flat = r_in.ndim == 1
        canonical_shape = self.solution_space.canonical_shape
        r = r_in.reshape(canonical_shape)
        if getattr(self, "sharding", None) is not None:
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
            len(self.solution_space.fields) == 1
            and next(iter(self.solution_space.fields.values())).shape == ()
            and r_in.shape == self.solution_space.node_shape
        ):
            return out[..., 0]
        return out

    def in_fourier(self) -> "SpectralView":
        """This preconditioner as a *callable* on Fourier coefficients.

        Returns:
            A callable that applies the preconditioner to Fourier coefficients.
        """
        return SpectralView(inner=self)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SpectralView:
    """A preconditioner rebound so that ``__call__`` is the Fourier-space apply.

    A separate *type* rather than a mode flag on the preconditioner itself.  The
    two applies differ in shape and dtype -- flat real against ``(*spatial, d)``
    complex -- so a single entry point covering both could not be honestly named
    or annotated, and the mismatch that matters fails *silently*: handing an
    already-transformed ``r_hat`` to the real-space path finds the reshape a
    no-op, transforms a second time, drops an imaginary part, and returns wrong
    numbers with no error.  Distinct types cannot be confused that way, and both
    stay available from a single construction.

    ``inner`` is a data field, so the symbol's arrays remain leaves and survive
    being stored by a solver.
    """

    inner: GreenPreconditioner

    @jax.jit
    def __call__(self, r_hat: Array) -> Array:
        return self.inner.apply_hat(r_hat)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GenericGreenPreconditioner(GreenPreconditioner):
    """``z = M^-1 r`` for a generic reference operator, applied in Fourier space.

    ``G_hat`` is the pointwise inverse of the reference tangent's Fourier symbol,
    built once by :func:`make_generic_preconditioner`.  It is the only dynamic
    field, so rebuilding the preconditioner for a new reference state yields a
    pytree with an unchanged treedef -- new data, no recompile in whatever solver
    holds it.

    Both operands are *node* fields, ``(*spatial, d)``: there is no quadrature
    axis anywhere in the preconditioner, because the reference operator maps
    nodes to nodes.

    Attributes:
        G_hat: ``inv(K_hat)``, shape ``(*spatial, d, d)``, complex.
        solution_space: the SolutionSpace supplying grid shape and channels.
    """

    G_hat: Array

    @jax.jit
    def apply_hat(self, r_hat: Array) -> Array:
        """One contraction per mode: the symbol is stored inverted already."""
        return linalg.contract("...ij,...j->...i", self.G_hat, r_hat)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class IsotropicGreenPreconditioner(GreenPreconditioner):
    """``z = M^-1 r`` with ``M = D^T C0 D`` for an *isotropic* reference material.

    Matrix free: where :class:`GenericGreenPreconditioner` stores a full
    ``(d, d)`` complex block per mode, this stores the two real vectors ``g`` and
    ``h``

    Args:
        g: ``Re(D_1)``, shape ``(*spatial, d)``.
        h: ``Im(D_1)``, shape ``(*spatial, d)``.
        alpha: ``mu0 (|g|^2 + |h|^2)``, already floored at the null modes so
            ``1/alpha`` stays finite there.
        ok: ``False`` at the null modes, where the result is zeroed.
        lam0: first Lame parameter of the reference material, times the voxel
            volume.
        mu0: shear modulus of the reference material, times the voxel volume.
        solution_space: the SolutionSpace supplying grid shape and channels.
        rtol: relative threshold below which a mode is treated as null.
    """

    g: Array
    h: Array
    alpha: Array
    ok: Array
    lam0: Array
    mu0: Array
    rtol: float = field(default=1e-12, metadata={"static": True})

    @jax.jit
    def apply_hat(self, r_hat: Array) -> Array:
        """``z_hat = (I - G S^-1 G^T) r_hat / alpha`` -- the Woodbury apply."""
        g, h = self.g, self.h
        gg = linalg.contract("...i,...i->...", g, g)
        hh = linalg.contract("...i,...i->...", h, h)
        gh = linalg.contract("...i,...i->...", g, h)

        # ( alpha/beta I2 + G^T G )^-1 with G = [g, h]
        a = self.alpha / (self.lam0 + self.mu0)
        s11, s22, s12 = a + gg, a + hh, gh
        det = s11 * s22 - s12 * s12

        p = linalg.contract("...i,...i->...", g, r_hat)  # G^T r_hat
        q = linalg.contract("...i,...i->...", h, r_hat)
        c1 = (s22 * p - s12 * q) / det
        c2 = (s11 * q - s12 * p) / det

        z_hat = (r_hat - c1[..., None] * g - c2[..., None] * h) / self.alpha[..., None]
        return jnp.where(self.ok[..., None], z_hat, 0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AdaptedGreenPreconditioner:
    """Adapted physical preconditioner for a SolutionSpace with non-periodic boundary conditions.

    Wraps an extended periodic GreenPreconditioner with boundary masks,
    weights, extension E, and transpose restriction Eᵀ.
    """

    G: GreenPreconditioner
    scale: float = field(metadata={"static": True})
    is_single_scalar: bool = field(metadata={"static": True})

    @jax.jit
    def __call__(self, r: Array) -> Array:
        is_flat = r.ndim == 1
        if is_flat:
            r_arr = r.reshape(self.G.solution_space.shape)
        elif self.is_single_scalar and r.shape == self.G.solution_space.node_shape:
            r_arr = r[..., None]
        else:
            r_arr = r

        # 1. Mask residual
        r_masked = self.G.solution_space.apply_mask(r_arr)

        # 2. Scale by W⁻¹
        r_scaled = self.G.solution_space.apply_inv_weights(r_masked)

        # 3. Extend to extended grid (E)
        r_ext_state = self.G.solution_space.primal_to_extended(r_scaled)

        # 4. Apply Green preconditioner
        if len(self.G.solution_space.fields) == 1:
            (r_ext,) = r_ext_state
            z_ext = self.G(r_ext)
            z_phys = self.G.solution_space.dual_to_physical(z_ext)
        else:
            r_ext_stacked = jnp.concatenate(
                [
                    getattr(r_ext_state, name).reshape(
                        self.G.solution_space.space.extended_shape + (-1,)
                    )
                    for name in self.G.solution_space.fields
                ],
                axis=-1,
            )
            z_ext_stacked = self.G(r_ext_stacked)
            z_phys = self.G.solution_space.dual_to_physical(z_ext_stacked)

        # 5. Scale by 2^{n_d} W⁻¹
        z_scaled = self.scale * self.G.solution_space.apply_inv_weights(z_phys)

        # 6. Mask
        z_out = self.G.solution_space.apply_mask(z_scaled)

        if is_flat:
            return z_out.reshape(-1)
        if self.is_single_scalar and r.shape == self.G.solution_space.node_shape:
            return z_out[..., 0]
        return z_out


def make_generic_preconditioner(
    residual_ref_fn: ResidualFn,
    solution_space: SolutionSpace,
    rtol: float = 1e-12,
    sharding: NamedSharding | None = None,
    dtype: DTypeLike | None = None,
) -> "GreenPreconditioner | AdaptedGreenPreconditioner":
    """Builds ``inv(K_hat)`` from ``d`` impulse responses of the reference tangent.

    Args:
        residual_ref_fn: applies the reference operator to a flat vector of
            length ``prod(space.shape) * d``.  Must be linear and translation
            invariant; it need not be self-adjoint.
        space: the spectral space.
        d: components per node.
        rtol: a mode is treated as null when the Frobenius norm of its symbol
            falls below ``rtol`` times the largest such norm.
        sharding: optional sharding for parallel distributed environments.
        solution_space: optional physical SolutionSpace with boundary conditions.
            When provided, returns an adapted physical preconditioner M(r).

    Returns:
        The preconditioner (or adapted physical preconditioner if solution_space is provided).
    """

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
        def _invert_fast(*cols: Array) -> tuple[Array, Array]:
            K_hat = jnp.stack(cols, axis=-1)
            # Gate on the *magnitude* of the symbol, not on its determinant.  See the
            # docstring: a determinant threshold is `rtol**(1/d)` in the eigenvalues, so
            # the old `rtol=1e-12` behaved like `1e-4` for d=3 and discarded 8 legitimate
            # modes for Hex1R at N=21.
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
            return G_hat, all_ok

        @jax.jit
        def _patch_pinv(G_hat_in: Array, *cols: Array) -> Array:
            K_hat = jnp.stack(cols, axis=-1)
            scale = jnp.sqrt(jnp.sum(jnp.abs(K_hat) ** 2, axis=(-2, -1)))
            ok = scale > rtol * jnp.max(scale)
            eye = jnp.eye(nb_comp, dtype=K_hat.dtype)
            K_safe = jnp.where(ok[..., None, None], K_hat, eye)
            G_inv = linalg.inv(K_safe)
            finite_ok = ok & jnp.all(jnp.isfinite(G_inv), axis=(-2, -1))
            G_pinv = jnp.linalg.pinv(K_hat, rcond=rtol)
            if complex_dtype is not None:
                G_pinv = G_pinv.astype(complex_dtype)
            return jnp.where(
                finite_ok[..., None, None],
                G_hat_in,
                jnp.where(ok[..., None, None], G_pinv, 0.0),
            )

        G_hat, all_ok = _invert_fast(*columns)
        # Patch partially rank-deficient modes (e.g. xi=0 in mixed Darcy where q is
        # invertible and p is null) via pseudoinverse.
        if not bool(all_ok):
            G_hat = _patch_pinv(G_hat, *columns)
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

    precond = GenericGreenPreconditioner(
        G_hat=G_hat,
        solution_space=solution_space,
        sharding=sharding,
        dtype=dtype,
    )
    return adapt_green_preconditioner(precond)


def make_isotropic_preconditioner(
    scheme,
    lam0: Array | float,
    mu0: Array | float,
    solution_space: SolutionSpace,
    rtol: float = 1e-12,
    dtype: DTypeLike | None = None,
) -> "GreenPreconditioner | AdaptedGreenPreconditioner":
    """Builds the isotropic Green preconditioner from a scheme's gradient symbol.

    Args:
        scheme: supplies ``gradient_operator``, ``space`` and ``dim``.
        lam0: first Lame parameter of the reference material.
        mu0: shear modulus of the reference material.
        rtol: relative threshold below which a mode is treated as null.
        solution_space: optional physical SolutionSpace with boundary conditions.
            When provided, returns an adapted physical preconditioner M(r).

    Returns:
        The preconditioner (or adapted physical preconditioner if solution_space is provided).
    """
    a1 = scheme.gradient_operator[..., 0, :]
    g, h = a1.real, a1.imag
    # ``op.integrate`` carries the voxel volume, so the tangent of an energy is
    # ``V D^T C0 D``.  Scaling both moduli by V inverts that; the ratio inside
    # the Woodbury solve is unchanged.
    cell_volume = scheme.space.cell_volume
    lam0, mu0 = cell_volume * jnp.asarray(lam0), cell_volume * jnp.asarray(mu0)

    gg = linalg.contract("...i,...i->...", g, g)
    hh = linalg.contract("...i,...i->...", h, h)
    alpha = mu0 * (gg + hh)

    # The xi=0 mode is exactly zero, but the Nyquist corner comes out at ~1e-29
    # rather than 0 -- round-off in the stencil symbol.  An ``alpha > 0`` test
    # lets it through and 1/alpha then blows up to ~1e28.  The spectral gap is
    # vast (the next mode is O(10)), so a relative threshold separates them
    # cleanly.
    ok = alpha > rtol * jnp.max(alpha)

    alpha = jnp.where(ok, alpha, 1.0)  # keep 1/alpha finite at the null modes

    if dtype is not None:
        real_dtype = jnp.dtype(dtype)
        g = g.astype(real_dtype)
        h = h.astype(real_dtype)
        alpha = alpha.astype(real_dtype)
        lam0 = lam0.astype(real_dtype)
        mu0 = mu0.astype(real_dtype)

    precond = IsotropicGreenPreconditioner(
        g=g,
        h=h,
        alpha=alpha,
        ok=ok,
        lam0=lam0,
        mu0=mu0,
        solution_space=solution_space,
        rtol=rtol,
        dtype=dtype,
    )
    return adapt_green_preconditioner(precond)


def adapt_green_preconditioner(
    G: GreenPreconditioner,
) -> "GreenPreconditioner | AdaptedGreenPreconditioner":
    """Adapt extended-grid GreenPreconditioner to a physical SolutionSpace with boundary conditions.

    Applies the exact symmetric projection:
        M(r) = mask · 2^{n_d} W⁻¹ Eᵀ G(E W⁻¹ mask · r)

    Args:
        G (GreenPreconditioner):
            Preconditioner on the extended periodic grid.
        solution_space (SolutionSpace): Physical solution space with boundary conditions.

    Returns:
        GreenPreconditioner | AdaptedGreenPreconditioner:
            Physical-domain preconditioner mapping residual to search direction.
    """
    if not isinstance(G, GreenPreconditioner):
        raise TypeError(
            f"Expected a GreenPreconditioner instance, got {type(G).__name__}. "
            "Only Fourier-space Green preconditioners on the extended grid can be adapted "
            "to a SolutionSpace."
        )

    solution_space = G.solution_space

    if not solution_space.space.non_periodic_axes:
        return G  # No adaptation needed for fully periodic spaces

    if solution_space.space.extended_shape != solution_space.space.extended_shape:
        raise ValueError(
            f"Preconditioner grid shape {solution_space.space.extended_shape} does not match "
            f"SolutionSpace extended grid shape {solution_space.space.extended_shape}."
        )

    scale = float(2 ** len(solution_space.space.non_periodic_axes))
    is_single_scalar = (
        len(solution_space.fields) == 1
        and next(iter(solution_space.fields.values())).shape == ()
    )

    return AdaptedGreenPreconditioner(
        G=G,
        scale=scale,
        is_single_scalar=is_single_scalar,
    )


_LMP_SENTINEL = 1e6


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class LMPPreconditioner:
    """Spectral limited-memory preconditioner ``M^-1 r = G(r) + Z diag(d) Z^T r``.

    Stores ``Z_ritz`` in field shape ``(m, *field_shape)`` so spatial sharding
    is preserved without host gathers.
    """

    base: Callable[[Array], Array]
    Z_ritz: Array
    d: Array
    dtype: DTypeLike | None = field(default=None, metadata={"static": True})

    @jax.jit
    def __call__(self, r_arr: Array) -> Array:
        is_flat = r_arr.ndim == 1 and self.Z_ritz.ndim > 2
        field_shape = self.Z_ritz.shape[1:]
        r_shaped = r_arr.reshape(field_shape) if is_flat else r_arr
        in_dtype = r_shaped.dtype
        r_p = r_shaped if self.dtype is None else r_shaped.astype(self.dtype)
        g_out = self.base(r_shaped)
        if self.dtype is not None:
            g_out = g_out.astype(self.dtype)
        coeffs = jnp.einsum("m...,...->m", self.Z_ritz, r_p)
        corr = jnp.einsum("m,m...->...", self.d * coeffs, self.Z_ritz)
        out = g_out + corr
        if self.dtype is not None:
            out = out.astype(in_dtype)
        return out.reshape(-1) if is_flat else out


def make_lmp_preconditioner(
    K_fn: Callable[[Array], Array],
    G_fn: Callable[[Array], Array],
    b0: Array,
    *,
    m: int = 35,
    m_w: int | None = None,
    tol: float = 1e-6,
    maxiter: int = 500,
    null_rtol: float = 1e-10,
    dtype: DTypeLike | None = None,
) -> LMPPreconditioner:
    """Harvest Ritz modes from one thick-restarted CG solve and build an LMP.

    Uses ``Z_j = G r_j / sqrt(r_j^T G r_j)`` directly in the ``G^-1`` inner
    product, so ``G^{1/2}`` is never needed and it works with any SPD
    preconditioner (periodic ``GreenPreconditioner``, non-periodic
    ``AdaptedGreenPreconditioner``, or composite preconditioners). Memory is
    bounded to ``m_w`` field-shaped vectors on device, preserving spatial sharding.

    Args:
        K_fn: Tangent operator ``v -> K v`` on arrays of shape ``b0.shape``.
        G_fn: Base SPD preconditioner ``r -> G r`` on arrays of shape ``b0.shape``.
        b0: Initial right-hand side used for the harvest solve.
        m: Number of lowest Ritz modes to deflate (and keep across restarts).
        m_w: Restart window size (default ``2 * m``; must satisfy ``m_w > m``).
        tol: Relative preconditioned residual tolerance for the harvest CG solve.
        maxiter: Maximum CG iterations for the harvest solve.
        null_rtol: Modes with ``lam <= null_rtol * lam_max`` are treated as null
            and excluded from deflation.
        dtype: Optional storage/apply dtype for ``Z_ritz`` and ``d`` (e.g.
            ``jnp.float32``).

    Returns:
        An :class:`LMPPreconditioner` ``r -> G(r) + Z diag(d) Z^T r``.
    """
    m_w = 2 * m if m_w is None else m_w
    if m_w <= m:
        raise ValueError(f"Window size m_w={m_w} must exceed m={m}.")

    prec_dtype = b0.dtype if dtype is None else jnp.dtype(dtype)

    @jax.jit
    def _harvest(b: Array):
        x = jnp.zeros_like(b)
        r = b
        z = G_fn(r)
        p = z
        rz = jnp.sum(r * z)
        stop = tol * jnp.sqrt(jnp.abs(rz))

        Z = jnp.zeros((m_w, *b.shape), dtype=b.dtype)
        H = jnp.diag(jnp.full(m_w, _LMP_SENTINEL, dtype=b.dtype))
        arrow = jnp.zeros(m_w, dtype=b.dtype)

        def restart(state):
            Z_s, H_s, arrow_s, lmax_s = state
            w, Sf = jnp.linalg.eigh(H_s)
            lmax_s = jnp.maximum(lmax_s, jnp.max(w))
            Sk = Sf[:, :m]
            Z_kept = jnp.einsum("km,k...->m...", Sk, Z_s)
            Z_s = jnp.zeros_like(Z_s).at[:m].set(Z_kept)
            H_s = jnp.diag(
                jnp.concatenate([w[:m], jnp.full(m_w - m, _LMP_SENTINEL, dtype=b.dtype)])
            )
            arrow_s = jnp.zeros_like(arrow_s).at[:m].set(Sk.T @ arrow_s)
            return Z_s, H_s, arrow_s, lmax_s

        def cond_fn(s):
            return jnp.logical_and(
                jnp.sqrt(jnp.abs(s[4])) > stop, s[-1] < maxiter
            )

        def body_fn(s):
            x_s, r_s, z_s, p_s, rz_s, Z_s, H_s, arrow_s, lmax_s, j, pa, pb, it = s
            zl = z_s / jnp.sqrt(jnp.abs(rz_s))

            Kp = K_fn(p_s)
            alpha = rz_s / jnp.sum(p_s * Kp)
            x_s = x_s + alpha * p_s
            r_s = r_s - alpha * Kp
            z_new = G_fn(r_s)
            rz_new = jnp.sum(r_s * z_new)
            beta = rz_new / rz_s
            p_s = z_new + beta * p_s

            a = 1.0 / alpha + jnp.where(it > 0, pb / pa, 0.0)
            bcoef = -jnp.sqrt(jnp.abs(beta)) / alpha

            Z_s, H_s, arrow_s, lmax_s = jax.lax.cond(
                j == m_w, restart, lambda t: t, (Z_s, H_s, arrow_s, lmax_s)
            )
            j = jnp.where(j == m_w, m, j)

            e = (jnp.arange(m_w) == j).astype(b.dtype)
            Z_s = Z_s.at[j].set(zl)
            H_s = H_s.at[j, j].set(a)
            H_s = H_s + jnp.outer(arrow_s, e) + jnp.outer(e, arrow_s)
            arrow_s = bcoef * e
            return (
                x_s,
                r_s,
                z_new,
                p_s,
                rz_new,
                Z_s,
                H_s,
                arrow_s,
                lmax_s,
                j + 1,
                alpha,
                beta,
                it + 1,
            )

        init = (
            x,
            r,
            z,
            p,
            rz,
            Z,
            H,
            arrow,
            jnp.asarray(-jnp.inf, dtype=b.dtype),
            jnp.asarray(0),
            jnp.asarray(1.0, dtype=b.dtype),
            jnp.asarray(0.0, dtype=b.dtype),
            jnp.asarray(0),
        )
        x_f, _, _, _, _, Z_f, H_f, _, lmax_f, j_f, _, _, it_f = jax.lax.while_loop(
            cond_fn, body_fn, init
        )
        filled = jnp.arange(m_w) < j_f
        H_filled = jnp.where(filled[:, None] & filled[None, :], H_f, 0.0)
        sent = jnp.maximum(
            jnp.asarray(_LMP_SENTINEL, dtype=b.dtype),
            1e3 * jnp.max(jnp.abs(jnp.diag(H_filled))),
        )
        H_final = H_filled + jnp.diag(jnp.where(filled, 0.0, sent))
        w, Sf = jnp.linalg.eigh(H_final)
        lmax_f = jnp.maximum(
            lmax_f, jnp.max(jnp.where(w < 0.5 * sent, w, -jnp.inf))
        )
        return x_f, Z_f, w, Sf, lmax_f, sent, it_f

    x, Z_win, w, Sf, lmax, sent, iters = _harvest(b0)

    valid = (w < 0.5 * sent) & (w > null_rtol * lmax)
    n_valid = int(jnp.sum(valid))
    if n_valid == 0:
        raise ValueError("LMP harvest found no non-null Ritz modes.")

    valid_idx = jnp.where(valid)[0]
    m_use = min(m, max(n_valid - 1, 1))
    keep_idx = valid_idx[:m_use]
    vals = w[keep_idx].astype(prec_dtype)
    evecs = Sf[:, keep_idx].astype(prec_dtype)

    Z_ritz = jnp.einsum("km,k...->m...", evecs, Z_win.astype(prec_dtype))
    next_val = w[valid_idx[min(m_use, n_valid - 1)]].astype(prec_dtype)
    theta = 0.5 * (next_val + lmax.astype(prec_dtype))
    d = theta / vals - jnp.asarray(1.0, dtype=prec_dtype)

    base = (
        G_fn
        if not jax.tree_util.treedef_is_leaf(jax.tree_util.tree_structure(G_fn))
        else jax.tree_util.Partial(G_fn)
    )
    return LMPPreconditioner(base=base, Z_ritz=Z_ritz, d=d, dtype=dtype)


def estimate_diagonal(
    K_fn: Callable[[Array], Array],
    shape: int | tuple[int, ...],
    *,
    num_samples: int = 50,
    batch_size: int | None = 1,
    key: Array | None = None,
    dtype: DTypeLike = jnp.float64,
    sharding: NamedSharding | None = None,
) -> Array:
    """Estimate ``diag(K)`` using Hutchinson's stochastic trace estimator.

    For Rademacher vectors ``z`` with i.i.d. entries in ``{-1, +1}``,
    ``E[z * K(z)] = diag(K)``.

    Args:
        K_fn: Linear tangent operator ``v -> K v``.
        shape: Flat length (``int``) or field shape (``tuple[int, ...]``).
        num_samples: Number of Rademacher random vectors to average over.
        batch_size: Samples evaluated concurrently via ``jax.lax.map``.
        key: JAX PRNGKey (defaults to ``jr.PRNGKey(0)``).
        dtype: Probe vector dtype.
        sharding: Optional ``NamedSharding`` for distributed probe vectors.

    Returns:
        Estimated diagonal of ``K_fn`` with shape ``arr_shape``.
    """
    arr_shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if key is None:
        key = jr.PRNGKey(0)
    keys = jr.split(key, num_samples)
    rademacher = jnp.array([-1.0, 1.0], dtype=dtype)

    def single_sample(k: Array) -> Array:
        z = jr.choice(k, rademacher, shape=arr_shape)
        if sharding is not None:
            z = jax.reshard(z, sharding)
        return z * K_fn(z)

    return jnp.mean(jax.lax.map(single_sample, keys, batch_size=batch_size), axis=0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class JacobiPreconditioner:
    """Diagonal Jacobi preconditioner ``M^-1 r = diag_inv * r``."""

    diag_inv: Array
    dtype: DTypeLike | None = field(default=None, metadata={"static": True})

    @jax.jit
    def __call__(self, r: Array) -> Array:
        is_flat = r.ndim == 1 and self.diag_inv.ndim > 1
        r_shaped = r.reshape(self.diag_inv.shape) if is_flat else r
        in_dtype = r_shaped.dtype
        r_p = r_shaped if self.dtype is None else r_shaped.astype(self.dtype)
        out = self.diag_inv * r_p
        if self.dtype is not None:
            out = out.astype(in_dtype)
        return out.reshape(-1) if is_flat else out


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class JacobiGreenPreconditioner:
    """Two-sided Jacobi-scaled Green preconditioner ``M^-1 r = j_half * base(j_half * r)``."""

    base: Callable[[Array], Array]
    j_half: Array
    dtype: DTypeLike | None = field(default=None, metadata={"static": True})

    @jax.jit
    def __call__(self, r: Array) -> Array:
        is_flat = r.ndim == 1 and self.j_half.ndim > 1
        r_shaped = r.reshape(self.j_half.shape) if is_flat else r
        in_dtype = r_shaped.dtype
        r_p = r_shaped if self.dtype is None else r_shaped.astype(self.dtype)
        scaled = self.j_half * r_p
        base_out = self.base(scaled)
        if self.dtype is not None:
            base_out = base_out.astype(self.dtype)
        out = self.j_half * base_out
        if self.dtype is not None:
            out = out.astype(in_dtype)
        return out.reshape(-1) if is_flat else out


def make_jacobi_preconditioner(
    diag_K: Array,
    *,
    eps: float = 1e-12,
    dtype: DTypeLike | None = None,
) -> JacobiPreconditioner:
    """Build a diagonal Jacobi preconditioner ``M^-1 = diag(K)^-1``.

    Args:
        diag_K: Precomputed diagonal array (flat or shaped).
        eps: Regularization floor guarding against zero or near-zero entries.
        dtype: Optional storage/apply dtype (e.g. ``jnp.float32``).

    Returns:
        A :class:`JacobiPreconditioner` pytree callable.
    """
    d = jnp.asarray(diag_K)
    diag_inv = 1.0 / jnp.maximum(jnp.abs(d), eps)
    if dtype is not None:
        diag_inv = diag_inv.astype(dtype)
    return JacobiPreconditioner(diag_inv=diag_inv, dtype=dtype)


def make_jacobi_green_preconditioner(
    G: Callable[[Array], Array],
    diag_K: Array,
    *,
    eps: float = 1e-12,
    dtype: DTypeLike | None = None,
) -> JacobiGreenPreconditioner:
    """Build two-sided Jacobi-scaled Green preconditioner ``M^-1 = J^{1/2} G J^{1/2}``.

    Here ``J^{1/2} = diag(K)^{-1/2}`` normalizes local spatial contrast in real
    space while ``G`` inverts the reference differential operator in Fourier space.

    Args:
        G: Base Green preconditioner callable.
        diag_K: Precomputed diagonal array (flat or shaped).
        eps: Regularization floor guarding against zero or near-zero entries.
        dtype: Optional storage/apply dtype (e.g. ``jnp.float32``).

    Returns:
        A :class:`JacobiGreenPreconditioner` pytree callable.
    """
    d = jnp.asarray(diag_K)
    j_half = 1.0 / jnp.sqrt(jnp.maximum(jnp.abs(d), eps))
    if dtype is not None:
        j_half = j_half.astype(dtype)
    base = (
        G
        if not jax.tree_util.treedef_is_leaf(jax.tree_util.tree_structure(G))
        else jax.tree_util.Partial(G)
    )
    return JacobiGreenPreconditioner(base=base, j_half=j_half, dtype=dtype)
