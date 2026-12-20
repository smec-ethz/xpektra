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

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.sharding import NamedSharding
from jax.typing import DTypeLike

from xpektra.green import (
    BulkGreenOperator,
    ResidualFn,
    SurfaceGreenOperator,
    _resolve_axis,
)
from xpektra.solution_space import SolutionSpace

__all__ = [
    "JacobiGreenPreconditioner",
    "JacobiPreconditioner",
    "LMPPreconditioner",
    "SurfaceWoodburyPreconditioner",
    "estimate_diagonal",
    "make_generic_preconditioner",
    "make_green_preconditioner",
    "make_isotropic_preconditioner",
    "make_jacobi_green_preconditioner",
    "make_jacobi_preconditioner",
    "make_lmp_preconditioner",
    "make_surface_woodbury_preconditioner",
]


def make_green_preconditioner(
    G: BulkGreenOperator,
    *,
    dtype: DTypeLike | None = None,
    sharding: NamedSharding | None = None,
) -> BulkGreenOperator:
    """Wrap or cast a :class:`BulkGreenOperator` as a preconditioner.

    Allows building a ``float64`` :class:`BulkGreenOperator` once (e.g. for
    exact physics or surface Green extraction) and deriving a ``float32`` or
    sharded preconditioner from it without recomputing the symbol.
    """
    if not isinstance(G, BulkGreenOperator):
        raise TypeError(
            f"Expected a BulkGreenOperator instance, got {type(G).__name__}."
        )
    if dtype is None and sharding is None:
        return G
    return replace(
        G,
        _symbol=G._symbol if dtype is None else G._symbol.astype(dtype),
        dtype=G.dtype if dtype is None else dtype,
        sharding=G.sharding if sharding is None else sharding,
    )


def make_generic_preconditioner(
    residual_ref_fn: ResidualFn,
    solution_space: SolutionSpace,
    rtol: float = 1e-12,
    sharding: NamedSharding | None = None,
    dtype: DTypeLike | None = None,
) -> BulkGreenOperator:
    """Build a generic Green preconditioner from ``d`` impulse responses."""
    return BulkGreenOperator.from_residual(
        residual_ref_fn,
        solution_space,
        rtol=rtol,
        sharding=sharding,
        dtype=dtype,
    )


def make_isotropic_preconditioner(
    scheme,
    lam0: Array | float,
    mu0: Array | float,
    solution_space: SolutionSpace,
    rtol: float = 1e-12,
    sharding: NamedSharding | None = None,
    dtype: DTypeLike | None = None,
) -> BulkGreenOperator:
    """Build an isotropic elasticity Green preconditioner from a scheme's gradient symbol."""
    return BulkGreenOperator.from_isotropic(
        scheme,
        lam0,
        mu0,
        solution_space,
        rtol=rtol,
        sharding=sharding,
        dtype=dtype,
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
    preconditioner (periodic or non-periodic :class:`BulkGreenOperator`, or
    composite preconditioners). Memory is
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


class SurfaceWoodburyPreconditioner:
    """Surface Woodbury preconditioner ``M_wood^{-1} = M_bulk^{-1} - M_bulk^{-1} B^T (I + K_s S)^{-1} K_s B M_bulk^{-1}``.

    Supports three capacitance solvers:
      - ``mode="cg"``: matrix-free inner CG assuming pointwise local (diagonal)
        surface stiffness ``D`` extracted via 1 JVP with ``ones_surf``
        (``O(n_surf)`` memory, zero Cholesky cost).
      - ``mode="cholesky"``: dense ``C_sym = I + D^{1/2} S D^{1/2}`` Cholesky
        factorization for diagonal ``D`` using :meth:`SurfaceGreenOperator.to_dense`.
      - ``mode="general"``: matrix-free ``S``-inner-product CG for arbitrary
        non-diagonal symmetric PSD surface tangents ``K_s`` (e.g. membranes,
        coatings, consistent FEM interfaces), requiring 1 JVP of
        ``grad(surf_energy_fn)`` and 1 :meth:`SurfaceGreenOperator.apply` per
        inner iteration.
    """

    def __init__(
        self,
        M_bulk_inv: BulkGreenOperator,
        V: SolutionSpace,
        axis: str | int,
        side: Literal["min", "max"] = "min",
        plane_idx: int | None = None,
        components: tuple[int, ...] | None = None,
        surface_green: SurfaceGreenOperator | None = None,
        mode: Literal["cg", "cholesky", "general"] = "cg",
        cg_tol: float = 1e-7,
        cg_maxiter: int = 200,
    ):
        if mode not in ("cg", "cholesky", "general"):
            raise ValueError(
                f"Unknown mode {mode!r}; expected 'cg', 'cholesky', or 'general'."
            )
        self.M_bulk_inv = M_bulk_inv
        self.V = V
        self.ndim = V.space.dim
        self.ax_idx = _resolve_axis(axis, self.ndim)
        self.plane_idx = (
            (0 if side == "min" else V.node_shape[self.ax_idx] - 1)
            if plane_idx is None
            else plane_idx
        )
        self.components = (
            tuple(range(V.nb_components)) if components is None else components
        )
        self.mode = mode
        self.cg_tol = cg_tol
        self.cg_maxiter = cg_maxiter
        self.S_op = (
            surface_green
            if surface_green is not None
            else SurfaceGreenOperator.from_bulk(
                M_bulk_inv,
                axis=self.ax_idx,
                side=side,
                plane_idx=self.plane_idx,
                components=self.components,
            )
        )

        self.dof_mask = self._scatter_face(
            jnp.zeros(V.shape, dtype=bool), self.S_op.free_face
        )
        self.dof_coords = jnp.where(self.dof_mask)
        self.n_surf = int(self.dof_coords[0].shape[0])
        self.ones_surf = self.dof_mask.astype(jnp.float64)

        if mode == "cholesky":
            self.S_dense = self.S_op.to_dense()
            self.diag_idx = jnp.arange(self.n_surf, dtype=jnp.int32)
        else:
            self.S_dense = None
            self.diag_idx = None
        self._surf_energy_fn = None
        self._apply_jit = None if mode == "general" else jax.jit(self._apply)

    def _extract_face(self, u: Array) -> Array:
        return jnp.stack(
            [
                jnp.take(u[..., c], self.plane_idx, axis=self.ax_idx)
                for c in self.components
            ],
            axis=-1,
        )

    def _scatter_face(self, u_like: Array, v_face: Array) -> Array:
        v_masked = jnp.where(
            self.S_op.free_face, v_face, jnp.zeros((), dtype=v_face.dtype)
        )
        out = jnp.zeros_like(u_like)
        for i, c in enumerate(self.components):
            sl = [slice(None)] * (self.ndim + 1)
            sl[self.ax_idx] = self.plane_idx
            sl[-1] = c
            out = out.at[tuple(sl)].set(v_masked[..., i])
        return out

    def _solve_Csym(self, sqrt_d: Array, rhs: Array) -> Array:
        def apply_csym(x: Array) -> Array:
            return x + sqrt_d * self.S_op.apply(sqrt_d * x)

        x, _ = jax.scipy.sparse.linalg.cg(
            apply_csym, rhs, tol=self.cg_tol, maxiter=self.cg_maxiter
        )
        return x

    def _make_general_apply(self, grad_surf: Callable[[Array], Array]):
        def _apply_general(u_at: Array, r: Array) -> Array:
            def K_s(v_face: Array) -> Array:
                v_3d = self._scatter_face(u_at, v_face)
                kv_3d = jax.jvp(grad_surf, (u_at,), (v_3d,))[1]
                return jnp.where(self.S_op.free_face, self._extract_face(kv_3d), 0.0)

            z0 = self.M_bulk_inv(r)
            z0_face = jnp.where(self.S_op.free_face, self._extract_face(z0), 0.0)
            rhs = K_s(z0_face)
            s0 = self.S_op.apply(rhs)
            rho0 = jnp.sum(rhs * s0)
            tol2 = (self.cg_tol**2) * rho0

            def cond(state):
                _, _, _, _, _, rho, it = state
                return (it < self.cg_maxiter) & (rho > tol2)

            def body(state):
                mu, r_s, s_s, p, q, rho, it = state
                kq = K_s(q)
                Ap = p + kq
                t = q + self.S_op.apply(kq)
                denom = jnp.sum(q * Ap)
                alpha = jnp.where(denom > 0.0, rho / denom, 0.0)
                mu = mu + alpha * p
                r_s = r_s - alpha * Ap
                s_s = s_s - alpha * t
                rho_new = jnp.sum(r_s * s_s)
                beta = jnp.where(rho > 0.0, rho_new / rho, 0.0)
                p = r_s + beta * p
                q = s_s + beta * q
                return (mu, r_s, s_s, p, q, rho_new, it + 1)

            mu0 = jnp.zeros_like(rhs)
            mu, _, _, _, _, _, _ = jax.lax.while_loop(
                cond, body, (mu0, rhs, s0, rhs, s0, rho0, 0)
            )
            return z0 - self.M_bulk_inv(self._scatter_face(r, mu))

        return _apply_general

    def factor(
        self, surf_energy_fn: Callable[[Array], Array], u: Array
    ) -> Array | tuple[Array, Array]:
        """Prepare capacitance state for ``surf_energy_fn`` linearized at ``u``."""
        if self.mode == "general":
            if self._surf_energy_fn is not surf_energy_fn:
                self._surf_energy_fn = surf_energy_fn
                self._apply_jit = jax.jit(
                    self._make_general_apply(jax.grad(surf_energy_fn))
                )
            return u
        grad_surf = jax.grad(surf_energy_fn)
        diag = jax.jvp(grad_surf, (u,), (self.ones_surf,))[1]
        if self.mode == "cholesky":
            sqrt_d = jnp.sqrt(jnp.maximum(diag[self.dof_coords], 0.0))
            C_sym = (
                (sqrt_d[:, None] * self.S_dense * sqrt_d[None, :])
                .at[self.diag_idx, self.diag_idx]
                .add(1.0)
            )
            return jnp.linalg.cholesky(C_sym), sqrt_d
        d_face = jnp.where(self.S_op.free_face, self._extract_face(diag), 0.0)
        return jnp.sqrt(jnp.maximum(d_face, 0.0))

    def _apply(self, state: Array | tuple[Array, Array], r: Array) -> Array:
        z0 = self.M_bulk_inv(r)
        if self.mode == "cholesky":
            L_sym, sqrt_d = state
            rhs = sqrt_d * z0[self.dof_coords]
            mu = jax.scipy.linalg.cho_solve((L_sym, True), rhs)
            corr_in = jnp.zeros_like(r).at[self.dof_coords].set(sqrt_d * mu)
        else:
            sqrt_d = state
            rhs = sqrt_d * self._extract_face(z0)
            mu = self._solve_Csym(sqrt_d, rhs)
            corr_in = self._scatter_face(r, sqrt_d * mu)
        return z0 - self.M_bulk_inv(corr_in)

    def make_preconditioner(
        self, state: Array | tuple[Array, Array]
    ) -> Callable[[Array], Array]:
        """Return pytree-compatible ``M_wood^{-1}(r)``."""
        return jax.tree_util.Partial(self._apply_jit, state)


make_surface_woodbury_preconditioner = SurfaceWoodburyPreconditioner
