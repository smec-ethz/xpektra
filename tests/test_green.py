"""Tests for xpektra.green (BulkGreenOperator, SurfaceGreenOperator) and SurfaceWoodburyPreconditioner."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from xpektra.scheme import HexFullScheme, QuadFullScheme, Tetra2Scheme
from xpektra.spectral_operator import SpectralOperator
from xpektra.transform import FFTTransform, RFFTTransform

from xpektra import (
    BulkGreenOperator,
    Field,
    SolutionSpace,
    SpectralSpace,
    SurfaceGreenOperator,
    linalg,
    make_green_preconditioner,
    make_surface_woodbury_preconditioner,
)


def _elastic_energy_ref(op, space, V, lam0=1.5, mu0=2.5):
    def energy_ref(u_ext_flat):
        u_ext = u_ext_flat.reshape(V.canonical_shape)
        eps = op.sym_grad(u_ext)
        tr = linalg.trace(eps)
        psi = 0.5 * lam0 * tr**2 + mu0 * linalg.contract("...ij,...ji->...", eps, eps)
        return space.cell_volume * psi.mean(axis=-1).sum()

    return jax.grad(energy_ref)


def _scatter_face(V, v_face, ax_idx, plane_idx, components, free_face):
    out = jnp.zeros(V.shape, dtype=jnp.float64)
    v_m = jnp.where(free_face, v_face, 0.0)
    for i, c in enumerate(components):
        sl = [slice(None)] * (V.space.dim + 1)
        sl[ax_idx] = plane_idx
        sl[-1] = c
        out = out.at[tuple(sl)].set(v_m[..., i])
    return out


def _extract_face(u, ax_idx, plane_idx, components, free_face):
    face = jnp.stack(
        [jnp.take(u[..., c], plane_idx, axis=ax_idx) for c in components],
        axis=-1,
    )
    return jnp.where(free_face, face, 0.0)


@pytest.mark.parametrize("use_isotropic", [False, True])
@pytest.mark.parametrize("use_rfft", [True, False])
def test_surface_green_from_bulk_3d_non_periodic(use_isotropic, use_rfft):
    Nx, Ny, Nz = 8, 6, 6
    tr = RFFTTransform(dim=3) if use_rfft else FFTTransform(dim=3)
    space = SpectralSpace(
        lengths=(2.0, 1.5, 1.0),
        shape=(Nx, Ny, Nz),
        non_periodic_axes=("x", "y", "z"),
        transform=tr,
    )
    scheme = Tetra2Scheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(
        space,
        u=Field(
            shape=(3,),
            x={0: {"min": "neumann", "max": "dirichlet"}, 1: "neumann", 2: "dirichlet"},
            y="neumann",
            z="neumann",
        ),
    )

    if use_isotropic:
        G_bulk = BulkGreenOperator.from_isotropic(scheme, 1.5, 2.5, V)
    else:
        G_bulk = BulkGreenOperator.from_residual(
            _elastic_energy_ref(op, space, V), V
        )

    # Test multi-component extraction on z=min boundary
    comps = (0, 2)
    S_op = SurfaceGreenOperator.from_bulk(G_bulk, axis="z", side="min", components=comps)
    v_face = jax.random.normal(jax.random.PRNGKey(0), S_op.free_face.shape)

    y_surf = S_op.apply(v_face)
    v_3d = _scatter_face(V, v_face, 2, 0, comps, S_op.free_face)
    y_bulk = _extract_face(G_bulk(v_3d), 2, 0, comps, S_op.free_face)
    np.testing.assert_allclose(y_surf, y_bulk, atol=1e-12, rtol=1e-12)

    # Test to_dense() matches apply()
    S_dense = S_op.to_dense(chunk_size=16)
    v_vec = v_face[S_op.free_face]
    y_dense = S_dense @ v_vec
    np.testing.assert_allclose(y_dense, y_surf[S_op.free_face], atol=1e-12, rtol=1e-12)


def test_surface_green_from_bulk_2d_internal_plane_and_periodic():
    space = SpectralSpace(
        lengths=(2.0, 1.0),
        shape=(8, 6),
        non_periodic_axes=("y",),
        transform=RFFTTransform(dim=2),
    )
    scheme = QuadFullScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(
        space, u=Field(shape=(2,), y={"min": "dirichlet", "max": "neumann"})
    )
    G_bulk = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)

    # Internal plane y = 3
    S_op = SurfaceGreenOperator.from_bulk(
        G_bulk, axis="y", plane_idx=3, components=(1,)
    )
    v_face = jax.random.normal(jax.random.PRNGKey(1), S_op.free_face.shape)
    y_surf = S_op.apply(v_face)
    v_2d = _scatter_face(V, v_face, 1, 3, (1,), S_op.free_face)
    y_bulk = _extract_face(G_bulk(v_2d), 1, 3, (1,), S_op.free_face)
    np.testing.assert_allclose(y_surf, y_bulk, atol=1e-12, rtol=1e-12)

    S_dense = S_op.to_dense(chunk_size=4)
    np.testing.assert_allclose(
        S_dense @ v_face[S_op.free_face], y_surf[S_op.free_face], atol=1e-12, rtol=1e-12
    )


def test_surface_green_from_surface_solve_layered_slab():
    # Tangentially periodic (x, y), non-periodic z with z-varying E(z)
    Nx, Ny, Nz = 6, 6, 4
    space = SpectralSpace(
        lengths=(1.5, 1.5, 1.0),
        shape=(Nx, Ny, Nz),
        non_periodic_axes=("z",),
        transform=RFFTTransform(dim=3),
    )
    scheme = Tetra2Scheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(space, u=Field(shape=(), z={"min": "neumann", "max": "dirichlet"}))

    # Scalar diffusion with z-dependent conductivity k(z)
    k_z = jnp.array([1.0, 2.0, 4.0, 8.0])[None, None, :, None, None]

    @jax.jit
    def K_matvec(u):
        return jax.grad(
            lambda w: 0.5
            * op.integrate(
                jnp.sum(k_z * op.grad(V.primal_to_physical(w).u) ** 2, axis=-1)
            )
        )(u)

    # Dense exact solve on tiny grid via CG
    from soldis.linear import CG

    cg = CG(tol=1e-12, maxiter=500)
    M_bulk = make_green_preconditioner(
        BulkGreenOperator.from_residual(
            lambda u_flat: jax.grad(
                lambda uf: 0.5
                * space.cell_volume
                * jnp.sum(op.grad(uf.reshape(V.canonical_shape)) ** 2, axis=(-2, -1)).mean(axis=-1).sum()
            )(u_flat),
            V,
        )
    )

    def solve_fn(f):
        sol, _ = cg(K_matvec, f, M=M_bulk)
        return sol

    S_op = SurfaceGreenOperator.from_surface_solve(
        solve_fn, V, axis="z", side="min"
    )
    v_face = jax.random.normal(jax.random.PRNGKey(7), S_op.free_face.shape)
    y_surf = S_op.apply(v_face)

    f_3d = _scatter_face(V, v_face, 2, 0, (0,), S_op.free_face)
    y_exact = _extract_face(solve_fn(f_3d), 2, 0, (0,), S_op.free_face)
    np.testing.assert_allclose(y_surf, y_exact, atol=1e-10, rtol=1e-10)

    # Non-periodic tangential axis must raise ValueError
    space_np = SpectralSpace(
        lengths=(1.0, 1.0), shape=(4, 4), non_periodic_axes=("x", "y"), transform=RFFTTransform(dim=2)
    )
    V_np = SolutionSpace(space_np, u=Field(shape=(), x="neumann", y="neumann"))
    with pytest.raises(ValueError, match="periodic tangential axes"):
        SurfaceGreenOperator.from_surface_solve(lambda f: f, V_np, axis="y", side="min")


def test_surface_green_from_symbol_and_kernel_2d():
    space2d = SpectralSpace(lengths=(2.0, 2.0), shape=(16, 16), transform=RFFTTransform(dim=2))

    # Screened Poisson kernel: K_hat(xi) = 1 / (1 + |xi|^2)
    S_sym = SurfaceGreenOperator.from_symbol(
        lambda xi: 1.0 / (1.0 + xi[0] ** 2 + xi[1] ** 2),
        space2d,
    )
    v = jax.random.normal(jax.random.PRNGKey(3), (16, 16, 1))
    y = S_sym.apply(v)
    assert y.shape == (16, 16, 1)

    # Check (I - laplacian) y == v in Fourier space
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(16, d=2.0 / 16)[:, None]
    ky = 2.0 * jnp.pi * jnp.fft.rfftfreq(16, d=2.0 / 16)[None, :]
    v_back = jnp.fft.irfft2((1.0 + kx**2 + ky**2) * jnp.fft.rfft2(y[..., 0]), s=(16, 16))
    np.testing.assert_allclose(v_back, v[..., 0], atol=1e-12)

    # Kernel constructor: Gaussian kernel
    S_ker = SurfaceGreenOperator.from_kernel(
        lambda dx: jnp.exp(-(dx[0] ** 2 + dx[1] ** 2)),
        space2d,
    )
    assert S_ker.g_hat.shape == (16, 9, 1, 1)
    assert jnp.all(jnp.isfinite(S_ker.apply(v)))


@pytest.mark.parametrize("mode", ["cg", "cholesky"])
def test_surface_woodbury_preconditioner_exact_inverse(mode):
    Nx, Ny = 10, 6
    space = SpectralSpace(
        lengths=(2.0, 1.0),
        shape=(Nx, Ny),
        non_periodic_axes=("x", "y"),
        transform=RFFTTransform(dim=2),
    )
    scheme = QuadFullScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(
        space,
        u=Field(shape=(2,), x="neumann", y={"min": "neumann", "max": "dirichlet"}),
    )
    G_bulk = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)

    # Surface energy: 0.5 * k_y * sum u_y(x, 0)^2
    k_y = 25.0

    def surf_energy(u):
        return 0.5 * k_y * jnp.sum(u[:, 0, 1] ** 2)

    wb = make_surface_woodbury_preconditioner(
        G_bulk, V, axis="y", side="min", components=(1,), mode=mode, cg_tol=1e-10
    )
    u0 = V.zeros()
    state = wb.factor(surf_energy, u0)
    M_wood = wb.make_preconditioner(state)

    # Verify M_wood( (G_bulk^+ + B^T D B) v ) == v for v = G_bulk(r) in range(G_bulk)
    r_test = V.apply_mask(jax.random.normal(jax.random.PRNGKey(9), V.shape))
    v = G_bulk(r_test)
    # Since G_bulk(r_test) = v, G_bulk^+ v == r_test (projected onto range of G_bulk)
    Kv = r_test + jax.grad(surf_energy)(v)
    v_rec = M_wood(Kv)

    tol = 1e-11 if mode == "cholesky" else 1e-8
    np.testing.assert_allclose(v_rec, v, atol=tol, rtol=tol)


def test_hex_full_scheme_no_checkerboard():
    Nx, Ny, Nz = 8, 8, 6
    space = SpectralSpace(
        lengths=(2.0, 2.0, 1.5),
        shape=(Nx, Ny, Nz),
        non_periodic_axes=("z",),
        transform=RFFTTransform(dim=3),
    )
    scheme = HexFullScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    assert scheme.gradient_operator.shape[-2:] == (8, 3)
    # 3D Nyquist mode must be non-zero (unlike Tetra2Scheme)
    assert float(jnp.linalg.norm(scheme.gradient_operator[Nx // 2, Ny // 2, Nz])) > 1.0

    V = SolutionSpace(
        space, u=Field(shape=(3,), z={"min": "neumann", "max": "dirichlet"})
    )
    G_bulk = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)
    S_op = SurfaceGreenOperator.from_bulk(G_bulk, axis="z", side="min", components=(2,))
    g_p = S_op.g_plane()[..., 0, 0]
    # Odd-parity neighbor (0, 1) must be coupled (non-zero)
    assert abs(float(g_p[0, 1])) > 1e-5
