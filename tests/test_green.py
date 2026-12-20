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


def test_make_green_preconditioner_casts_symbol_dtype():
    space = SpectralSpace(
        lengths=(2.0, 2.0), shape=(8, 8), transform=RFFTTransform(dim=2)
    )
    scheme = QuadFullScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(space, u=Field(shape=(2,)))

    G_gen_64 = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)
    G_iso_64 = BulkGreenOperator.from_isotropic(scheme, 1.5, 2.5, V)

    G_gen_32 = make_green_preconditioner(G_gen_64, dtype=jnp.float32)
    G_iso_32 = make_green_preconditioner(G_iso_64, dtype=jnp.float32)

    assert G_gen_32.G_hat.dtype == jnp.complex64
    assert G_iso_32._symbol.g.dtype == jnp.float32
    assert G_iso_32._symbol.h.dtype == jnp.float32
    assert G_iso_32._symbol.alpha.dtype == jnp.float32
    assert G_iso_32._symbol.lam0.dtype == jnp.float32
    assert G_iso_32._symbol.mu0.dtype == jnp.float32
    assert G_iso_32._symbol.ok.dtype == jnp.bool_

    r = jax.random.normal(jax.random.PRNGKey(42), V.shape, dtype=jnp.float64)
    out_gen_32 = G_gen_32(r)
    out_iso_32 = G_iso_32(r)
    assert out_gen_32.dtype == jnp.float64
    assert out_iso_32.dtype == jnp.float64
    np.testing.assert_allclose(out_gen_32, G_gen_64(r), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_iso_32, G_iso_64(r), rtol=1e-5, atol=1e-5)


def test_surface_green_from_symbol_and_kernel_non_periodic_solution_space():
    space = SpectralSpace(
        lengths=(2.0, 1.0),
        shape=(8, 6),
        non_periodic_axes=("x", "y"),
        transform=RFFTTransform(dim=2),
    )
    V = SolutionSpace(
        space, u=Field(shape=(), x="neumann", y={"min": "neumann", "max": "dirichlet"})
    )

    # Trapezoidal uniform load on x in [0, Lx] (0.5 at endpoints, 1.0 in interior)
    v_trap = jnp.ones((V.node_shape[0], 1), dtype=jnp.float64)
    v_trap = v_trap.at[0, 0].set(0.5).at[-1, 0].set(0.5)
    v_rand = jax.random.normal(jax.random.PRNGKey(11), (V.node_shape[0], 1))

    # Identity symbol: verify tangential scale=2.0 and no normal-axis 0.25 leak
    S_sym_0 = SurfaceGreenOperator.from_symbol(
        lambda xi: jnp.ones_like(xi[0]), V, axis="y", side="min"
    )
    S_sym_3 = SurfaceGreenOperator.from_symbol(
        lambda xi: jnp.ones_like(xi[0]), V, axis="y", plane_idx=3
    )
    for S_sym in (S_sym_0, S_sym_3):
        y_trap = S_sym.apply(v_trap)
        np.testing.assert_allclose(y_trap, 1.0, atol=1e-12)
        S_dense = S_sym.to_dense()
        np.testing.assert_allclose(S_dense, S_dense.T, atol=1e-12)
        np.testing.assert_allclose(
            S_dense @ v_rand[S_sym.free_face],
            S_sym.apply(v_rand)[S_sym.free_face],
            atol=1e-12,
        )

    # Gaussian kernel: internal plane must match boundary plane identically
    S_ker_0 = SurfaceGreenOperator.from_kernel(
        lambda dx: jnp.exp(-(dx[0] ** 2)), V, axis="y", side="min"
    )
    S_ker_3 = SurfaceGreenOperator.from_kernel(
        lambda dx: jnp.exp(-(dx[0] ** 2)), V, axis="y", plane_idx=3
    )
    np.testing.assert_allclose(
        S_ker_3.apply(v_rand), S_ker_0.apply(v_rand), atol=1e-12
    )
    S_ker_dense = S_ker_0.to_dense()
    np.testing.assert_allclose(S_ker_dense, S_ker_dense.T, atol=1e-12)
    np.testing.assert_allclose(
        S_ker_dense @ v_rand[S_ker_0.free_face],
        S_ker_0.apply(v_rand)[S_ker_0.free_face],
        atol=1e-12,
    )


def test_surface_green_nodal_scaling():
    space2d = SpectralSpace(
        lengths=(2.0, 4.0), shape=(8, 16), transform=RFFTTransform(dim=2)
    )
    cell_area = (2.0 / 8) * (4.0 / 16)
    p = jax.random.normal(jax.random.PRNGKey(21), (8, 16, 1))

    sym_fn = lambda xi: 1.0 / (1.0 + xi[0] ** 2 + xi[1] ** 2)
    S_sym = SurfaceGreenOperator.from_symbol(sym_fn, space2d)
    S_sym_nodal = SurfaceGreenOperator.from_symbol(sym_fn, space2d, nodal=True)
    np.testing.assert_allclose(S_sym_nodal.g_hat, S_sym.g_hat / cell_area, atol=1e-12)
    np.testing.assert_allclose(
        S_sym_nodal.apply(p * cell_area), S_sym.apply(p), atol=1e-12
    )

    ker_fn = lambda dx: jnp.exp(-(dx[0] ** 2 + dx[1] ** 2))
    S_ker = SurfaceGreenOperator.from_kernel(ker_fn, space2d)
    S_ker_nodal = SurfaceGreenOperator.from_kernel(ker_fn, space2d, nodal=True)
    np.testing.assert_allclose(S_ker_nodal.g_hat, S_ker.g_hat / cell_area, atol=1e-12)
    np.testing.assert_allclose(
        S_ker_nodal.apply(p * cell_area), S_ker.apply(p), atol=1e-12
    )


@pytest.mark.parametrize("use_rfft", [True, False])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_surface_green_from_bulk_all_axes_and_parities(use_rfft, axis):
    ax_idx = {"x": 0, "y": 1, "z": 2}[axis]
    tr = RFFTTransform(dim=3) if use_rfft else FFTTransform(dim=3)
    space = SpectralSpace(
        lengths=(2.0, 1.5, 1.0),
        shape=(6, 4, 6),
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
    G_bulk = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)
    comps = (0, 2)

    for plane_idx in (0, 2):
        S_op = SurfaceGreenOperator.from_bulk(
            G_bulk, axis=axis, plane_idx=plane_idx, components=comps
        )
        v_face = jax.random.normal(jax.random.PRNGKey(30 + ax_idx + plane_idx), S_op.free_face.shape)
        y_surf = S_op.apply(v_face)
        v_3d = _scatter_face(V, v_face, ax_idx, plane_idx, comps, S_op.free_face)
        y_bulk = _extract_face(G_bulk(v_3d), ax_idx, plane_idx, comps, S_op.free_face)
        np.testing.assert_allclose(y_surf, y_bulk, atol=1e-12, rtol=1e-12)


def test_surface_green_from_bulk_odd_normal_axis():
    space = SpectralSpace(
        lengths=(2.0, 1.5),
        shape=(7, 5),
        transform=RFFTTransform(dim=2),
    )
    scheme = QuadFullScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(space, u=Field(shape=(2,)))
    G_bulk = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)

    S_op = SurfaceGreenOperator.from_bulk(G_bulk, axis="y", plane_idx=2, components=(0, 1))
    v_face = jax.random.normal(jax.random.PRNGKey(41), S_op.free_face.shape)
    y_surf = S_op.apply(v_face)
    v_2d = _scatter_face(V, v_face, 1, 2, (0, 1), S_op.free_face)
    y_bulk = _extract_face(G_bulk(v_2d), 1, 2, (0, 1), S_op.free_face)
    np.testing.assert_allclose(y_surf, y_bulk, atol=1e-12, rtol=1e-12)


def test_surface_green_mixed_precision_dtype():
    space = SpectralSpace(
        lengths=(2.0, 1.5),
        shape=(8, 6),
        non_periodic_axes=("y",),
        transform=RFFTTransform(dim=2),
    )
    scheme = QuadFullScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(
        space, u=Field(shape=(2,), y={"min": "neumann", "max": "dirichlet"})
    )
    G_64 = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)
    G_32 = make_green_preconditioner(G_64, dtype=jnp.float32)

    S_64 = SurfaceGreenOperator.from_bulk(G_64, axis="y", side="min")
    S_32 = SurfaceGreenOperator.from_bulk(G_32, axis="y", side="min")
    assert S_32.dtype == jnp.float32
    assert S_32.g_hat.dtype == jnp.complex64
    assert S_32.w_inv_face.dtype == jnp.float32

    v = jax.random.normal(jax.random.PRNGKey(51), S_64.free_face.shape, dtype=jnp.float64)
    y_32 = S_32.apply(v)
    assert y_32.dtype == jnp.float64
    np.testing.assert_allclose(y_32, S_64.apply(v), rtol=1e-5, atol=1e-5)

    S_cast = S_64.astype(jnp.float32)
    assert S_cast.g_hat.dtype == jnp.complex64
    assert S_cast.w_inv_face.dtype == jnp.float32
    np.testing.assert_allclose(S_cast.apply(v), S_64.apply(v), rtol=1e-5, atol=1e-5)

    space2d = SpectralSpace(
        lengths=(2.0, 2.0), shape=(8, 8), transform=RFFTTransform(dim=2)
    )
    sym_fn = lambda xi: 1.0 / (1.0 + xi[0] ** 2 + xi[1] ** 2)
    S_sym_64 = SurfaceGreenOperator.from_symbol(sym_fn, space2d)
    S_sym_32 = SurfaceGreenOperator.from_symbol(sym_fn, space2d, dtype=jnp.float32)
    assert S_sym_32.g_hat.dtype == jnp.complex64
    assert S_sym_32.w_inv_face.dtype == jnp.float32
    v2 = jax.random.normal(jax.random.PRNGKey(52), (8, 8, 1), dtype=jnp.float64)
    y_sym_32 = S_sym_32.apply(v2)
    assert y_sym_32.dtype == jnp.float64
    np.testing.assert_allclose(y_sym_32, S_sym_64.apply(v2), rtol=1e-5, atol=1e-5)


def test_surface_green_inverse_dtn():
    # 1. Periodic 2D from_symbol (scalar)
    space2d = SpectralSpace(
        lengths=(2.0, 3.0), shape=(8, 10), transform=RFFTTransform(dim=2)
    )
    S_sym = SurfaceGreenOperator.from_symbol(
        lambda xi: 1.0 / (2.0 + xi[0] ** 2 + xi[1] ** 2), space2d
    )
    S_sym_inv = S_sym.inverse()
    u2 = jax.random.normal(jax.random.PRNGKey(61), (8, 10, 1))
    np.testing.assert_allclose(S_sym.apply(S_sym_inv.apply(u2)), u2, atol=1e-12)
    np.testing.assert_allclose(S_sym_inv.apply(S_sym.apply(u2)), u2, atol=1e-12)
    S_d = S_sym.to_dense()
    S_inv_d = S_sym_inv.to_dense()
    np.testing.assert_allclose(S_inv_d @ S_d, jnp.eye(S_d.shape[0]), atol=1e-12)

    # 2. Periodic tangential + non-periodic z from_surface_solve (layered slab)
    sp3 = SpectralSpace(
        lengths=(1.5, 1.5, 1.0),
        shape=(6, 6, 4),
        non_periodic_axes=("z",),
        transform=RFFTTransform(dim=3),
    )
    sch3 = HexFullScheme(space=sp3)
    op3 = SpectralOperator(scheme=sch3, space=sp3)
    V3 = SolutionSpace(sp3, u=Field(shape=(), z={"min": "neumann", "max": "dirichlet"}))
    k_z = jnp.array([1.0, 2.0, 4.0, 8.0])[None, None, :, None, None]

    @jax.jit
    def K_mv(u):
        return jax.grad(
            lambda w: 0.5
            * op3.integrate(
                jnp.sum(k_z * op3.grad(V3.primal_to_physical(w).u) ** 2, axis=-1)
            )
        )(u)

    from soldis.linear import CG

    M3 = make_green_preconditioner(
        BulkGreenOperator.from_residual(
            lambda uf: jax.grad(
                lambda x: 0.5
                * sp3.cell_volume
                * jnp.sum(op3.grad(x.reshape(V3.canonical_shape)) ** 2, axis=(-2, -1))
                .mean(axis=-1)
                .sum()
            )(uf),
            V3,
        )
    )
    cg = CG(tol=1e-12, maxiter=500)
    S_lay = SurfaceGreenOperator.from_surface_solve(
        lambda f: cg(K_mv, f, M=M3)[0], V3, axis="z", side="min"
    )
    S_lay_inv = S_lay.inverse()
    u_lay = jax.random.normal(jax.random.PRNGKey(62), S_lay.free_face.shape)
    np.testing.assert_allclose(S_lay.apply(S_lay_inv.apply(u_lay)), u_lay, atol=1e-11)
    np.testing.assert_allclose(S_lay_inv.apply(S_lay.apply(u_lay)), u_lay, atol=1e-11)

    # 3. Non-periodic pure Neumann (boundary & internal plane) and pure Dirichlet
    sp_np = SpectralSpace(
        lengths=(2.0, 1.5, 1.0),
        shape=(6, 4, 4),
        non_periodic_axes=("x", "y", "z"),
        transform=RFFTTransform(dim=3),
    )
    sch_np = Tetra2Scheme(space=sp_np)
    op_np = SpectralOperator(scheme=sch_np, space=sp_np)
    for bc_x in ("neumann", "dirichlet"):
        V_np = SolutionSpace(
            sp_np,
            u=Field(
                shape=(3,),
                x=bc_x,
                y="neumann",
                z={"min": "neumann", "max": "dirichlet"},
            ),
        )
        G_np = BulkGreenOperator.from_residual(
            _elastic_energy_ref(op_np, sp_np, V_np), V_np
        )
        for plane_idx in (0, 2):
            S_np = SurfaceGreenOperator.from_bulk(
                G_np, axis="z", plane_idx=plane_idx, components=(2,)
            )
            S_np_inv = S_np.inverse()
            u_np = jnp.where(
                S_np.free_face,
                jax.random.normal(jax.random.PRNGKey(63 + plane_idx), S_np.free_face.shape),
                0.0,
            )
            np.testing.assert_allclose(
                S_np.apply(S_np_inv.apply(u_np)), u_np, atol=1e-11, rtol=1e-11
            )
            S_m = S_np.to_dense()
            S_im = S_np_inv.to_dense()
            np.testing.assert_allclose(S_im @ S_m, jnp.eye(S_m.shape[0]), atol=1e-11)

    # 4. Mixed-precision float32 preserved by inverse()
    S_32 = S_sym.astype(jnp.float32)
    S_32_inv = S_32.inverse()
    assert S_32_inv.dtype == jnp.float32
    assert S_32_inv.g_hat.dtype == jnp.complex64
    assert S_32_inv.w_inv_face.dtype == jnp.float32
    np.testing.assert_allclose(
        S_32_inv.apply(u2), S_sym_inv.apply(u2), rtol=1e-5, atol=1e-5
    )


def test_surface_woodbury_preconditioner_general_non_diagonal():
    space = SpectralSpace(
        lengths=(2.0, 1.0),
        shape=(10, 6),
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

    T, beta = 15.0, 40.0

    def surf_energy(u):
        du = jnp.diff(u[:, 0, 1])
        return jnp.sum(0.5 * T * du**2 + 0.25 * beta * du**4)

    u0 = jax.random.normal(jax.random.PRNGKey(70), V.shape) * 0.05
    wb = make_surface_woodbury_preconditioner(
        G_bulk, V, axis="y", side="min", components=(1,), mode="general", cg_tol=1e-11
    )
    state = wb.factor(surf_energy, u0)
    M_wood = wb.make_preconditioner(state)

    r_test = V.apply_mask(jax.random.normal(jax.random.PRNGKey(71), V.shape))
    v = G_bulk(r_test)
    Ks_v = jax.jvp(jax.grad(surf_energy), (u0,), (v,))[1]
    Kv = r_test + Ks_v

    v_rec = M_wood(Kv)
    np.testing.assert_allclose(v_rec, v, atol=1e-8, rtol=1e-8)

    # Zero RHS must return zeros with no NaNs
    z_out = M_wood(V.zeros())
    assert jnp.all(jnp.isfinite(z_out))
    np.testing.assert_allclose(z_out, 0.0, atol=1e-14)

    # Pytree compatibility inside @jax.jit
    v_jit = jax.jit(lambda fn, x: fn(x))(M_wood, Kv)
    np.testing.assert_allclose(v_jit, v, atol=1e-8, rtol=1e-8)


def test_surface_green_cross_plane_transfer():
    # 1. 3D all-non-periodic from_bulk: boundary->interior & boundary->opposite face
    space = SpectralSpace(
        lengths=(2.0, 1.5, 1.0),
        shape=(6, 4, 4),
        non_periodic_axes=("x", "y", "z"),
        transform=RFFTTransform(dim=3),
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
    G_bulk = BulkGreenOperator.from_residual(_elastic_energy_ref(op, space, V), V)
    comps = (0, 2)
    Nz = space.shape[2]

    for src_idx, obs_idx in ((0, 2), (0, Nz)):
        S_cross = SurfaceGreenOperator.from_bulk(
            G_bulk, axis="z", plane_idx=src_idx, obs_plane_idx=obs_idx, components=comps
        )
        v_src = jax.random.normal(jax.random.PRNGKey(80 + obs_idx), S_cross.free_face.shape)
        y_surf = S_cross.apply(v_src)
        free_src = S_cross.free_face if S_cross.free_face_src is None else S_cross.free_face_src
        v_3d = _scatter_face(V, v_src, 2, src_idx, comps, free_src)
        y_bulk = _extract_face(G_bulk(v_3d), 2, obs_idx, comps, S_cross.free_face)
        np.testing.assert_allclose(y_surf, y_bulk, atol=1e-12, rtol=1e-12)

        S_d = S_cross.to_dense(chunk_size=16)
        np.testing.assert_allclose(
            S_d @ v_src[free_src], y_surf[S_cross.free_face], atol=1e-12, rtol=1e-12
        )

    # Reciprocity: S_{top, bot} == S_{bot, top}^T
    S_10 = SurfaceGreenOperator.from_bulk(
        G_bulk, axis="z", plane_idx=0, obs_plane_idx=Nz, components=comps
    )
    S_01 = SurfaceGreenOperator.from_bulk(
        G_bulk, axis="z", plane_idx=Nz, obs_plane_idx=0, components=comps
    )
    np.testing.assert_allclose(S_10.to_dense(), S_01.to_dense().T, atol=1e-12, rtol=1e-12)

    # 2. 3D layered slab from_surface_solve with tuple obs_plane_idx=(0, 2) (1 solve total)
    sp3 = SpectralSpace(
        lengths=(1.5, 1.5, 1.0),
        shape=(6, 6, 4),
        non_periodic_axes=("z",),
        transform=RFFTTransform(dim=3),
    )
    sch3 = HexFullScheme(space=sp3)
    op3 = SpectralOperator(scheme=sch3, space=sp3)
    V3 = SolutionSpace(sp3, u=Field(shape=(), z={"min": "neumann", "max": "dirichlet"}))
    k_z = jnp.array([1.0, 2.0, 4.0, 8.0])[None, None, :, None, None]

    @jax.jit
    def K_mv(u):
        return jax.grad(
            lambda w: 0.5
            * op3.integrate(
                jnp.sum(k_z * op3.grad(V3.primal_to_physical(w).u) ** 2, axis=-1)
            )
        )(u)

    from soldis.linear import CG

    M3 = make_green_preconditioner(
        BulkGreenOperator.from_residual(
            lambda uf: jax.grad(
                lambda x: 0.5
                * sp3.cell_volume
                * jnp.sum(op3.grad(x.reshape(V3.canonical_shape)) ** 2, axis=(-2, -1))
                .mean(axis=-1)
                .sum()
            )(uf),
            V3,
        )
    )
    cg = CG(tol=1e-12, maxiter=500)
    solve_fn = lambda f: cg(K_mv, f, M=M3)[0]
    S_00, S_20 = SurfaceGreenOperator.from_surface_solve(
        solve_fn, V3, axis="z", side="min", obs_plane_idx=(0, 2)
    )
    v_bot = jax.random.normal(jax.random.PRNGKey(85), S_00.free_face.shape)
    f_3d = _scatter_face(V3, v_bot, 2, 0, (0,), S_00.free_face)
    u_3d = solve_fn(f_3d)
    np.testing.assert_allclose(
        S_00.apply(v_bot), _extract_face(u_3d, 2, 0, (0,), S_00.free_face), atol=1e-10
    )
    np.testing.assert_allclose(
        S_20.apply(v_bot), _extract_face(u_3d, 2, 2, (0,), S_20.free_face), atol=1e-10
    )
