"""Unit tests for StaggeredScheme, Field(location=...), and multi-field generic preconditioner."""

import jax
import jax.numpy as jnp
import pytest
from jax.scipy.sparse.linalg import gmres as jax_gmres

from xpektra import (
    Field,
    RFFTTransform,
    SolutionSpace,
    SpectralOperator,
    SpectralSpace,
    StaggeredScheme,
    linalg,
    make_generic_preconditioner,
)

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("shape", [(8, 8), (9, 7), (6, 6, 6)])
def test_staggered_real_matches_fourier(shape):
    dim = len(shape)
    lengths = tuple(1.0 + 0.2 * d for d in range(dim))
    space = SpectralSpace(lengths=lengths, shape=shape, transform=RFFTTransform(dim=dim))
    scheme = StaggeredScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)

    key = jax.random.PRNGKey(42)
    u = jax.random.normal(key, shape + (dim,))
    u_hat = space.transform.forward(u)

    # grad
    g_real = op.grad(u)
    g_fourier = space.transform.inverse(scheme.apply_gradient(u_hat)).real
    assert g_real.shape == shape + (1, dim, dim)
    assert jnp.allclose(g_real, g_fourier, atol=1e-12)

    # sym_grad
    e_real = op.sym_grad(u)
    e_fourier = space.transform.inverse(scheme.apply_symmetric_gradient(u_hat)).real
    assert jnp.allclose(e_real, e_fourier, atol=1e-12)
    assert jnp.allclose(e_real, jnp.swapaxes(e_real, -1, -2), atol=1e-14)

    # rank-1 div (face -> cell)
    div_u_real = op.div(u)
    div_u_fourier = space.transform.inverse(scheme.apply_divergence(u_hat)).real
    assert div_u_real.shape == shape + (1,)
    assert jnp.allclose(div_u_real, div_u_fourier, atol=1e-12)
    assert jnp.allclose(div_u_real, linalg.trace(g_real), atol=1e-12)

    # rank-2 div (staggered tensor -> face)
    sig = jax.random.normal(jax.random.PRNGKey(7), shape + (1, dim, dim))
    sig_hat = space.transform.forward(sig)
    div_s_real = op.div(sig)
    div_s_fourier = space.transform.inverse(scheme.apply_divergence(sig_hat)).real
    assert div_s_real.shape == shape + (dim,)
    assert jnp.allclose(div_s_real, div_s_fourier, atol=1e-12)

    # eval (face -> cell midpoint)
    ev_real = op.eval(u)
    ev_fourier = space.transform.inverse(scheme.apply_interpolation(u_hat)).real
    assert ev_real.shape == shape + (1, dim)
    assert jnp.allclose(ev_real, ev_fourier, atol=1e-12)

    # laplacian
    lap_real = op.laplacian(u)
    lap_fourier = space.transform.inverse(scheme.apply_laplacian(u_hat)).real
    assert jnp.allclose(lap_real, lap_fourier, atol=1e-12)


@pytest.mark.parametrize("shape", [(8, 8), (7, 9), (6, 8, 6)])
def test_staggered_exact_adjointness(shape):
    dim = len(shape)
    space = SpectralSpace(
        lengths=(1.0,) * dim, shape=shape, transform=RFFTTransform(dim=dim)
    )
    op = SpectralOperator(scheme=StaggeredScheme(space=space), space=space)

    u = jax.random.normal(jax.random.PRNGKey(1), shape + (dim,))
    sig = jax.random.normal(jax.random.PRNGKey(2), shape + (1, dim, dim))
    sig_sym = 0.5 * (sig + jnp.swapaxes(sig, -1, -2))

    # <grad(u), sig> == -<u, div(sig)>
    lhs = jnp.sum(op.grad(u) * sig)
    rhs = -jnp.sum(u * op.div(sig))
    assert jnp.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # <sym_grad(u), sig_sym> == -<u, div(sig_sym)>
    lhs_s = jnp.sum(op.sym_grad(u) * sig_sym)
    rhs_s = -jnp.sum(u * op.div(sig_sym))
    assert jnp.allclose(lhs_s, rhs_s, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_edge_average_and_harmonic(dim):
    shape = (6,) * dim
    space = SpectralSpace(
        lengths=(1.0,) * dim, shape=shape, transform=RFFTTransform(dim=dim)
    )
    scheme = StaggeredScheme(space=space)

    # Constant field -> constant everywhere
    c = jnp.full(shape, 3.5)
    assert jnp.allclose(scheme.edge_average(c), 3.5)
    assert jnp.allclose(scheme.edge_average(c, harmonic=True), 3.5)

    # Variable field -> symmetric tensor, diagonal equals input, harmonic <= arithmetic
    a = 1.0 + 10.0 * jax.random.uniform(jax.random.PRNGKey(0), shape)
    arith = scheme.edge_average(a, harmonic=False)
    harm = scheme.edge_average(a, harmonic=True)
    assert arith.shape == shape + (dim, dim)
    assert jnp.allclose(arith, jnp.swapaxes(arith, -1, -2))
    assert jnp.allclose(harm, jnp.swapaxes(harm, -1, -2))
    for i in range(dim):
        assert jnp.allclose(arith[..., i, i], a)
        assert jnp.allclose(harm[..., i, i], a)
    assert jnp.all(harm <= arith + 1e-12)


def test_field_location_validation():
    f_node = Field(shape=(2,))
    assert f_node.location == "node"
    assert Field(shape=(), location="cell").location == "cell"
    assert Field(shape=(2,), location="face").location == "face"

    with pytest.raises(ValueError, match="Invalid field location"):
        Field(shape=(), location="invalid")  # type: ignore[arg-type]

    with pytest.raises(NotImplementedError, match="Non-periodic"):
        Field(shape=(), location="cell", y="dirichlet")


def test_staggered_darcy_exact_conservation_and_preconditioner():
    """2D RT0-DG0 Darcy with partial nullspace at xi=0 (d=3) using make_generic_preconditioner."""
    N, L = 16, 1.0
    space = SpectralSpace(lengths=(L, L), shape=(N, N), transform=RFFTTransform(dim=2))
    op = SpectralOperator(scheme=StaggeredScheme(space=space), space=space)
    V = SolutionSpace(
        space,
        q=Field(shape=(2,), location="face"),
        p=Field(shape=(), location="cell"),
    )

    c = jnp.linspace(0.0, L, N, endpoint=False) + 0.5 * (L / N)
    X, Y = jnp.meshgrid(c, c, indexing="ij")
    k_inv = jnp.where(X < 0.5, 1.0, 0.1)
    f_src = jnp.sin(2.0 * jnp.pi * X) * jnp.cos(2.0 * jnp.pi * Y)

    def rt0_mass(q, k_inv_field):
        # Exact 1D linear integral per component
        q0_L, q0_R = q[..., 0], jnp.roll(q[..., 0], -1, axis=0)
        q1_L, q1_R = q[..., 1], jnp.roll(q[..., 1], -1, axis=1)
        m0 = (q0_L**2 + q0_L * q0_R + q0_R**2) / 3.0
        m1 = (q1_L**2 + q1_L * q1_R + q1_R**2) / 3.0
        return 0.5 * k_inv_field * (m0 + m1)

    @jax.jit
    def lagrangian(z, k_inv_field, f):
        st = V.primal_to_extended(z)
        div_q = op.div(st.q)[..., 0]
        return space.cell_volume * jnp.sum(rt0_mass(st.q, k_inv_field) - st.p * div_q - f * st.p)

    res = jax.jit(jax.grad(lagrangian))
    k0 = float(0.5 * (k_inv.min() + k_inv.max()))
    k_ref = jnp.full((N, N), k0)

    def lag_ref(z_flat):
        return lagrangian(z_flat.reshape(V.canonical_shape), k_ref, jnp.zeros((N, N)))

    M_inv = make_generic_preconditioner(jax.grad(lag_ref), solution_space=V, dtype=jnp.float32)

    rhs = -res(V.zeros(), k_inv, f_src)
    matvec = jax.jit(lambda v: jax.jvp(lambda w: res(w, k_inv, f_src), (V.zeros(),), (v,))[1])
    z_sol, _ = jax_gmres(matvec, rhs, M=M_inv, tol=1e-10, atol=0.0, restart=30, maxiter=50)

    st = V.primal_to_extended(z_sol)
    div_q = op.div(st.q)[..., 0]
    # Exact cell-by-cell local mass conservation: div(q) == -f (sign from -p*div_q - f*p)
    assert float(jnp.max(jnp.abs(div_q + f_src))) < 1e-10


def test_staggered_hellinger_reissner_5field_generic_preconditioner():
    """2D 5-field Hellinger-Reissner (d=5 -> pinv fallback) matches exact 1D laminate."""
    N, L = 8, 1.0
    space = SpectralSpace(lengths=(L, L), shape=(N, N), transform=RFFTTransform(dim=2))
    scheme = StaggeredScheme(space=space)
    op = SpectralOperator(scheme=scheme, space=space)
    V = SolutionSpace(
        space,
        sig=Field(shape=(3,), location="cell"),
        u=Field(shape=(2,), location="face"),
    )

    c = jnp.linspace(0.0, L, N, endpoint=False) + 0.5 * (L / N)
    X, _ = jnp.meshgrid(c, c, indexing="ij")
    E = jnp.where((X >= 0.25) & (X < 0.75), 1e3, 1.0)
    nu = 0.3
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    c_kappa = 1.0 / (lam + mu)
    c_mu = 1.0 / mu
    c_mu_corner = scheme.edge_average(c_mu)[..., 0, 1]
    eps0 = jnp.array([[1.0, 0.0], [0.0, 0.0]])

    def pack_sig(s):
        s_xx, s_yy, s_xy = s[..., 0], s[..., 1], s[..., 2]
        return jnp.stack(
            [jnp.stack([s_xx, s_xy], axis=-1), jnp.stack([s_xy, s_yy], axis=-1)],
            axis=-2,
        )[..., None, :, :]

    @jax.jit
    def lagrangian(z, ck, cm, cmc, e0):
        st = V.primal_to_extended(z)
        s_xx, s_yy, s_xy = st.sig[..., 0], st.sig[..., 1], st.sig[..., 2]
        psi_star = (
            (ck / 8.0) * (s_xx + s_yy) ** 2
            + (cm / 8.0) * (s_xx - s_yy) ** 2
            + (cmc / 2.0) * s_xy**2
        )
        macro_w = s_xx * e0[0, 0] + s_yy * e0[1, 1] + 2.0 * s_xy * e0[0, 1]
        div_s = op.div(pack_sig(st.sig))
        return space.cell_volume * jnp.sum(psi_star - macro_w + jnp.sum(st.u * div_s, axis=-1))

    res = jax.jit(jax.grad(lagrangian))
    ck0 = float(0.5 * (c_kappa.min() + c_kappa.max()))
    cm0 = float(0.5 * (c_mu.min() + c_mu.max()))

    def lag_ref(z_flat):
        return lagrangian(
            z_flat.reshape(V.canonical_shape),
            jnp.full((N, N), ck0),
            jnp.full((N, N), cm0),
            jnp.full((N, N), cm0),
            jnp.zeros((2, 2)),
        )

    M_inv = make_generic_preconditioner(jax.grad(lag_ref), solution_space=V, dtype=jnp.float32)

    rhs = -res(V.zeros(), c_kappa, c_mu, c_mu_corner, eps0)
    matvec = jax.jit(
        lambda v: jax.jvp(lambda w: res(w, c_kappa, c_mu, c_mu_corner, eps0), (V.zeros(),), (v,))[1]
    )
    z_sol, _ = jax_gmres(matvec, rhs, M=M_inv, tol=1e-10, atol=0.0, restart=20, maxiter=50)
    st = V.primal_to_extended(z_sol)

    M_mat = 1.0 * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    sig_exact = 1.0 / (0.5 / M_mat + 0.5 / (1e3 * M_mat))
    assert abs(float(jnp.mean(st.sig[..., 0])) - sig_exact) < 1e-10
    assert float(jnp.linalg.norm(op.div(pack_sig(st.sig)))) < 1e-10
