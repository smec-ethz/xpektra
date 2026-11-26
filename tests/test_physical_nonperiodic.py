"""Tests for physical-domain (N+1) evaluation of local {0, 1} stencils on non-periodic spaces."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from xpektra import (
    Field,
    RFFTTransform,
    SolutionSpace,
    SpectralOperator,
    SpectralSpace,
    linalg,
)
from xpektra.scheme import CentralScheme, FourierScheme, QuadFullScheme, Tetra2Scheme


@pytest.mark.parametrize(
    ("shape", "non_periodic", "scheme_cls"),
    [
        ((10, 12), ("y",), QuadFullScheme),
        ((10, 12), ("x", "y"), QuadFullScheme),
        ((6, 6, 8), ("z",), Tetra2Scheme),
        ((6, 6, 6), ("x", "y", "z"), Tetra2Scheme),
    ],
)
def test_physical_matches_extended_energy_residual_and_jvp(
    shape, non_periodic, scheme_cls
):
    ndim = len(shape)
    space = SpectralSpace(
        lengths=(1.0,) * ndim,
        shape=shape,
        non_periodic_axes=non_periodic,
        transform=RFFTTransform(dim=ndim),
    )
    scheme = scheme_cls(space=space)
    op = SpectralOperator(scheme=scheme, space=space)

    bcs_u = {
        ax: {0: ("neumann", "dirichlet"), **{c: "dirichlet" for c in range(1, ndim)}}
        for ax in non_periodic
    }
    bcs_a = {ax: "neumann" for ax in non_periodic}
    V = SolutionSpace(
        space,
        u=Field(shape=(ndim,), **bcs_u),
        alpha=Field(shape=(), **bcs_a),
    )

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)
    lam_phys = 1.0 + jax.random.uniform(k1, shape)
    mu_phys = 0.5 + jax.random.uniform(k2, shape)
    lam_ext = space.extend_cell_field(lam_phys)
    mu_ext = space.extend_cell_field(mu_phys)

    @op.auto_vmap(eps=2, grad_a=1, alpha_q=0)
    def energy_density(eps, alpha_q, grad_a, lam, mu):
        tr = linalg.trace(eps)
        g = (1.0 - alpha_q) ** 2 + 1e-3
        return (
            g * (0.5 * lam * tr**2 + mu * linalg.contract("...ij,...ji->...", eps, eps))
            + 0.5 * linalg.contract("...i,...i->...", grad_a, grad_a)
        )

    @jax.jit
    def E_ext(z):
        st = V.primal_to_extended(z)
        return op.integrate(
            energy_density(
                op.sym_grad(st.u), op.eval(st.alpha), op.grad(st.alpha), lam_ext, mu_ext
            )
        )

    @jax.jit
    def E_phys(z):
        st = V.primal_to_physical(z)
        return op.integrate(
            energy_density(
                op.sym_grad(st.u),
                op.eval(st.alpha),
                op.grad(st.alpha),
                lam_phys,
                mu_phys,
            )
        )

    z = jax.random.normal(k3, V.shape) * 0.1
    v = jax.random.normal(k4, V.shape) * 0.1

    np.testing.assert_allclose(E_phys(z), E_ext(z), rtol=1e-13, atol=1e-13)

    r_ext = jax.jit(jax.grad(E_ext))(z)
    r_phys = jax.jit(jax.grad(E_phys))(z)
    np.testing.assert_allclose(r_phys, r_ext, rtol=1e-13, atol=1e-13)

    kv_ext = jax.jit(lambda w: jax.jvp(jax.grad(E_ext), (z,), (w,))[1])(v)
    kv_phys = jax.jit(lambda w: jax.jvp(jax.grad(E_phys), (z,), (w,))[1])(v)
    np.testing.assert_allclose(kv_phys, kv_ext, rtol=1e-13, atol=1e-13)


def test_auto_vmap_rejects_mixed_physical_and_extended_fields():
    space = SpectralSpace(
        lengths=(1.0, 1.0),
        shape=(8, 8),
        non_periodic_axes=("y",),
        transform=RFFTTransform(dim=2),
    )
    op = SpectralOperator(scheme=QuadFullScheme(space=space), space=space)
    V = SolutionSpace(space, u=Field(shape=(2,), y="dirichlet"))

    @op.auto_vmap(eps=2)
    def psi(eps, lam):
        return lam * linalg.trace(eps) ** 2

    z = V.zeros()
    (u_phys,) = V.primal_to_physical(z)
    (u_ext,) = V.primal_to_extended(z)
    lam_phys = jnp.ones(space.shape)
    lam_ext = space.extend_cell_field(lam_phys)

    with pytest.raises(ValueError, match="Mixed physical/extended"):
        psi(op.sym_grad(u_phys), lam_ext)

    with pytest.raises(ValueError, match="Mixed physical/extended"):
        psi(op.sym_grad(u_ext), lam_phys)


@pytest.mark.parametrize("scheme_cls", [FourierScheme, CentralScheme])
def test_non_unit_stencil_schemes_reject_physical_node_input(scheme_cls):
    space = SpectralSpace(
        lengths=(1.0, 1.0),
        shape=(8, 8),
        non_periodic_axes=("y",),
        transform=RFFTTransform(dim=2),
    )
    op = SpectralOperator(scheme=scheme_cls(space=space), space=space)
    V = SolutionSpace(space, u=Field(shape=(2,), y="dirichlet"))
    (u_phys,) = V.primal_to_physical(V.zeros())

    with pytest.raises(ValueError, match="primal_to_extended"):
        op.sym_grad(u_phys)
