"""Tests for xpektra.autodiff.chunked_grad."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

jax.config.update("jax_enable_x64", True)

from xpektra import (
    RFFTTransform,
    SpectralOperator,
    SpectralSpace,
    chunked_grad,
    linalg,
)
from xpektra.scheme import CentralScheme, FourierScheme, QuadFullScheme, Tetra2Scheme


class Ctx(NamedTuple):
    lam: Array
    mu: Array
    op: SpectralOperator


@pytest.mark.parametrize(
    ("shape", "non_periodic", "scheme_cls", "axis", "n_chunks"),
    [
        ((16, 16), (), QuadFullScheme, "x", 4),
        ((16, 16), (), QuadFullScheme, "y", 4),
        ((16, 12), ("y",), QuadFullScheme, "x", 4),
        ((16, 12), ("y",), QuadFullScheme, "y", 3),
        ((12, 12), ("x", "y"), QuadFullScheme, "x", 3),
        ((8, 8, 8), (), Tetra2Scheme, "x", 4),
        ((8, 8, 8), (), Tetra2Scheme, "z", 2),
        ((8, 8, 8), ("z",), Tetra2Scheme, "z", 4),
        ((8, 6, 6), ("x", "y", "z"), Tetra2Scheme, "x", 4),
    ],
)
def test_chunked_grad_and_jvp_match_standard_grad(
    shape, non_periodic, scheme_cls, axis, n_chunks
):
    ndim = len(shape)
    space = SpectralSpace(
        lengths=(1.0,) * ndim,
        shape=shape,
        non_periodic_axes=non_periodic,
        transform=RFFTTransform(dim=ndim),
    )
    op = SpectralOperator(scheme=scheme_cls(space=space), space=space)

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(42), 4)
    lam = 1.0 + jax.random.uniform(k1, shape)
    mu = 0.5 + jax.random.uniform(k2, shape)
    ctx = Ctx(lam=lam, mu=mu, op=op)
    eps0 = 0.01 * jnp.eye(ndim)

    @op.auto_vmap(eps=2)
    def psi(eps, lam_f, mu_f):
        tr = linalg.trace(eps)
        return 0.5 * lam_f * tr**2 + mu_f * linalg.contract(
            "...ij,...ji->...", eps, eps
        )

    def total_energy(u: Array, macro_eps: Array, c: Ctx) -> Array:
        eps = c.op.sym_grad(u) + macro_eps
        return c.op.integrate(psi(eps, c.lam, c.mu))

    res_std = jax.jit(jax.grad(total_energy))
    res_chk = chunked_grad(total_energy, op, n_chunks=n_chunks, axis=axis)

    u = jax.random.normal(k3, space.node_shape + (ndim,)) * 0.1
    v = jax.random.normal(k4, space.node_shape + (ndim,)) * 0.1

    np.testing.assert_allclose(
        res_chk(u, eps0, ctx), res_std(u, eps0, ctx), rtol=1e-13, atol=1e-13
    )

    kv_std = jax.jit(lambda w: jax.jvp(lambda x: res_std(x, eps0, ctx), (u,), (w,))[1])(v)
    kv_chk = jax.jit(lambda w: jax.jvp(lambda x: res_chk(x, eps0, ctx), (u,), (w,))[1])(v)
    np.testing.assert_allclose(kv_chk, kv_std, rtol=1e-13, atol=1e-13)


def test_chunked_grad_multifield_pytree():
    shape = (12, 12)
    space = SpectralSpace(
        lengths=(1.0, 1.0), shape=shape, transform=RFFTTransform(dim=2)
    )
    op = SpectralOperator(scheme=QuadFullScheme(space=space), space=space)

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
    ctx = Ctx(lam=jnp.ones(shape), mu=jnp.full(shape, 0.5), op=op)

    def total_energy(fields: tuple[Array, Array], c: Ctx) -> Array:
        u, alpha = fields

        @c.op.auto_vmap(eps=2, grad_a=1, a_q=0)
        def psi(eps, a_q, grad_a, lam_f, mu_f):
            tr = linalg.trace(eps)
            g = (1.0 - a_q) ** 2 + 1e-3
            return g * (
                0.5 * lam_f * tr**2 + mu_f * linalg.contract("...ij,...ji->...", eps, eps)
            ) + 0.5 * linalg.contract("...i,...i->...", grad_a, grad_a)

        return c.op.integrate(
            psi(c.op.sym_grad(u), c.op.eval(alpha), c.op.grad(alpha), c.lam, c.mu)
        )

    fields = (
        jax.random.normal(k1, shape + (2,)) * 0.1,
        jax.random.uniform(k2, shape) * 0.5,
    )
    r_std = jax.jit(jax.grad(total_energy))(fields, ctx)
    r_chk = chunked_grad(total_energy, op, n_chunks=3, axis="x")(fields, ctx)

    np.testing.assert_allclose(r_chk[0], r_std[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(r_chk[1], r_std[1], rtol=1e-13, atol=1e-13)


def test_chunked_grad_validation_errors():
    space = SpectralSpace(
        lengths=(1.0, 1.0), shape=(8, 8), transform=RFFTTransform(dim=2)
    )
    op_fourier = SpectralOperator(scheme=FourierScheme(space=space), space=space)
    op_central = SpectralOperator(scheme=CentralScheme(space=space), space=space)
    op_quad = SpectralOperator(scheme=QuadFullScheme(space=space), space=space)

    dummy = lambda u, c: jnp.sum(u)

    with pytest.raises(ValueError, match="FiniteDifferenceScheme"):
        chunked_grad(dummy, op_fourier, n_chunks=2)

    with pytest.raises(ValueError, match="pad_width"):
        chunked_grad(dummy, op_central, n_chunks=2)

    with pytest.raises(ValueError, match="not divisible"):
        chunked_grad(dummy, op_quad, n_chunks=3)

    with pytest.raises(TypeError, match="string"):
        chunked_grad(dummy, op_quad, n_chunks=2, axis=0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid axis"):
        chunked_grad(dummy, op_quad, n_chunks=2, axis="z")
