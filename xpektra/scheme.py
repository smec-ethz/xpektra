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
from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from jax import Array
from jax.sharding import PartitionSpec as P

from xpektra.linalg import contract
from xpektra.space import SpectralSpace
from xpektra.transform import FFTTransform

__all__ = [
    "BackwardScheme",
    "CentralScheme",
    "ForwardScheme",
    "FourierScheme",
    "Hex1RScheme",
    "HexFullScheme",
    "Quad1RScheme",
    "QuadFullScheme",
    "StaggeredScheme",
    "Tetra2Scheme",
]

iota = 1j  # Imaginary unit

# einsum subscripts for the tensor axes of a field whose gradient is taken.
# Must avoid "q" (quadrature) and "d" (the derivative index).
_TENSOR_SUBSCRIPTS = "ijklmn"


class Scheme(ABC):
    """
    Abstract base class for a complete discretization strategy.

    A Scheme is a self-contained object responsible for generating the
    discrete gradient operator based on a given spectral space, and for
    applying that operator (and its adjoint) to fields in Fourier space.

    Subclasses supply only :meth:`compute_gradient_operator` -- either from
    finite-difference stencils (:class:`FiniteDifferenceScheme`) or from a
    closed-form symbol (:class:`FourierScheme`).  All four ``apply_*``
    operations live here, so every scheme shares one convention:
    ``divergence_operator = -conj(gradient_operator)``, which is what makes
    ``div`` the adjoint of ``sym_grad`` and hence ``D^T C D`` symmetric.

    ``n_quads`` is the number of derivation supports (quadrature points) per
    voxel; multi-support schemes such as :class:`Tetra2Scheme` derive it from
    their stencils.  ``gradient_operator`` is always ``(*spatial, n_quads, dim)``
    -- the quadrature axis is present even when ``n_quads == 1`` -- so centre
    fields have the same shape whichever scheme is in use, and none of the
    operations below needs a branch.
    """

    n_quads: int = 1

    dim: int
    space: SpectralSpace
    gradient_operator: Array
    interpolation_operator: Array

    def __init__(self, space: SpectralSpace, *, allow_even_grid: bool = False):
        """
        Args:
            space: the spectral space.
            allow_even_grid: opt out of the odd-grid requirement that
                reduced-integration schemes impose.  Only for deliberately
                studying the Nyquist null mode -- see
                :meth:`FiniteDifferenceScheme._require_odd_shape`.
        """
        self.space = space
        self.dim = len(space.lengths)
        self.allow_even_grid = allow_even_grid

        # check compatibility of the scheme
        self.is_compatible()

        wavenumbers_mesh = space.get_wavenumber_mesh()
        self.gradient_operator = self.compute_gradient_operator(
            wavenumbers_mesh=wavenumbers_mesh
        )
        self.interpolation_operator = self.compute_interpolation_operator(
            wavenumbers_mesh=wavenumbers_mesh
        )

        self.n_quads = self._n_supports()

        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name, value):
        """Enforce immutability after initialization.

        Attribute assignment is only allowed during ``__init__`` (before
        ``_initialized`` is set).  Any attempt to mutate the instance
        afterwards raises ``AttributeError``, mirroring the guarantees
        previously provided by ``eqx.Module``.
        """
        if hasattr(self, "_initialized"):
            raise AttributeError(f"Cannot modify frozen {type(self).__name__}")
        object.__setattr__(self, name, value)

    def __init_subclass__(cls) -> None:
        """Automatically register all subclasses as PyTrees."""
        jax.tree_util.register_pytree_node_class(cls)

    def tree_flatten(self):
        children = [self.gradient_operator, self.interpolation_operator]
        aux_data = {
            "dim": self.dim,
            "space": self.space,
            "n_quads": self.n_quads,
            "allow_even_grid": self.allow_even_grid,
        }
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = object.__new__(cls)
        object.__setattr__(obj, "gradient_operator", children[0])
        object.__setattr__(obj, "interpolation_operator", children[1])
        object.__setattr__(obj, "dim", aux_data["dim"])
        object.__setattr__(obj, "space", aux_data["space"])
        object.__setattr__(obj, "n_quads", aux_data["n_quads"])
        object.__setattr__(obj, "allow_even_grid", aux_data["allow_even_grid"])
        object.__setattr__(obj, "_initialized", True)
        return obj

    def _n_supports(self) -> int:
        """Number of derivation supports (quadrature points) per voxel."""
        return 1

    def is_compatible(self):
        """
        Checks if the scheme is compatible with the given transform.
        """
        if not isinstance(self.space.transform, FFTTransform):
            raise ValueError(  # noqa: TRY004
                f"{type(self).__name__} is only compatible with FFTTransform."
            )

    @abstractmethod
    def compute_gradient_operator(self, wavenumbers_mesh: list[Array]) -> Array:
        """
        The primary output of any scheme. The gradient operator field has shape ( (N,)*dim, (dim,)*rank).
        """
        raise NotImplementedError

    def compute_interpolation_operator(self, wavenumbers_mesh: list[Array]) -> Array:
        """Symbol that evaluates a node field at the quadrature points.

        Shape ``(*spatial, n_quads)``.  The default is the identity at a single
        point collocated with the nodes, which is exact for
        :class:`FourierScheme`.  Finite-difference schemes build it from their
        value stencils.
        """
        return jnp.ones_like(wavenumbers_mesh[0], dtype=complex)[..., None]

    @property
    def divergence_operator(self):
        """Returns the divergence operator in Fourier space."""
        return -jnp.conj(self.gradient_operator)

    @jax.jit
    def apply_symmetric_gradient(self, u_hat: Array) -> Array:
        """
        Applies the symmetric gradient operator on the fly.
        Computes: eps_hat_qij = 0.5 * (u_hat_i * D_qj + u_hat_j * D_qi)

        Args:
            u_hat: Node field in Fourier space, shape ``(*spatial, dim)``.

        Returns:
            Centre field in Fourier space, shape ``(*spatial, n_quads, dim, dim)``.
        """
        t = jnp.einsum("...qd,...i->...qid", self.gradient_operator, u_hat)
        return 0.5 * (t + jnp.swapaxes(t, -1, -2))

    @jax.jit
    def apply_divergence(self, u_hat: Array) -> Array:
        """
        Applies the quadrature-averaged divergence operator on the fly.
        Computes: div_hat_i = 1/n_q * sum_q -conj(D_qj) * u_hat_qij

        Uses ``divergence_operator``, not ``gradient_operator``: the input lives at
        the voxel centres, so the half-voxel phase is conjugated (Eq. 19₂ of
        Amouzou-adoun et al., 2026).  That is what makes ``div`` the adjoint of
        ``sym_grad``, and hence ``D^T C D`` symmetric.

        For a multi-support scheme ``divergence_operator[..., q, :]`` is the
        *mirror* support's symbol referenced to the nodes, so pairing each
        quadrature point with its own entry here already performs the cross
        derivation of Eq. (38) -- including the centre->node phase that
        contracting against the other support's ``D`` directly would omit.

        Args:
            u_hat: Centre field in Fourier space, shape
                ``(*spatial, n_quads, dim, dim)``.

        Returns:
            Node field in Fourier space, shape ``(*spatial, dim)``.
        """
        if u_hat.ndim < 3 or u_hat.shape[-3] != self.n_quads:
            raise ValueError(
                f"expected {self.n_quads} quadrature points on axis -3, "
                f"got shape {u_hat.shape}"
            )

        return (
            contract("...qd,...qid->...i", self.divergence_operator, u_hat)
            / self.n_quads
        )

    @jax.jit
    def apply_gradient(self, u_hat: Array) -> Array:
        """
        Applies the gradient operator on the fly, for a node field of any rank.
        Computes: grad_hat_q...d = u_hat_... * D_qd

        The derivative index comes **last**: for a vector field
        ``grad_qij = u_i * D_qj = d_j u_i``.  That matches
        :meth:`apply_symmetric_gradient`, which builds the same product before
        symmetrising, and :meth:`apply_divergence`, which contracts the operator
        against axis ``-1`` of its input.  So ``div(grad(u))`` is the vector
        Laplacian, and ``sym_grad(u) == 0.5 * (g + g^T)`` holds exactly.

        This follows the continuum-mechanics ``grad u`` convention, in which
        ``(grad u)_ij = d_j u_i``; a deformation gradient is therefore
        ``I + grad(u)``.

        Args:
            u_hat: Node field in Fourier space, shape ``(*spatial, *tensor)``.
                Rank 0 (scalar) and rank 1 (vector) are the usual cases.

        Returns:
            Centre field in Fourier space, shape
            ``(*spatial, n_quads, *tensor, dim)``.
        """
        rank = u_hat.ndim - self.dim
        if rank < 0:
            raise ValueError(
                f"field has {u_hat.ndim} axes, fewer than the {self.dim} spatial "
                f"dimensions; got shape {u_hat.shape}"
            )
        if rank > len(_TENSOR_SUBSCRIPTS):
            raise ValueError(
                f"gradient of a rank-{rank} field is not supported "
                f"(maximum {len(_TENSOR_SUBSCRIPTS)})"
            )

        # rank 0 -> "...qd,...->...qd";  rank 1 -> "...qd,...i->...qid"
        subs = _TENSOR_SUBSCRIPTS[:rank]
        return jnp.einsum(
            f"...qd,...{subs}->...q{subs}d", self.gradient_operator, u_hat
        )

    @jax.jit
    def apply_interpolation(self, u_hat: Array) -> Array:
        """
        Evaluates a node field at the quadrature points.
        Computes: u_hat_q... = I_q * u_hat_...

        ``I_q`` is the Fourier symbol of the shape-function values ``N_a(x_q)``,
        referenced to the nodes exactly like ``gradient_operator``, so
        ``interpolate`` and ``grad`` land on the same points.  Its adjoint (what
        ``jax.grad`` of an integrated quantity produces) is the row-sum
        lumping ``sum_q N_a(x_q) / n_quads``.

        Args:
            u_hat: Node field in Fourier space, shape ``(*spatial, *tensor)``.

        Returns:
            Centre field in Fourier space, shape ``(*spatial, n_quads, *tensor)``.
        """
        if self.interpolation_operator is None:
            raise NotImplementedError(
                f"{type(self).__name__} has {self.n_quads} derivative supports but "
                "declares no matching `support_value_stencils`."
            )
        rank = u_hat.ndim - self.dim
        if rank < 0:
            raise ValueError(
                f"field has {u_hat.ndim} axes, fewer than the {self.dim} spatial "
                f"dimensions; got shape {u_hat.shape}"
            )
        interp = jnp.expand_dims(
            self.interpolation_operator,
            tuple(range(self.interpolation_operator.ndim, u_hat.ndim + 1)),
        )
        return interp * jnp.expand_dims(u_hat, self.dim)

    @jax.jit
    def apply_laplacian(self, u_hat: Array) -> Array:
        """
        Applies the Laplacian operator on the fly.
        Computes: lap_hat = 1/n_q * sum_q sum_i D_qi * -conj(D_qi) = -1/n_q sum_q ||D_q||^2

        Real and negative semi-definite.  For a multi-support scheme this is the
        cross derivation of Eq. (31): as in :meth:`apply_divergence`, ``_Dd`` is
        the mirror support's symbol referenced to the nodes, so the centre->node
        phase is included.  Contracting the two supports' ``D`` against each other
        directly leaves a residual ``exp(i xi.h)``; pairing each support with
        *itself* without the conjugate is sign-indefinite over roughly half the
        spectrum.

        Node -> node: the quadrature axis is summed away, not grown, so this
        accepts a field of any tensor rank.
        """
        # -1/n_q sum_q ||D_q||^2
        lap_op_hat = (
            contract(
                "...qi,...qi->...", self.gradient_operator, self.divergence_operator
            )
            / self.n_quads
        )
        return (
            jnp.expand_dims(lap_op_hat, tuple(range(lap_op_hat.ndim, u_hat.ndim)))
            * u_hat
        )

    def _check_extended_real_input(self, u: Array) -> None:
        if (
            self.space.non_periodic_axes
            and u.shape[: self.dim] == self.space.node_shape
            and self.space.node_shape != self.space.extended_shape
        ):
            raise ValueError(
                f"{type(self).__name__} requires the extended domain "
                f"{self.space.extended_shape}, got physical nodal shape "
                f"{u.shape[: self.dim]}. Pass V.primal_to_extended(u) instead of "
                "V.primal_to_physical(u)."
            )

    @jax.jit
    def apply_gradient_real(self, u: Array) -> Array:
        """Applies the gradient operator to a real-space node field."""
        self._check_extended_real_input(u)
        u_hat = self.space.transform.forward(u)
        return self.space.transform.inverse(self.apply_gradient(u_hat)).real

    @jax.jit
    def apply_symmetric_gradient_real(self, u: Array) -> Array:
        """Applies the symmetric gradient operator to a real-space node field."""
        self._check_extended_real_input(u)
        u_hat = self.space.transform.forward(u)
        return self.space.transform.inverse(self.apply_symmetric_gradient(u_hat)).real

    @jax.jit
    def apply_divergence_real(self, v: Array) -> Array:
        """Applies the divergence operator to a real-space centre field."""
        v_hat = self.space.transform.forward(v)
        return self.space.transform.inverse(self.apply_divergence(v_hat)).real

    @jax.jit
    def apply_interpolation_real(self, u: Array) -> Array:
        """Evaluates a real-space node field at the quadrature points."""
        self._check_extended_real_input(u)
        u_hat = self.space.transform.forward(u)
        return self.space.transform.inverse(self.apply_interpolation(u_hat)).real

    @jax.jit
    def apply_laplacian_real(self, u: Array) -> Array:
        """Applies the Laplacian operator to a real-space node field."""
        self._check_extended_real_input(u)
        u_hat = self.space.transform.forward(u)
        return self.space.transform.inverse(self.apply_laplacian(u_hat)).real


def _unit_offset(axis: int, dim: int, offset: int) -> tuple[int, ...]:
    """Helper function to create a unit offset tuple for a given axis."""
    return tuple(offset if i == axis else 0 for i in range(dim))


class FiniteDifferenceScheme(Scheme):
    """
    Base class for schemes operating on a uniform Cartesian grid
    where the differentiation is not diagonal in Fourier space.

    Cannot be instantiated directly — use a concrete subclass
    (e.g. CentralScheme, ForwardScheme).
    """

    def _n_supports(self) -> int:
        return len(self.support_stencils)

    def _require_odd_shape(self) -> None:
        """Rejects an even grid, for schemes whose symbol vanishes at Nyquist.

        A reduced-integration stencil carries a factor ``(1 + exp(i xi_j h))/2``
        per direction, which is exactly zero at the Nyquist frequency
        ``xi_j h = pi``.  That frequency exists only when the grid is even, and
        when it does the whole gradient symbol vanishes there -- a *spurious*
        zero-energy mode on top of the physical rigid translation at ``xi = 0``.

        Measured at ``N = 8``: 2 null modes for Quad1R in 2D and **23** for
        Hex1R in 3D, against 1 at ``N = 9``.  The damage is to conditioning as
        much as to the null space: the smallest non-zero symbol drops from
        ``5e-2`` of the maximum to round-off, so a Krylov solve loses the
        spectral gap it depends on.  Switching ``N = 20`` to ``21`` took a
        Galerkin solve from 106 iterations to 15.

        Raised rather than warned because the modes are undetermined: a solver
        leaves them at whatever the initial guess held, so the answer is not
        merely slower to reach but partly arbitrary.

        Pass ``allow_even_grid=True`` to opt out.  That is for deliberately
        studying the null mode -- ``q1_ringing_2d.py`` compares reduced against
        full integration precisely because the reduced symbol is blind to the
        checkerboard mode -- not for making an inconvenient error go away.
        """
        if self.allow_even_grid:
            return
        even = [n for n in self.space.shape if n % 2 == 0]
        if even:
            raise ValueError(
                f"{type(self).__name__} requires an odd grid in every direction, "
                f"got shape {tuple(self.space.shape)}. At an even size the "
                "Nyquist frequency exists and the scheme's symbol vanishes "
                "there, adding spurious zero-energy modes and destroying the "
                "spectral gap. Use an odd number of voxels, or pass "
                "allow_even_grid=True if the null mode is what you are studying."
            )

    @property
    def stencils(self):
        raise NotImplementedError

    @property
    def support_stencils(self):
        return (self.stencils,)

    @property
    def value_stencils(self):
        """Shape-function values ``N_a(x_q)`` as ``(offset, weight)`` pairs.

        The default collocates the quadrature point with the node, the only
        choice available to Forward/Backward/Central, which have no element.
        """
        return [((0,) * self.dim, 1)]

    @property
    def support_value_stencils(self):
        return (self.value_stencils,)

    def build_fourier_operator(self, stencil: list, modules: str = "jax"):
        """
        Factory method to create a finite difference scheme from a given stencil.

        The symbol is returned in exponential form, ``Z(k) = sum_a w_a exp(i k.a h)``.
        That is what the stencil literally says, it needs no symbolic
        simplification to build, and its conjugate -- required for the adjoint
        (divergence) operator -- is a term-by-term sign flip.

        Args:
            stencil: The finite difference stencil, as ``(offset, weight)`` pairs.
            modules: Backend for ``lambdify``.  The default ``"jax"`` keeps the
                returned callable traceable under ``jit``/``grad``; ``"numpy"``
                does not.

        Returns:
            A callable that computes the Fourier representation of the finite difference operator.
        """

        I = sp.I  # Imaginary unit

        # define symbolic wavevectors
        k_syms = sp.symbols(f"K_1:{self.dim + 1}", real=True)
        h_syms = sp.symbols(f"h_1:{self.dim + 1}", real=True)

        Z_symbolic = 0
        for offset, weight in stencil:
            if len(offset) != self.dim:
                raise ValueError(
                    f"Stencil offset {offset} does not match the specified dimension {self.dim}."
                )
            phase = sum(
                sp.Rational(offset[i]) * k_syms[i] * h_syms[i] for i in range(self.dim)
            )
            Z_symbolic += weight * sp.exp(I * phase)

        # Convert symbolic expression to a numerical function
        args = k_syms + h_syms
        Z_func = sp.lambdify(args, Z_symbolic, modules, cse=True)

        return Z_symbolic, Z_func

    def build_support_operator(self, stencils: tuple, wavenumber_mesh: list[Array]):
        spacings = [
            self.space.extended_lengths[i] / self.space.extended_shape[i]
            for i in range(self.dim)
        ]
        Zs = [
            self.build_fourier_operator(stencil=s)[1](*wavenumber_mesh, *spacings)
            for s in stencils
        ]

        return jnp.stack(Zs, axis=-1)

    def compute_gradient_operator(self, wavenumbers_mesh: list[Array]):
        """Builds the full gradient operator field using the scheme's stencils.

        Args:
            wavenumbers_mesh: A list of arrays representing the meshgrid of wavenumbers.

        Returns:
            The gradient operator in Fourier space, shape
            ``(*spatial, n_quads, dim)``.  The quadrature axis sits *after* the
            spatial axes so that ``transform.forward``/``inverse``, which act on
            ``axes=range(dim)``, and the sharded transforms, whose
            ``PartitionSpec`` objects are indexed from the left, both keep working
            unchanged.  It is always present, length 1 for a single-support
            scheme, so that every operation is a single branch-free einsum.
        """
        ops = [
            self.build_support_operator(stencils=s, wavenumber_mesh=wavenumbers_mesh)
            for s in self.support_stencils
        ]
        return jnp.stack(ops, axis=-2)

    def compute_interpolation_operator(self, wavenumbers_mesh: list[Array]) -> Array:
        """Builds the interpolation symbol from ``support_value_stencils``.

        Returns:
            Shape ``(*spatial, n_quads)``, one value stencil per support, or
            ``None`` when a custom multi-support scheme declares no value
            stencils -- ``grad``/``div`` still work, only ``apply_interpolation``
            raises.
        """
        supports = self.support_value_stencils
        if len(supports) != self._n_supports():
            return None
        spacings = [
            self.space.extended_lengths[i] / self.space.extended_shape[i]
            for i in range(self.dim)
        ]
        # A stencil with a single node at offset 0 lambdifies to a constant.
        zero = jnp.zeros_like(wavenumbers_mesh[0], dtype=complex)
        ops = [
            self.build_fourier_operator(stencil=s)[1](*wavenumbers_mesh, *spacings)
            + zero
            for s in supports
        ]
        return jnp.stack(ops, axis=-1)

    def _numeric_stencil(
        self, stencil: list
    ) -> tuple[tuple[tuple[int, ...], float], ...]:
        """Evaluates symbolic stencil weights to floats and merges duplicate offsets."""
        spacings = [
            self.space.extended_lengths[i] / self.space.extended_shape[i]
            for i in range(self.dim)
        ]
        h_syms = sp.symbols(f"h_1:{self.dim + 1}", real=True)
        subs = dict(zip(h_syms, spacings))
        combined: dict[tuple[int, ...], float] = {}
        for offset, weight in stencil:
            if len(offset) != self.dim:
                raise ValueError(
                    f"Stencil offset {offset} does not match the specified dimension {self.dim}."
                )
            w = float(sp.N(sp.sympify(weight).subs(subs)))
            if w != 0.0:
                key = tuple(int(o) for o in offset)
                combined[key] = combined.get(key, 0.0) + w
        return tuple((k, v) for k, v in combined.items() if v != 0.0)

    def _build_conv_kernel(
        self,
        stencils: tuple[list, ...],
        *,
        adjoint: bool = False,
    ) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
        """Builds a dense spatial convolution kernel and periodic wrap padding.

        For forward stencils ``sum_a w_a u(x + a h)``, the kernel has shape
        ``(*k_shape, 1, len(stencils))``.  For adjoint (divergence) stencils
        ``sum_a (-w_a) v(x - a h)``, it has shape ``(*k_shape, len(stencils), 1)``.
        """
        numeric = [self._numeric_stencil(s) for s in stencils]
        all_offsets = [off for st in numeric for off, _ in st]
        if not all_offsets:
            all_offsets = [(0,) * self.dim]

        if adjoint:
            o_min = [min(0, min(-off[d] for off in all_offsets)) for d in range(self.dim)]
            o_max = [max(0, max(-off[d] for off in all_offsets)) for d in range(self.dim)]
        else:
            o_min = [min(0, min(off[d] for off in all_offsets)) for d in range(self.dim)]
            o_max = [max(0, max(off[d] for off in all_offsets)) for d in range(self.dim)]

        k_shape = tuple(o_max[d] - o_min[d] + 1 for d in range(self.dim))
        pad_width = tuple((-o_min[d], o_max[d]) for d in range(self.dim))
        n_stencils = len(numeric)

        if adjoint:
            kernel = np.zeros(k_shape + (n_stencils, 1), dtype=np.float64)
            for c, st in enumerate(numeric):
                for off, w in st:
                    idx = tuple(-off[d] - o_min[d] for d in range(self.dim))
                    kernel[idx + (c, 0)] += -w
        else:
            kernel = np.zeros(k_shape + (1, n_stencils), dtype=np.float64)
            for c, st in enumerate(numeric):
                for off, w in st:
                    idx = tuple(off[d] - o_min[d] for d in range(self.dim))
                    kernel[idx + (0, c)] += w

        return kernel, pad_width

    def _conv_periodic(
        self,
        lhs: Array,
        kernel: np.ndarray,
        pad_width: tuple[tuple[int, int], ...],
    ) -> Array:
        """Applies periodic wrap padding and ``lax.conv_general_dilated``.

        ``lhs`` has shape ``(batch, *spatial, c_in)``.  When any spatial axis is
        sharded under explicit JAX sharding, halo exchange is performed via
        ``shard_map`` + ``lax.ppermute`` so no slicing on sharded axes escapes.
        """
        rhs = jnp.asarray(kernel, dtype=lhs.dtype)
        dnums = jax.lax.ConvDimensionNumbers(
            lhs_spec=(0, self.dim + 1, *range(1, self.dim + 1)),
            rhs_spec=(self.dim + 1, self.dim, *range(self.dim)),
            out_spec=(0, self.dim + 1, *range(1, self.dim + 1)),
        )
        sharding = getattr(jax.typeof(lhs), "sharding", None)
        spec = getattr(sharding, "spec", None)
        mesh = getattr(sharding, "mesh", None)
        if (
            spec is None
            or mesh is None
            or all(spec[1 + d] is None for d in range(self.dim))
        ):
            full_pad = ((0, 0),) + pad_width + ((0, 0),)
            lhs_pad = jnp.pad(lhs, full_pad, mode="wrap")
            return jax.lax.conv_general_dilated(
                lhs_pad,
                rhs,
                window_strides=(1,) * self.dim,
                padding="VALID",
                dimension_numbers=dnums,
            )

        def _local_conv(arr: Array, w: Array) -> Array:
            for d, (pb, pa) in enumerate(pad_width):
                if pb == 0 and pa == 0:
                    continue
                ax = 1 + d
                maxis = spec[ax]
                if maxis is None:
                    pw = [(0, 0)] * arr.ndim
                    pw[ax] = (pb, pa)
                    arr = jnp.pad(arr, pw, mode="wrap")
                else:
                    n_dev = mesh.shape[maxis]
                    parts = []
                    if pb > 0:
                        ls = jax.lax.slice_in_dim(
                            arr, arr.shape[ax] - pb, arr.shape[ax], axis=ax
                        )
                        lh = jax.lax.ppermute(
                            ls, maxis, [(i, (i + 1) % n_dev) for i in range(n_dev)]
                        )
                        parts.append(lh)
                    parts.append(arr)
                    if pa > 0:
                        rs = jax.lax.slice_in_dim(arr, 0, pa, axis=ax)
                        rh = jax.lax.ppermute(
                            rs, maxis, [(i, (i - 1) % n_dev) for i in range(n_dev)]
                        )
                        parts.append(rh)
                    arr = jnp.concatenate(parts, axis=ax)
            return jax.lax.conv_general_dilated(
                arr,
                w,
                window_strides=(1,) * self.dim,
                padding="VALID",
                dimension_numbers=dnums,
            )

        return jax.shard_map(
            _local_conv,
            mesh=mesh,
            in_specs=(spec, P()),
            out_specs=spec,
        )(lhs, rhs)

    def _resolve_real_spatial_shape(
        self,
        spatial_shape: tuple[int, ...],
        pad_width: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        """Resolves output spatial shape and padding for extended or physical nodal inputs.

        On non-periodic spaces, ``{0, 1}`` stencils (``QuadFull``, ``Tetra2``,
        ``Quad1R``, ``Hex1R``, ``Forward``) can run directly on the ``N + 1``
        physical nodal grid (``V.primal_to_physical``) with zero wrap-padding on
        non-periodic axes, producing physical ``space.shape`` cells and avoiding
        the ``2N`` mirrored domain.
        """
        if (
            self.space.non_periodic_axes
            and spatial_shape == self.space.node_shape
            and spatial_shape != self.space.extended_shape
        ):
            eff_pad = list(pad_width)
            for d in self.space.non_periodic_axes:
                if pad_width[d] != (0, 1):
                    raise ValueError(
                        f"{type(self).__name__} has stencil pad_width={pad_width[d]} "
                        f"on non-periodic axis {d} (only (0, 1) stencils support "
                        "physical N+1 nodal input). Pass V.primal_to_extended(u) "
                        "instead of V.primal_to_physical(u)."
                    )
                eff_pad[d] = (0, 0)
            return self.space.shape, tuple(eff_pad)
        return spatial_shape, pad_width

    @jax.jit
    def apply_gradient_real(self, u: Array) -> Array:
        rank = u.ndim - self.dim
        if rank < 0:
            raise ValueError(
                f"field has {u.ndim} axes, fewer than the {self.dim} spatial "
                f"dimensions; got shape {u.shape}"
            )
        if rank > len(_TENSOR_SUBSCRIPTS):
            raise ValueError(
                f"gradient of a rank-{rank} field is not supported "
                f"(maximum {len(_TENSOR_SUBSCRIPTS)})"
            )
        spatial_shape = u.shape[: self.dim]
        tensor_shape = u.shape[self.dim :]
        flat_stencils = tuple(
            st for support in self.support_stencils for st in support
        )
        kernel, pad_width = self._build_conv_kernel(flat_stencils, adjoint=False)
        out_spatial, eff_pad = self._resolve_real_spatial_shape(
            spatial_shape, pad_width
        )
        if rank == 0:
            lhs = u[None, ..., None]
            out = self._conv_periodic(lhs, kernel, eff_pad)[0]
            return out.reshape(out_spatial + (self.n_quads, self.dim))

        c_total = math.prod(tensor_shape)
        u_flat = u.reshape(spatial_shape + (c_total,))
        lhs = jnp.moveaxis(u_flat, -1, 0)[..., None]
        out = self._conv_periodic(lhs, kernel, eff_pad)
        # out: (c_total, *out_spatial, n_quads * dim) -> (*out_spatial, n_quads, *tensor, dim)
        out = jnp.moveaxis(out, 0, -1).reshape(
            out_spatial + (self.n_quads, self.dim) + tensor_shape
        )
        return jnp.moveaxis(out, self.dim + 1, -1)

    @jax.jit
    def apply_symmetric_gradient_real(self, u: Array) -> Array:
        g = self.apply_gradient_real(u)
        return 0.5 * (g + jnp.swapaxes(g, -1, -2))

    @jax.jit
    def apply_divergence_real(self, v: Array) -> Array:
        if v.ndim < 3 or v.shape[-3] != self.n_quads:
            raise ValueError(
                f"expected {self.n_quads} quadrature points on axis -3, "
                f"got shape {v.shape}"
            )
        spatial_shape = v.shape[: self.dim]
        flat_stencils = tuple(
            st for support in self.support_stencils for st in support
        )
        kernel, pad_width = self._build_conv_kernel(flat_stencils, adjoint=True)
        # v: (*spatial, n_quads, dim_i, dim_d) -> (dim_i, *spatial, n_quads * dim_d)
        lhs = jnp.moveaxis(v, -2, 0).reshape(
            (v.shape[-2],) + spatial_shape + (self.n_quads * self.dim,)
        )
        out = self._conv_periodic(lhs, kernel, pad_width)[..., 0]
        return jnp.moveaxis(out, 0, -1) / self.n_quads

    @jax.jit
    def apply_interpolation_real(self, u: Array) -> Array:
        supports = self.support_value_stencils
        if len(supports) != self._n_supports():
            raise NotImplementedError(
                f"{type(self).__name__} has {self.n_quads} derivative supports but "
                "declares no matching `support_value_stencils`."
            )
        rank = u.ndim - self.dim
        if rank < 0:
            raise ValueError(
                f"field has {u.ndim} axes, fewer than the {self.dim} spatial "
                f"dimensions; got shape {u.shape}"
            )
        spatial_shape = u.shape[: self.dim]
        tensor_shape = u.shape[self.dim :]
        kernel, pad_width = self._build_conv_kernel(tuple(supports), adjoint=False)
        out_spatial, eff_pad = self._resolve_real_spatial_shape(
            spatial_shape, pad_width
        )
        if rank == 0:
            lhs = u[None, ..., None]
            return self._conv_periodic(lhs, kernel, eff_pad)[0]

        c_total = math.prod(tensor_shape)
        u_flat = u.reshape(spatial_shape + (c_total,))
        lhs = jnp.moveaxis(u_flat, -1, 0)[..., None]
        out = self._conv_periodic(lhs, kernel, eff_pad)
        return jnp.moveaxis(out, 0, -1).reshape(
            out_spatial + (self.n_quads,) + tensor_shape
        )

    @jax.jit
    def apply_laplacian_real(self, u: Array) -> Array:
        spatial_shape = u.shape[: self.dim]
        tensor_shape = u.shape[self.dim :]
        flat_stencils = tuple(
            st for support in self.support_stencils for st in support
        )
        k_grad, pad_grad = self._build_conv_kernel(flat_stencils, adjoint=False)
        k_div, pad_div = self._build_conv_kernel(flat_stencils, adjoint=True)
        if u.ndim == self.dim:
            lhs = u[None, ..., None]
            g = self._conv_periodic(lhs, k_grad, pad_grad)
            return self._conv_periodic(g, k_div, pad_div)[0, ..., 0] / self.n_quads

        c_total = math.prod(tensor_shape)
        u_flat = u.reshape(spatial_shape + (c_total,))
        lhs = jnp.moveaxis(u_flat, -1, 0)[..., None]
        g = self._conv_periodic(lhs, k_grad, pad_grad)
        out = self._conv_periodic(g, k_div, pad_div)[..., 0]
        return jnp.moveaxis(out, 0, -1).reshape(u.shape) / self.n_quads


class ForwardScheme(FiniteDifferenceScheme):
    """Represents a forward difference scheme in Fourier space."""

    @property
    def stencils(self):
        h_syms = sp.symbols(f"h_1:{self.dim + 1}", real=True)
        stencils = []
        for i in range(self.dim):
            stencil = [
                (_unit_offset(i, self.dim, 1), 1 / h_syms[i]),
                ((0,) * self.dim, -1 / h_syms[i]),
            ]
            stencils.append(stencil)
        return stencils


class BackwardScheme(FiniteDifferenceScheme):
    """Represents a backward difference scheme in Fourier space."""

    @property
    def stencils(self):
        h_syms = sp.symbols(f"h_1:{self.dim + 1}", real=True)
        stencils = []
        for i in range(self.dim):
            stencil = [
                ((0,) * self.dim, 1 / h_syms[i]),
                (_unit_offset(i, self.dim, -1), -1 / h_syms[i]),
            ]
            stencils.append(stencil)
        return stencils


class CentralScheme(FiniteDifferenceScheme):
    """Represents a central difference scheme in Fourier space."""

    @property
    def stencils(self):
        h_syms = sp.symbols(f"h_1:{self.dim + 1}", real=True)
        stencils = []
        for i in range(self.dim):
            stencil = [
                (_unit_offset(i, self.dim, -1), -1 / (2 * h_syms[i])),
                (_unit_offset(i, self.dim, 1), 1 / (2 * h_syms[i])),
            ]
            stencils.append(stencil)
        return stencils


class Quad1RScheme(FiniteDifferenceScheme):
    """Represents a 1st-order quadrature scheme in Fourier space using Willot's method.

    This scheme is a reduced-integration stencil that requires an odd number of grid points
    in each direction to avoid Nyquist degeneracy. It is compatible only with 2D space.
    The solution is evaluated at the corners of each voxel, and the gradients of the solution
    at the voxel center (1 gauss point) using a bilinear interpolation of the values at the corners.
    """

    def is_compatible(self):
        if self.dim != 2:
            raise ValueError("Quad1R scheme is only compatible with 2D space.")

        super().is_compatible()
        self._require_odd_shape()

    @property
    def value_stencils(self):
        return _corner_average(2)

    @property
    def stencils(self):
        h1, h2 = sp.symbols("h_1 h_2", real=True)

        dx_stencil = [
            ((1, 1), 1 / (2 * h1)),
            ((0, 1), -1 / (2 * h1)),
            ((1, 0), 1 / (2 * h1)),
            ((0, 0), -1 / (2 * h1)),
        ]

        dy_stencil = [
            ((1, 1), 1 / (2 * h2)),
            ((1, 0), -1 / (2 * h2)),
            ((0, 1), 1 / (2 * h2)),
            ((0, 0), -1 / (2 * h2)),
        ]

        stencils = [dx_stencil, dy_stencil]
        return stencils


def _corner_average(dim: int) -> list:
    """Value stencil at the voxel centre: equal weight on all ``2**dim`` corners."""
    return [
        (offset, sp.Rational(1, 2**dim))
        for offset in itertools.product((0, 1), repeat=dim)
    ]


def quad_values(z1, z2) -> list:
    """Bilinear Q1 shape-function values at natural coordinate `(z1, z2)`."""
    corners = ((-1, -1), (1, -1), (-1, 1), (1, 1))
    return [
        (((s1 + 1) // 2, (s2 + 1) // 2), (1 + s1 * z1) * (1 + s2 * z2) / 4)
        for s1, s2 in corners
    ]


def quad_stencils(z1, z2) -> list[list]:
    """Bilinear Q1 derivative stencils at natural coordinate `(z1, z2)`."""
    h1, h2 = sp.symbols("h_1 h_2", real=True)
    corners = ((-1, -1), (1, -1), (-1, 1), (1, 1))

    dx_stencil = [
        (((s1 + 1) // 2, (s2 + 1) // 2), s1 * (1 + s2 * z2) / (2 * h1))
        for s1, s2 in corners
    ]
    dy_stencil = [
        (((s1 + 1) // 2, (s2 + 1) // 2), s2 * (1 + s1 * z1) / (2 * h2))
        for s1, s2 in corners
    ]
    return [dx_stencil, dy_stencil]


class QuadFullScheme(FiniteDifferenceScheme):
    """Bilinear Q1 with full 2x2 Gauss integration, `n_quads = 4`.

    This scheme has no Nyquist degeneracy at even frequencies, therefore, it
    works for both odd and even grid points. Unlike `Quad1RScheme`, which requires
    odd grid points.

    The solution is evaluated at the corners of each voxel, and the gradients of the solution
    at the voxel centers (4 gauss points) using a bilinear interpolation of the values at the corners.

    """

    def is_compatible(self):
        if self.dim != 2:
            raise ValueError("QuadFull scheme is only compatible with 2D space.")
        super().is_compatible()

    @property
    def support_stencils(self):
        g = 1 / sp.sqrt(3)
        return tuple(
            quad_stencils(z1, z2) for z1, z2 in itertools.product((-g, g), (-g, g))
        )

    @property
    def support_value_stencils(self):
        g = 1 / sp.sqrt(3)
        return tuple(
            quad_values(z1, z2) for z1, z2 in itertools.product((-g, g), (-g, g))
        )


class Hex1RScheme(FiniteDifferenceScheme):
    """Represents a 1st-order hexagonal scheme in Fourier space using Willot's method."""

    def is_compatible(self):
        if self.dim != 3:
            raise ValueError("Hex1R scheme is only compatible with 3D space.")

        super().is_compatible()
        self._require_odd_shape()

    @property
    def value_stencils(self):
        return _corner_average(3)

    @property
    def stencils(self):
        h1, h2, h3 = sp.symbols("h_1 h_2 h_3", real=True)
        dx_stencil = [
            ((1, 0, 0), 1 / (4 * h1)),
            ((0, 0, 0), -1 / (4 * h1)),
            ((1, 1, 0), 1 / (4 * h1)),
            ((0, 1, 0), -1 / (4 * h1)),
            ((1, 0, 1), 1 / (4 * h1)),
            ((0, 0, 1), -1 / (4 * h1)),
            ((1, 1, 1), 1 / (4 * h1)),
            ((0, 1, 1), -1 / (4 * h1)),
        ]

        dy_stencil = [
            ((0, 1, 0), 1 / (4 * h2)),
            ((0, 0, 0), -1 / (4 * h2)),
            ((1, 1, 0), 1 / (4 * h2)),
            ((1, 0, 0), -1 / (4 * h2)),
            ((0, 1, 1), 1 / (4 * h2)),
            ((0, 0, 1), -1 / (4 * h2)),
            ((1, 1, 1), 1 / (4 * h2)),
            ((1, 0, 1), -1 / (4 * h2)),
        ]

        dz_stencil = [
            ((0, 0, 1), 1 / (4 * h3)),
            ((0, 0, 0), -1 / (4 * h3)),
            ((1, 0, 1), 1 / (4 * h3)),
            ((1, 0, 0), -1 / (4 * h3)),
            ((0, 1, 1), 1 / (4 * h3)),
            ((0, 1, 0), -1 / (4 * h3)),
            ((1, 1, 1), 1 / (4 * h3)),
            ((1, 1, 0), -1 / (4 * h3)),
        ]

        return [dx_stencil, dy_stencil, dz_stencil]


def hex_values(z1, z2, z3) -> list[tuple[tuple[int, int, int], sp.Expr]]:
    """Trilinear Q1 interpolation stencils at natural coordinate ``(z1, z2, z3)``."""
    return [
        (
            (c1, c2, c3),
            (1 + (2 * c1 - 1) * z1)
            * (1 + (2 * c2 - 1) * z2)
            * (1 + (2 * c3 - 1) * z3)
            / 8,
        )
        for c1, c2, c3 in itertools.product((0, 1), repeat=3)
    ]


def hex_stencils(z1, z2, z3) -> list[list]:
    """Trilinear Q1 derivative stencils at natural coordinate ``(z1, z2, z3)``."""
    h1, h2, h3 = sp.symbols("h_1 h_2 h_3", real=True)
    dx_stencil, dy_stencil, dz_stencil = [], [], []
    for c1, c2, c3 in itertools.product((0, 1), repeat=3):
        s1, s2, s3 = 2 * c1 - 1, 2 * c2 - 1, 2 * c3 - 1
        dx_stencil.append(((c1, c2, c3), s1 * (1 + s2 * z2) * (1 + s3 * z3) / (4 * h1)))
        dy_stencil.append(((c1, c2, c3), (1 + s1 * z1) * s2 * (1 + s3 * z3) / (4 * h2)))
        dz_stencil.append(((c1, c2, c3), (1 + s1 * z1) * (1 + s2 * z2) * s3 / (4 * h3)))
    return [dx_stencil, dy_stencil, dz_stencil]


class HexFullScheme(FiniteDifferenceScheme):
    """Trilinear Q1 with full 2x2x2 Gauss integration, ``n_quads = 8``.

    Has no Nyquist or sublattice checkerboard degeneracy on either odd or even grids.
    """

    def is_compatible(self):
        if self.dim != 3:
            raise ValueError("HexFull scheme is only compatible with 3D space.")
        super().is_compatible()

    @property
    def support_stencils(self):
        g = 1 / sp.sqrt(3)
        return tuple(
            hex_stencils(z1, z2, z3)
            for z1, z2, z3 in itertools.product((-g, g), repeat=3)
        )

    @property
    def support_value_stencils(self):
        g = 1 / sp.sqrt(3)
        return tuple(
            hex_values(z1, z2, z3)
            for z1, z2, z3 in itertools.product((-g, g), repeat=3)
        )


def tetra_t1_stencils() -> list[list]:
    """Derivative stencils on tetrahedron T1 (Eqs. 20-22, Amouzou-adoun et al., 2026).

    T1 spans the four *even-parity* vertices of the voxel:
    ``(0,0,0), (1,1,0), (0,1,1), (1,0,1)``.
    """
    h1, h2, h3 = sp.symbols("h_1 h_2 h_3", real=True)
    dx_stencil = [
        ((1, 1, 0), 1 / (2 * h1)),
        ((0, 1, 1), -1 / (2 * h1)),
        ((1, 0, 1), 1 / (2 * h1)),
        ((0, 0, 0), -1 / (2 * h1)),
    ]
    dy_stencil = [
        ((1, 1, 0), 1 / (2 * h2)),
        ((0, 0, 0), -1 / (2 * h2)),
        ((0, 1, 1), 1 / (2 * h2)),
        ((1, 0, 1), -1 / (2 * h2)),
    ]
    dz_stencil = [
        ((0, 1, 1), 1 / (2 * h3)),
        ((0, 0, 0), -1 / (2 * h3)),
        ((1, 0, 1), 1 / (2 * h3)),
        ((1, 1, 0), -1 / (2 * h3)),
    ]
    return [dx_stencil, dy_stencil, dz_stencil]


def tetra_t2_stencils() -> list[list]:
    """Derivative stencils on tetrahedron T2 (Eqs. 20-22, Amouzou-adoun et al., 2026).

    T2 spans the four *odd-parity* vertices of the voxel:
    ``(1,0,0), (0,1,0), (0,0,1), (1,1,1)``.  It is the mirror of T1 through the
    voxel faces, which is why its Fourier symbol is ``-conj(Z_T1)`` when both are
    referenced to the voxel centre (Eq. 29).
    """
    h1, h2, h3 = sp.symbols("h_1 h_2 h_3", real=True)
    dx_stencil = [
        ((1, 0, 0), 1 / (2 * h1)),
        ((0, 0, 1), -1 / (2 * h1)),
        ((1, 1, 1), 1 / (2 * h1)),
        ((0, 1, 0), -1 / (2 * h1)),
    ]
    dy_stencil = [
        ((0, 1, 0), 1 / (2 * h2)),
        ((1, 0, 0), -1 / (2 * h2)),
        ((1, 1, 1), 1 / (2 * h2)),
        ((0, 0, 1), -1 / (2 * h2)),
    ]
    dz_stencil = [
        ((0, 0, 1), 1 / (2 * h3)),
        ((0, 1, 0), -1 / (2 * h3)),
        ((1, 1, 1), 1 / (2 * h3)),
        ((1, 0, 0), -1 / (2 * h3)),
    ]
    return [dx_stencil, dy_stencil, dz_stencil]


class Tetra2Scheme(FiniteDifferenceScheme):
    """Double-tetrahedron scheme (TETRA2), Finel (2025); Amouzou-adoun et al. (2026).

    This is a 3D scheme with two tetrahedra per voxel, each carrying its own derivative
    support.  The solution is evaluated at the corners of each voxel, and the gradients of the solution
    at the voxel centers (2 gauss points) in two different tetrahedra using a linear interpolation
    of the values at the corners.

    Two derivation supports per voxel, so ``gradient_operator`` has shape
    ``(*spatial, 2, 3)`` and strain/stress fields carry two values per voxel
    (``n_quads = 2``; §2.7.1).  The displacement stays single-valued.

    Shapes are therefore *not* symmetric between gradient and divergence:
    ``apply_gradient``/``apply_symmetric_gradient`` map node -> 2x centre, while
    ``apply_divergence`` maps 2x centre -> node.  ``apply_laplacian`` is node ->
    node and does not grow the axis, because the two supports combine there.

    All four operations are inherited unchanged from :class:`Scheme`: the
    quadrature averaging of Eqs. (31) and (38) is already implied by
    ``divergence_operator = -conj(gradient_operator)`` holding *per support*, so
    this class only has to declare its stencils.
    """

    def is_compatible(self):
        if self.dim != 3:
            raise ValueError("Tetra2 scheme is only compatible with 3D space.")

        super().is_compatible()

    @property
    def support_stencils(self):
        return (tetra_t1_stencils(), tetra_t2_stencils())

    @property
    def support_value_stencils(self):
        # centroid of each tetrahedron: 1/4 on its four vertices
        t1 = ((0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1))
        t2 = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1))
        return tuple([(v, sp.Rational(1, 4)) for v in t] for t in (t1, t2))


class FourierScheme(Scheme):
    """Exact spectral derivative, ``D_i = i xi_i``.

    The only scheme whose symbol is not a finite stencil, so it builds
    ``gradient_operator`` directly rather than through
    :class:`FiniteDifferenceScheme`.  It is also the one case where the
    adjoint convention costs nothing: ``-conj(i xi) = i xi``, so the shared
    ``divergence_operator`` reduces to the gradient symbol itself and the
    inherited ``apply_*`` reproduce the classical spectral operators exactly.
    """

    def compute_gradient_operator(self, wavenumbers_mesh: list[Array]) -> Array:
        """Builds the spectral gradient operator, shape ``(*spatial, 1, dim)``.

        The length-1 quadrature axis is inserted for the same reason as in
        :meth:`FiniteDifferenceScheme.compute_gradient_operator`: it keeps the
        inherited ``apply_*`` branch-free.
        """
        Ds = jnp.stack([iota * xi for xi in wavenumbers_mesh], axis=-1)
        return Ds[..., None, :]

    @jax.jit
    def apply_interpolation_real(self, u: Array) -> Array:
        """Collocated identity: inserts the length-1 quadrature axis without FFTs."""
        if u.ndim < self.dim:
            raise ValueError(
                f"field has {u.ndim} axes, fewer than the {self.dim} spatial "
                f"dimensions; got shape {u.shape}"
            )
        return jnp.expand_dims(u, self.dim)


class StaggeredScheme(Scheme):
    """MAC / Virieux / Schneider-Ospald-Kabel staggered face-centered scheme (2D & 3D).

    Vector fields live on cell faces (component ``i`` on ``i``-faces).
    - ``grad(u)`` / ``sym_grad(u)``: diagonal entries ``(i == j)`` use a forward
      difference (face -> cell center); off-diagonal entries ``(i != j)`` use a
      backward difference (face -> 2D corner / 3D ``(i, j)``-edge).
    - ``div(v)``: for a rank-1 face vector, returns exact face-to-cell divergence
      ``(*spatial, 1)``; for a rank-2 staggered tensor ``(*spatial, 1, dim, dim)``,
      returns the exact discrete adjoint of ``grad`` on faces ``(*spatial, dim)``.
    - ``eval(u)``: component-wise linear midpoint interpolation (face -> cell center).
    - ``edge_average(field, harmonic=False)``: averages a cell-centered material field
      onto cell centers (diagonal) and 2D corners / 3D edges (off-diagonal), shape
      ``(*spatial, dim, dim)``.
    """

    def is_compatible(self):
        if self.space.non_periodic_axes:
            raise NotImplementedError(
                "StaggeredScheme currently supports periodic domains only."
            )
        super().is_compatible()

    def _spacings(self) -> tuple[float, ...]:
        return tuple(
            L / n for L, n in zip(self.space.lengths, self.space.shape, strict=True)
        )

    def compute_gradient_operator(self, wavenumbers_mesh: list[Array]) -> Array:
        """Forward-difference symbol D^+_j = (exp(i xi_j h_j) - 1) / h_j, shape (*spatial, 1, dim)."""
        hs = self._spacings()
        Ds = jnp.stack(
            [
                (jnp.exp(iota * xi * h) - 1.0) / h
                for xi, h in zip(wavenumbers_mesh, hs, strict=True)
            ],
            axis=-1,
        )
        return Ds[..., None, :]

    def compute_interpolation_operator(self, wavenumbers_mesh: list[Array]) -> Array:
        """Component-wise midpoint face-to-cell symbol I_j = 0.5 * (1 + exp(i xi_j h_j)), shape (*spatial, 1, dim)."""
        hs = self._spacings()
        Is = jnp.stack(
            [
                0.5 * (1.0 + jnp.exp(iota * xi * h))
                for xi, h in zip(wavenumbers_mesh, hs, strict=True)
            ],
            axis=-1,
        )
        return Is[..., None, :]

    def _stencil_1d(
        self, arr: Array, axis: int, weights: tuple[float, float], forward: bool
    ) -> Array:
        """Applies a 2-tap 1D stencil along ``axis`` via periodic conv (sharding-safe)."""
        k_shape = tuple(2 if d == axis else 1 for d in range(self.dim))
        kernel = np.zeros(k_shape + (1, 1), dtype=np.float64)
        idx0 = (0,) * self.dim + (0, 0)
        idx1 = tuple(1 if d == axis else 0 for d in range(self.dim)) + (0, 0)
        kernel[idx0] = weights[0]
        kernel[idx1] = weights[1]
        pad_width = tuple(
            ((0, 1) if forward else (1, 0)) if d == axis else (0, 0)
            for d in range(self.dim)
        )
        out = FiniteDifferenceScheme._conv_periodic(
            self, arr[None, ..., None], kernel, pad_width
        )
        return out[0, ..., 0]

    def _diff_1d(self, arr: Array, axis: int, forward: bool) -> Array:
        h = self._spacings()[axis]
        return self._stencil_1d(arr, axis, (-1.0 / h, 1.0 / h), forward=forward)

    def _avg_1d(self, arr: Array, axis: int, forward: bool) -> Array:
        return self._stencil_1d(arr, axis, (0.5, 0.5), forward=forward)

    @jax.jit
    def apply_gradient(self, u_hat: Array) -> Array:
        """Fourier-space staggered gradient of a face vector ``(*spatial, dim)`` -> ``(*spatial, 1, dim, dim)``."""
        if u_hat.ndim != self.dim + 1 or u_hat.shape[-1] != self.dim:
            raise ValueError(
                f"StaggeredScheme.grad expects a face vector of shape (*spatial, {self.dim}), "
                f"got {u_hat.shape}."
            )
        d_fwd = self.gradient_operator
        d_bwd = -jnp.conj(d_fwd)
        rows = []
        for i in range(self.dim):
            ui = u_hat[..., i][..., None]
            cols = [
                ui * (d_fwd[..., j] if i == j else d_bwd[..., j])
                for j in range(self.dim)
            ]
            rows.append(jnp.stack(cols, axis=-1))
        return jnp.stack(rows, axis=-2)

    @jax.jit
    def apply_symmetric_gradient(self, u_hat: Array) -> Array:
        g = self.apply_gradient(u_hat)
        return 0.5 * (g + jnp.swapaxes(g, -1, -2))

    @jax.jit
    def apply_divergence(self, v_hat: Array) -> Array:
        """Fourier-space staggered divergence (rank-1 face -> cell, or rank-2 tensor -> face)."""
        d_fwd = self.gradient_operator
        d_bwd = -jnp.conj(d_fwd)
        if v_hat.ndim == self.dim + 1 and v_hat.shape[-1] == self.dim:
            return jnp.sum(d_fwd[..., 0, :] * v_hat, axis=-1, keepdims=True)
        if (
            v_hat.ndim == self.dim + 3
            and v_hat.shape[-3] == 1
            and v_hat.shape[-2:] == (self.dim, self.dim)
        ):
            comps = []
            for i in range(self.dim):
                acc = d_bwd[..., 0, i] * v_hat[..., 0, i, i]
                for j in range(self.dim):
                    if j != i:
                        acc = acc + d_fwd[..., 0, j] * v_hat[..., 0, i, j]
                comps.append(acc)
            return jnp.stack(comps, axis=-1)
        raise ValueError(
            f"StaggeredScheme.div expects a face vector (*spatial, {self.dim}) or "
            f"staggered tensor (*spatial, 1, {self.dim}, {self.dim}), got {v_hat.shape}."
        )

    @jax.jit
    def apply_interpolation(self, u_hat: Array) -> Array:
        """Fourier-space midpoint face-to-cell interpolation ``(*spatial, dim)`` -> ``(*spatial, 1, dim)``."""
        if u_hat.ndim != self.dim + 1 or u_hat.shape[-1] != self.dim:
            raise ValueError(
                f"StaggeredScheme.eval expects a face vector of shape (*spatial, {self.dim}), "
                f"got {u_hat.shape}."
            )
        return self.interpolation_operator * u_hat[..., None, :]

    @jax.jit
    def apply_laplacian(self, u_hat: Array) -> Array:
        return self.apply_divergence(self.apply_gradient(u_hat))

    @jax.jit
    def apply_gradient_real(self, u: Array) -> Array:
        """Real-space O(N) staggered gradient of a face vector ``(*spatial, dim)`` -> ``(*spatial, 1, dim, dim)``."""
        if u.ndim != self.dim + 1 or u.shape[-1] != self.dim:
            raise ValueError(
                f"StaggeredScheme.grad expects a face vector of shape (*spatial, {self.dim}), "
                f"got {u.shape}."
            )
        rows = []
        for i in range(self.dim):
            ui = u[..., i]
            cols = [
                self._diff_1d(ui, axis=j, forward=(i == j)) for j in range(self.dim)
            ]
            rows.append(jnp.stack(cols, axis=-1))
        return jnp.stack(rows, axis=-2)[..., None, :, :]

    @jax.jit
    def apply_symmetric_gradient_real(self, u: Array) -> Array:
        g = self.apply_gradient_real(u)
        return 0.5 * (g + jnp.swapaxes(g, -1, -2))

    @jax.jit
    def apply_divergence_real(self, v: Array) -> Array:
        """Real-space O(N) staggered divergence (rank-1 face -> cell, or rank-2 tensor -> face)."""
        if v.ndim == self.dim + 1 and v.shape[-1] == self.dim:
            acc = self._diff_1d(v[..., 0], axis=0, forward=True)
            for i in range(1, self.dim):
                acc = acc + self._diff_1d(v[..., i], axis=i, forward=True)
            return acc[..., None]
        if (
            v.ndim == self.dim + 3
            and v.shape[-3] == 1
            and v.shape[-2:] == (self.dim, self.dim)
        ):
            comps = []
            for i in range(self.dim):
                acc = self._diff_1d(v[..., 0, i, i], axis=i, forward=False)
                for j in range(self.dim):
                    if j != i:
                        acc = acc + self._diff_1d(
                            v[..., 0, i, j], axis=j, forward=True
                        )
                comps.append(acc)
            return jnp.stack(comps, axis=-1)
        raise ValueError(
            f"StaggeredScheme.div expects a face vector (*spatial, {self.dim}) or "
            f"staggered tensor (*spatial, 1, {self.dim}, {self.dim}), got {v.shape}."
        )

    @jax.jit
    def apply_interpolation_real(self, u: Array) -> Array:
        """Real-space O(N) midpoint face-to-cell interpolation ``(*spatial, dim)`` -> ``(*spatial, 1, dim)``."""
        if u.ndim != self.dim + 1 or u.shape[-1] != self.dim:
            raise ValueError(
                f"StaggeredScheme.eval expects a face vector of shape (*spatial, {self.dim}), "
                f"got {u.shape}."
            )
        comps = [self._avg_1d(u[..., i], axis=i, forward=True) for i in range(self.dim)]
        return jnp.stack(comps, axis=-1)[..., None, :]

    @jax.jit
    def apply_laplacian_real(self, u: Array) -> Array:
        return self.apply_divergence_real(self.apply_gradient_real(u))

    def edge_average(self, field: Array, *, harmonic: bool = False) -> Array:
        """Averages a cell-centered scalar field onto staggered tensor locations ``(*spatial, dim, dim)``.

        Diagonal entries ``[..., i, i]`` keep the cell-centered value ``field``;
        off-diagonal entries ``[..., i, j]`` (``i != j``) contain the 4-cell average
        at the 2D corner / 3D ``(i, j)``-edge.  When ``harmonic=True``, returns the
        harmonic (Reuss) average ``1 / avg(1 / field)`` on off-diagonal entries.
        """
        if field.ndim != self.dim:
            raise ValueError(
                f"edge_average expects a cell-centered scalar of shape {self.space.shape}, "
                f"got {field.shape}."
            )
        src = 1.0 / field if harmonic else field
        edge_vals: dict[tuple[int, int], Array] = {}
        for i in range(self.dim):
            for j in range(i + 1, self.dim):
                avg = self._avg_1d(
                    self._avg_1d(src, axis=i, forward=False), axis=j, forward=False
                )
                edge_vals[(i, j)] = 1.0 / avg if harmonic else avg

        rows = []
        for i in range(self.dim):
            cols = [
                field if i == j else edge_vals[(min(i, j), max(i, j))]
                for j in range(self.dim)
            ]
            rows.append(jnp.stack(cols, axis=-1))
        return jnp.stack(rows, axis=-2)
