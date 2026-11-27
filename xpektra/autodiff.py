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
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from xpektra.scheme import FiniteDifferenceScheme
from xpektra.space import _AXIS_NAMES, SpectralSpace
from xpektra.spectral_operator import SpectralOperator
from xpektra.transform import RFFTTransform

__all__ = ["chunked_grad"]


def _resolve_axis(axis: Literal["x", "y", "z"], dim: int) -> int:
    if not isinstance(axis, str):
        raise TypeError(
            f"axis must be a string ('x', 'y', 'z'), got {type(axis).__name__}."
        )
    ax_l = axis.strip().lower()
    if ax_l not in _AXIS_NAMES[:dim]:
        raise ValueError(
            f"Invalid axis {axis!r} for {dim}D space; expected one of {_AXIS_NAMES[:dim]}."
        )
    return _AXIS_NAMES.index(ax_l)


def _pad_chunk_axis(arr: Array, ax_idx: int, is_non_periodic: bool) -> Array:
    if is_non_periodic:
        return arr
    first = jax.lax.slice_in_dim(arr, 0, 1, axis=ax_idx)
    return jnp.concatenate([arr, first], axis=ax_idx)


def _merge_chunk_gradients(
    g_int: Array,
    g_halo: Array,
    ax_idx: int,
    n_cells: int,
    target_shape: tuple[int, ...],
    is_non_periodic: bool,
) -> Array:
    if is_non_periodic:
        idx_next = (slice(1, None),) + (slice(None),) * ax_idx + (0,)
        g_int = g_int.at[idx_next].add(g_halo[:-1])
        body_shape = (
            target_shape[:ax_idx] + (n_cells,) + target_shape[ax_idx + 1 :]
        )
        g_body = jnp.moveaxis(g_int, 0, ax_idx).reshape(body_shape)
        g_end = jnp.expand_dims(g_halo[-1], axis=ax_idx)
        return jnp.concatenate([g_body, g_end], axis=ax_idx)

    idx_zero = (slice(None),) * (ax_idx + 1) + (0,)
    g_int = g_int.at[idx_zero].add(jnp.roll(g_halo, 1, axis=0))
    return jnp.moveaxis(g_int, 0, ax_idx).reshape(target_shape)


def chunked_grad(
    energy_fn: Callable,
    op: SpectralOperator,
    *,
    n_chunks: int = 8,
    axis: Literal["x", "y", "z"] = "x",
    argnums: int = 0,
) -> Callable:
    """Build a low-VRAM chunked ``jax.grad(energy_fn)`` using ``jax.lax.scan``.

    Splits the spatial domain into ``n_chunks`` chunks along ``axis`` with a
    1-voxel halo, differentiates ``energy_fn`` on each chunk inside
    ``jax.lax.scan`` (freeing each chunk's strain/stress immediately with zero
    recomputation), and merges the 1-slice halo gradients back into neighboring
    chunks.  ``jax.jvp`` works unchanged on the returned function for ``K @ v``.

    Per-voxel array leaves inside ``*args`` (e.g. ``lam``, ``mu``, or history
    fields inside a ``Ctx`` ``NamedTuple``) are sliced automatically, and any
    ``SpectralOperator`` leaf is swapped for the chunk-scoped operator.

    Args:
        energy_fn: Scalar energy functional ``energy_fn(*args)``.
        op: Full-domain :class:`SpectralOperator` with a local ``(0, 1)``
            :class:`FiniteDifferenceScheme` (e.g. ``QuadFullScheme``,
            ``Tetra2Scheme``, ``Quad1RScheme``, ``Hex1RScheme``,
            ``ForwardScheme``).
        n_chunks: Number of chunks along ``axis`` (must divide
            ``op.space.shape[axis]``).
        axis: Spatial axis name (``"x"``, ``"y"``, or ``"z"``) to chunk along.
        argnums: Positional argument index differentiated by ``jax.grad``.

    Returns:
        A ``@jax.jit``-compiled gradient function with the same signature as
        ``jax.grad(energy_fn, argnums=argnums)``.
    """
    if not isinstance(op.scheme, FiniteDifferenceScheme):
        raise ValueError(
            f"chunked_grad requires a local FiniteDifferenceScheme, "
            f"got {type(op.scheme).__name__}."
        )
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}.")

    space = op.space
    dim = space.dim
    ax_idx = _resolve_axis(axis, dim)
    n_cells = space.shape[ax_idx]
    if n_cells % n_chunks != 0:
        raise ValueError(
            f"space.shape[{ax_idx}]={n_cells} is not divisible by n_chunks={n_chunks}."
        )

    flat_stencils = tuple(
        st for support in op.scheme.support_stencils for st in support
    )
    _, pad_width = op.scheme._build_conv_kernel(flat_stencils, adjoint=False)
    if pad_width[ax_idx] != (0, 1):
        raise ValueError(
            f"{type(op.scheme).__name__} has stencil pad_width={pad_width[ax_idx]} "
            f"on axis {axis!r}; chunked_grad supports (0, 1) stencils."
        )

    chunk_size = n_cells // n_chunks
    is_non_periodic = ax_idx in space.non_periodic_axes
    chunk_shape = space.shape[:ax_idx] + (chunk_size,) + space.shape[ax_idx + 1 :]
    chunk_lengths = (
        space.lengths[:ax_idx]
        + (space.lengths[ax_idx] / n_chunks,)
        + space.lengths[ax_idx + 1 :]
    )
    chunk_np_axes = tuple(
        _AXIS_NAMES[i] for i in sorted(set(space.non_periodic_axes) | {ax_idx})
    )
    chunk_space = SpectralSpace(
        lengths=chunk_lengths,
        shape=chunk_shape,
        non_periodic_axes=chunk_np_axes,
        transform=RFFTTransform(dim=dim),
    )
    chunk_scheme = type(op.scheme)(space=chunk_space, allow_even_grid=True)
    chunk_op = SpectralOperator(scheme=chunk_scheme, space=chunk_space)

    grad_chunk = jax.grad(energy_fn, argnums=argnums)
    full_spatial = space.shape
    full_node_shape = space.node_shape

    def _split_arg(arg):
        is_leaf = lambda x: isinstance(x, SpectralOperator)
        leaves, treedef = jax.tree_util.tree_flatten(arg, is_leaf=is_leaf)
        chunked_leaves = []
        static_leaves = []
        kinds = []
        for leaf in leaves:
            if isinstance(leaf, SpectralOperator):
                static_leaves.append(chunk_op)
                chunked_leaves.append(None)
                kinds.append("static")
            elif (
                isinstance(leaf, Array)
                and leaf.ndim >= dim
                and leaf.shape[:dim] == full_spatial
            ):
                new_shape = (
                    leaf.shape[:ax_idx]
                    + (n_chunks, chunk_size)
                    + leaf.shape[ax_idx + 1 :]
                )
                chunked_leaves.append(jnp.moveaxis(leaf.reshape(new_shape), ax_idx, 0))
                static_leaves.append(None)
                kinds.append("cell")
            else:
                static_leaves.append(leaf)
                chunked_leaves.append(None)
                kinds.append("static")
        return treedef, kinds, chunked_leaves, static_leaves

    def _gather_arg(treedef, kinds, chunked_leaves, static_leaves, idx):
        leaves = [
            c[idx] if k == "cell" else s
            for k, c, s in zip(kinds, chunked_leaves, static_leaves)
        ]
        return jax.tree_util.tree_unflatten(treedef, leaves)

    @jax.jit
    def residual(*args):
        u_arg = args[argnums]
        u_leaves, u_treedef = jax.tree_util.tree_flatten(u_arg)
        for leaf in u_leaves:
            if not (
                isinstance(leaf, Array)
                and leaf.ndim >= dim
                and leaf.shape[:dim] == full_node_shape
            ):
                raise ValueError(
                    f"chunked_grad expects differentiated field leaves with "
                    f"nodal shape {full_node_shape}, got {getattr(leaf, 'shape', type(leaf))}."
                )

        u_padded = [
            _pad_chunk_axis(leaf, ax_idx, is_non_periodic) for leaf in u_leaves
        ]
        other_splits = [
            None if i == argnums else _split_arg(a) for i, a in enumerate(args)
        ]

        def body(_, idx):
            u_c_leaves = [
                jax.lax.dynamic_slice_in_dim(
                    p, idx * chunk_size, chunk_size + 1, axis=ax_idx
                )
                for p in u_padded
            ]
            u_c = jax.tree_util.tree_unflatten(u_treedef, u_c_leaves)
            call_args = [
                u_c if i == argnums else _gather_arg(*other_splits[i], idx)
                for i in range(len(args))
            ]
            g_c = grad_chunk(*call_args)
            g_c_leaves = jax.tree_util.tree_leaves(g_c)
            g_ints = [
                jax.lax.slice_in_dim(g, 0, chunk_size, axis=ax_idx) for g in g_c_leaves
            ]
            g_halos = [
                jax.lax.index_in_dim(g, chunk_size, axis=ax_idx, keepdims=False)
                for g in g_c_leaves
            ]
            return None, (g_ints, g_halos)

        _, (g_ints, g_halos) = jax.lax.scan(body, None, jnp.arange(n_chunks))
        merged = [
            _merge_chunk_gradients(
                g_i, g_h, ax_idx, n_cells, orig.shape, is_non_periodic
            )
            for g_i, g_h, orig in zip(g_ints, g_halos, u_leaves)
        ]
        return jax.tree_util.tree_unflatten(u_treedef, merged)

    return residual
