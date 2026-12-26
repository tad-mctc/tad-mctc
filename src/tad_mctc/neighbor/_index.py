# This file is part of tad-mctc.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Neighbour search: shared index schema, shift coding, and build snapshots
========================================================================

Internal leaf helpers shared across :mod:`.list`, :mod:`.pairs`,
:mod:`.triangles`, :mod:`.tile_triangles`, :mod:`._search`,
:mod:`._pair_filter` and :mod:`._trisum_walkers`:

* Narrow integer storage schema (:data:`IDX_DTYPE`, :data:`IDX_MAX`,
  :data:`SHIFT_DTYPE`, derived bytes-per-slot, range guards, and build hook
  types).
* Canonical 64-bit shift and pair-key coding (:func:`shift_base`,
  :func:`encode_shift`, :func:`encode_pair_key`).
* Rank-agnostic zero-stride :meth:`~tad_mctc.tree.Node.to` conversion
  (:func:`convert_broadcast_child`).
* Build-snapshot validation, compatibility, and staleness helpers shared by
  :class:`~tad_mctc.neighbor.list.NeighborList` and
  :class:`~tad_mctc.neighbor.tile_triangles.TileTriangles`.
* Refusal of native code that PyTorch generates wrongly for sums over an index
  (:func:`check_native_code`).
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch

from .._version import __tversion__
from ..autograd._runtime import (
    compiles_natively,
    raise_while_tracing,
    traced_derivatives,
)
from ..autograd.checks import is_active_transform
from ..autograd.unwrap import outside_transforms
from ..batch import real_atoms
from ..convert.pytorch import normalize_device
from ..math import squared_norm
from ..tree import Node
from ..typing import Tensor
from .cell import check_cutoff

if TYPE_CHECKING:
    from ..io.structure import Structure

__all__ = [
    "IDX_DTYPE",
    "IDX_MAX",
    "MOLECULAR_BYTES_PER_SLOT",
    "PERIODIC_BYTES_PER_SLOT",
    "SEARCH_KERNELS",
    "SHIFT_DTYPE",
    "SearchKernelName",
    "StageHook",
    "VMAP_BUILD_ERROR",
    "box_distance_squared",
    "bucket_capacity",
    "check_index_range",
    "check_native_code",
    "check_shift_range",
    "check_snapshot_compatible",
    "convert_broadcast_child",
    "encode_pair_key",
    "encode_shift",
    "no_stage_hook",
    "shift_base",
    "snapshot_stale",
    "squared_threshold",
    "validate_build_snapshot",
]


SearchKernelName = Literal["native", "triton", "baddbmm", "broadcast"]
"""
The kernels a neighbour-list build can be told to use with its
``distance_kernel`` argument: the native CPU extension (``"native"``,
see :mod:`._backends.native`), the fused CUDA Triton pair filter (``"triton"``,
see :mod:`._backends.triton_pairs`), or the chunked PyTorch filters
(``"baddbmm"`` and ``"broadcast"``, see :mod:`._pair_filter`).
"""

SEARCH_KERNELS: tuple[SearchKernelName, ...] = (
    "native",
    "triton",
    "baddbmm",
    "broadcast",
)

# Dtype in which atom and pair indices are stored (`int32`, 4 B per index
# instead of 8, taking a molecular list from 17 to 9 bytes per capacity slot).
# Consumers widen slices lazily via `gather_index` on PyTorch < 2.8.
IDX_DTYPE = torch.int32

# Largest value stored in `IDX_DTYPE`: the phantom atom index (flattened atom
# count) or periodic ghost-pool size. Read at call time by `check_index_range`
# so tests can lower it without allocating a huge system.
IDX_MAX = torch.iinfo(IDX_DTYPE).max

# Dtype of stored periodic image shifts (`int16`, covering [-32768, 32767]
# cells). Checked by `check_shift_range` before narrowing so unwrapped cells
# never wrap silently.
SHIFT_DTYPE = torch.int16

# Exact bytes per padded `NeighborList` capacity slot: `idx_i` + `idx_j` +
# `mask`, plus 3 x `SHIFT_DTYPE` for periodic lists (molecular lists store a
# zero-stride single-row shift view).
MOLECULAR_BYTES_PER_SLOT = 2 * IDX_DTYPE.itemsize + torch.bool.itemsize
PERIODIC_BYTES_PER_SLOT = MOLECULAR_BYTES_PER_SLOT + 3 * SHIFT_DTYPE.itemsize

# Before PyTorch 2.14, native code (the default backend of `torch.compile`) has
# two bugs that no choice of operations avoids:
#
# - On the CPU, it can read the sums of a batch or of `vmap` before all pairs were
#   added. If a loop over the flat sums of all systems is merged with a loop over
#   systems and atoms (a value per atom times one per system), it forgets that the
#   merged loop has to wait for the sums. One system has no such loops.
# - In forward mode, sums over pairs start from a zero tensor without memory in
#   place of a missing tangent. PyTorch replaces it by true zeros while tracing,
#   except if another tensor of the same shape was expanded before. Then, native
#   code crashes.
_NATIVE_CODE_BUGS = __tversion__ < "2.14.0"

# Relative slack, in units of the machine epsilon of the positions' dtype,
# on a squared distance threshold. Different distance kernels (the `baddbmm`
# expansion, broadcast difference, Triton, native C++) round a pair right at
# a threshold to either side; the slack makes all of them keep such a pair,
# while consumers wanting an exact cutoff re-mask with their own distances.
_THRESHOLD_SLACK: float = 8.0

# Raised by every index build whose structure is batched by `vmap`.
VMAP_BUILD_ERROR = (
    "A neighbour list cannot be built inside `torch.func.vmap`: its size "
    "depends on the data. Build the list(s) outside `vmap` (at a common "
    "`capacity` for lists that are stacked) and pass them in."
)


def squared_threshold(threshold: float, dtype: torch.dtype) -> float:
    """
    The squared threshold that a squared distance is compared against.

    It has a few ulps of slack (see :data:`_THRESHOLD_SLACK`) so that the result
    at a tie does not depend on the distance kernel.

    Parameters
    ----------
    threshold : float
        Distance threshold.
    dtype : torch.dtype
        Floating point data type of the distances.

    Returns
    -------
    float
        The squared threshold.
    """
    slack = _THRESHOLD_SLACK * torch.finfo(dtype).eps
    return float(threshold) * float(threshold) * (1.0 + slack)


@torch.no_grad()
def box_distance_squared(
    lo_a: Tensor, hi_a: Tensor, lo_b: Tensor, hi_b: Tensor
) -> Tensor:
    """
    Squared Euclidean separation between axis-aligned bounding boxes.

    The shapes of the bounds, ``(..., 3)``, are broadcast against each other.

    Parameters
    ----------
    lo_a, hi_a : Tensor
        Lower and upper corner of the first boxes.
    lo_b, hi_b : Tensor
        Lower and upper corner of the second boxes.

    Returns
    -------
    Tensor
        Squared distances of shape ``(...)``, zero for overlapping boxes.
    """
    d_lo = (lo_a - hi_b).clamp_min_(0.0)
    d_hi = (lo_b - hi_a).clamp_min_(0.0)
    return squared_norm(d_lo.add_(d_hi))


class StageHook(Protocol):
    """
    Context manager factory entered around one labelled step of a
    neighbour-list build (see :func:`.list.build_neighborlists`).
    """

    def __call__(self, label: str) -> contextlib.AbstractContextManager[object]:
        """Return a context manager wrapping build stage ``label``."""


def no_stage_hook(label: str) -> contextlib.AbstractContextManager[None]:
    """
    The default stage hook: runs each step as it is.

    Parameters
    ----------
    label : str
        Name of the step, which is ignored.

    Returns
    -------
    contextlib.AbstractContextManager[None]
        A context manager that does nothing.
    """
    del label
    return contextlib.nullcontext()


def bucket_capacity(n: int) -> int:
    """
    Round a count up to a sixteenth of its power of two.

    A count that varies by a few percent between rebuilds thereby mostly keeps
    its capacity, whatever the size of the system, at no more than a sixteenth
    of padding. ``native_pairs.cpp`` applies the same rule.

    Parameters
    ----------
    n : int
        The count.

    Returns
    -------
    int
        The capacity, at least ``n``.
    """
    step = max(1, 1 << max(0, n.bit_length() - 5))
    return -(-n // step) * step


def check_index_range(max_index: int, what: str = "atom") -> None:
    """
    Check that an index fits :data:`IDX_DTYPE`.

    Reads :data:`IDX_MAX` at call time so tests can exercise the guard without
    allocating a billion-atom system.

    Parameters
    ----------
    max_index : int
        Largest index to store.
    what : str, optional
        What is indexed, for the error message. Defaults to ``"atom"``.

    Raises
    ------
    ValueError
        The index exceeds the range.
    """
    if max_index > IDX_MAX:
        raise ValueError(
            f"The largest {what} index of this index would be {max_index}, "
            f"above the 32-bit int32 maximum ({IDX_MAX}) that `{IDX_DTYPE}` "
            "can store."
        )


def check_shift_range(
    shifts: Tensor, what: str = "image shift"
) -> tuple[int, int] | None:
    """
    Check that image shifts fit the signed range of :data:`SHIFT_DTYPE`.

    Parameters
    ----------
    shifts : Tensor
        Integer shifts of any shape.
    what : str, optional
        What is checked, for the error message. Defaults to ``"image shift"``.

    Returns
    -------
    tuple[int, int] | None
        Smallest and largest entry, or ``None`` if there is nothing to check
        (empty shifts, or shifts already in :data:`SHIFT_DTYPE`).

    Raises
    ------
    ValueError
        An entry lies outside the range.
    """
    if shifts.numel() == 0 or shifts.dtype == SHIFT_DTYPE:
        return None

    shift_min = torch.iinfo(SHIFT_DTYPE).min
    shift_max = torch.iinfo(SHIFT_DTYPE).max
    # Both bounds are checked in one device sync because signed `int16` is
    # asymmetric: `-32768` fits, `+32768` does not.
    lowest, highest = torch.aminmax(shifts)
    low, high = torch.stack((lowest, highest)).tolist()
    if low < shift_min or high > shift_max:
        bad = low if low < shift_min else high
        raise ValueError(
            f"Periodic {what} {bad} lies outside what `{SHIFT_DTYPE}` "
            f"(range [{shift_min}, {shift_max}]) can hold. Wrap `positions` "
            "into the cell or check `lattice` and `cutoff`."
        )

    return int(low), int(high)


def shift_base(max_shift: int) -> int:
    """
    Odd shift-code radix with room for the difference of two shifts.

    Parameters
    ----------
    max_shift : int
        Largest magnitude of a shift component.

    Returns
    -------
    int
        The base of :func:`encode_shift`.
    """
    return 4 * max_shift + 1


def encode_shift(shift: Tensor, base: int) -> Tensor:
    """
    Encode image shifts as one integer each.

    The code ``(s0 * base + s1) * base + s2`` is linear in the shift.

    Parameters
    ----------
    shift : Tensor
        Integer shifts of shape ``(n, 3)``.
    base : int
        Base of the code, see :func:`shift_base`.

    Returns
    -------
    Tensor
        Codes of shape ``(n,)``.
    """
    return (shift[:, 0] * base + shift[:, 1]) * base + shift[:, 2]


def encode_pair_key(
    low: Tensor,
    high: Tensor,
    code: Tensor | None,
    n_point: int,
    n_code: Tensor | int,
) -> Tensor:
    """
    Unique canonical 64-bit key of each pair.

    Parameters
    ----------
    low, high : Tensor
        Points of each pair, shape ``(n,)``.
    code : Tensor | None
        Shift code of each pair, ``None`` for a molecule.
    n_point : int
        Number of points.
    n_code : Tensor | int
        Number of shift codes.

    Returns
    -------
    Tensor
        Keys that sort by ``low``, then ``high``, then ``code``.
    """
    key = low * n_point + high
    if code is None:
        return key
    return key * n_code + (code + (n_code - 1) // 2)


def convert_broadcast_child(
    node: Node,
    name: str,
    value: Any,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
    *,
    zero_trailing: tuple[int, ...] | None = None,
) -> Any:
    """
    Convert one child field for :meth:`Node.to`.

    Zero-stride broadcast storage of all-zero molecular shift and code fields is
    preserved.

    Parameters
    ----------
    node : Node
        Node that owns the field.
    name : str
        Name of the field.
    value : Any
        Value of the field.
    device : torch.device | str | None
        Target device, ``None`` to keep the current one.
    dtype : torch.dtype | None
        Target dtype, ``None`` to keep the current one.
    zero_trailing : tuple[int, ...] | None, optional
        Trailing shape of an all-zero field. Moving it to another device creates
        a fresh zero-stride view of shape ``value.shape`` (even if ``value`` was
        previously materialized by ``torch.stack``). Defaults to ``None``, i.e.,
        the field is converted like any other.

    Returns
    -------
    Any
        The converted value.
    """
    if (
        zero_trailing is not None
        and isinstance(value, Tensor)
        and device is not None
    ):
        target = normalize_device(device)
        if target != value.device:
            base_shape = zero_trailing if zero_trailing else (1,)
            zero = torch.zeros(base_shape, dtype=value.dtype, device=target)
            return zero.expand(value.shape)

    return Node._convert_child(node, name, value, device, dtype)


class _BuildSnapshot(Protocol):
    """
    Read-only structural view of the 8 build-snapshot fields shared by
    :class:`~tad_mctc.neighbor.list.NeighborList` and
    :class:`~tad_mctc.neighbor.tile_triangles.TileTriangles`.
    """

    @property
    def build_positions(self) -> Tensor:
        """Detached snapshot of atomic positions at build time."""

    @property
    def build_real_mask(self) -> Tensor:
        """Detached boolean mask of real (non-padding) atoms at build time."""

    @property
    def build_lattice(self) -> Tensor | None:
        """Detached snapshot of lattice vectors, or ``None`` if molecular."""

    @property
    def periodic_axes(self) -> Tensor | None:
        """Boolean mask of periodic axes, or ``None`` if molecular."""

    @property
    def cutoff(self) -> float:
        """Real-space cutoff radius the index was built for."""

    @property
    def skin(self) -> float:
        """Extra Verlet skin radius searched beyond ``cutoff``."""

    @property
    def periodic(self) -> bool:
        """Whether the index was built with periodic boundary conditions."""

    @property
    def numbers_shape(self) -> tuple[int, ...]:
        """Shape of ``structure.numbers`` at build time."""


def validate_build_snapshot(index: _BuildSnapshot, *, label: str) -> None:
    """
    Validate the build snapshot of an index.

    Parameters
    ----------
    index : _BuildSnapshot
        Index to validate.
    label : str
        Name of the index class, for error messages.

    Raises
    ------
    ValueError
        Fields of the snapshot contradict each other.
    """
    if index.periodic != (index.build_lattice is not None):
        raise ValueError(
            f"`periodic` is {index.periodic}, but `build_lattice` is "
            f"{'set' if index.build_lattice is not None else 'None'}; "
            f"`{label}` is periodic exactly if it was built with a lattice."
        )

    pos_atoms = tuple(index.build_positions.shape[:-1])
    if index.numbers_shape != pos_atoms:
        raise ValueError(
            f"`numbers_shape` {index.numbers_shape} does not match "
            f"`build_positions`, whose atoms have shape {pos_atoms}."
        )

    if index.build_real_mask.dtype != torch.bool:
        raise ValueError("`build_real_mask` must have dtype `bool`.")

    if tuple(index.build_real_mask.shape) != index.numbers_shape:
        raise ValueError(
            "`build_real_mask` shape does not match the atoms the index was "
            "built for."
        )

    if (
        index.periodic_axes is not None
        and index.periodic_axes.dtype != torch.bool
    ):
        raise ValueError("`periodic_axes` must have dtype `bool`.")


def check_native_code(
    atoms_shape: tuple[int, ...], device: torch.device
) -> None:
    """
    Raise if native code for sums over an index can crash or be wrong (see
    :data:`_NATIVE_CODE_BUGS`).

    Parameters
    ----------
    atoms_shape : tuple[int, ...]
        Shape of the atoms the index was built for, ``(..., nat)``.
    device : torch.device
        Device of the sums.

    Raises
    ------
    RuntimeError
        The default backend of ``torch.compile`` before PyTorch 2.14 with a
        forward-mode derivative or, on the CPU, with a batch or ``vmap``.
    """
    if not (_NATIVE_CODE_BUGS and compiles_natively()):
        return

    layers = traced_derivatives().layers
    several = "Vmap" in layers or math.prod(atoms_shape[:-1]) > 1
    if "Jvp" in layers or (several and device.type == "cpu"):
        raise_while_tracing(
            "Before PyTorch 2.14, the default backend of `torch.compile` can "
            "crash or return wrong results if a neighbour list is used with a "
            "batch, `vmap` or forward-mode derivatives (`jvp`, `jacfwd`, "
            "`hessian`). Compile one system with `grad` and `jacrev`, or use "
            '`backend="aot_eager"` or a later version.'
        )


def check_snapshot_compatible(
    index: _BuildSnapshot,
    structure: Structure,
    cutoff: float,
    *,
    label: str,
    kind: str,
) -> None:
    """
    Check that an index can be used for a structure and a cutoff.

    Parameters
    ----------
    index : _BuildSnapshot
        Index to check.
    structure : Structure
        Structure the index is used with.
    cutoff : float
        Real-space cutoff of the consumer.
    label : str
        Name of the index class, for error messages.
    kind : str
        Kind of the index, for error messages.

    Raises
    ------
    ValueError
        The index does not match the structure or does not cover the cutoff.
    RuntimeError
        Native code for sums over the index can crash or be wrong (see
        :func:`check_native_code`).
    """
    check_native_code(index.numbers_shape, structure.positions.device)

    if tuple(structure.numbers.shape) != index.numbers_shape:
        raise ValueError(
            f"`{label}` was built for atoms of shape {index.numbers_shape}, "
            "but `structure.numbers` has shape "
            f"{tuple(structure.numbers.shape)}; rebuild it from this "
            "`Structure`."
        )

    real_mask = real_atoms(structure.numbers)
    if not (
        is_active_transform(real_mask)
        or is_active_transform(index.build_real_mask)
    ):
        with outside_transforms((real_mask, index.build_real_mask)) as (
            mask_val,
            build_real_mask,
        ):
            build_real_mask = build_real_mask.to(mask_val.device)
            if bool((mask_val != build_real_mask).any()):
                raise ValueError(
                    "`structure.numbers` has a different real-atom mask than "
                    f"this `{label}`; rebuild it after changing padding."
                )

    if index.periodic and structure.lattice is None:
        raise ValueError(
            f"`{label}` was built with a lattice, but `structure.lattice` is "
            "`None`; use the `Structure` it was built from."
        )
    if not index.periodic and structure.lattice is not None:
        raise ValueError(
            f"`structure.lattice` is set, but `{label}` is a molecular "
            f"{kind} (built without a lattice); rebuild it from this "
            "`Structure`."
        )

    check_cutoff(cutoff, "cutoff")
    if index.cutoff < cutoff:
        raise ValueError(
            f"`{label}.cutoff` ({index.cutoff}) is smaller than the "
            f"consumer's cutoff ({cutoff}); rebuild it with at least this "
            "cutoff."
        )

    if not index.periodic:
        return

    periodic = structure.periodic
    assert periodic is not None and index.periodic_axes is not None
    if is_active_transform(periodic) or is_active_transform(
        index.periodic_axes
    ):
        return

    with outside_transforms((periodic, index.periodic_axes)) as (
        periodic_val,
        list_axes,
    ):
        list_axes = list_axes.to(periodic_val.device)
        if bool((periodic_val != list_axes).any()):
            raise ValueError(
                f"`{label}.periodic_axes` ({list_axes.tolist()}) differ from "
                f"the structure's periodic axes ({periodic_val.tolist()}); "
                "rebuild it from this `Structure`."
            )


@torch.no_grad()
def snapshot_stale(
    index: _BuildSnapshot, structure: Structure, *, label: str
) -> Tensor:
    """
    Whether an index should be rebuilt for a structure.

    Parameters
    ----------
    index : _BuildSnapshot
        Index to check.
    structure : Structure
        Current state of the structure the index was built from.
    label : str
        Name of the index class, for error messages.

    Returns
    -------
    Tensor
        Scalar boolean tensor.

    Raises
    ------
    ValueError
        Only one of the index and the structure is periodic.
    """
    positions = structure.positions
    if index.skin == 0.0:
        return torch.tensor(True, device=positions.device)

    real_mask = real_atoms(structure.numbers)
    if tuple(real_mask.shape) != index.numbers_shape:
        return torch.tensor(True, device=positions.device)

    real_mask_dev = real_mask.to(positions.device)
    real_mask_changed = (
        real_mask_dev != index.build_real_mask.to(positions.device)
    ).any()

    # `displacement` is deliberately *not* wrapped to its minimum image: `shift`
    # counts cells relative to the caller's own positions, so an atom re-wrapped
    # into the cell (moved by a whole lattice vector) leaves every stored shift
    # of its pairs off by that vector. Re-wrapping therefore costs one rebuild.
    displacement = positions - index.build_positions.to(positions.device)
    displacement = torch.where(real_mask_dev.unsqueeze(-1), displacement, 0.0)
    lattice_changed = torch.tensor(False, device=positions.device)

    if index.periodic:
        lattice = structure.lattice
        if lattice is None:
            raise ValueError(
                f"`structure.lattice` is `None`, but `{label}` is periodic; "
                "pass the current state of the `Structure` it was built from."
            )

        periodic = structure.periodic
        assert (
            periodic is not None
            and index.periodic_axes is not None
            and index.build_lattice is not None
        ), "a periodic index always records its axes and lattice"

        list_axes = index.periodic_axes.to(lattice.device)

        # Conservative: any change to the periodic-axis mask or to an active
        # cell vector counts as stale, since it alters the image topology and
        # pair distances. Inactive rows are masked so placeholder or non-finite
        # entries are ignored while periodicity is unchanged.
        periodic_changed = torch.any(periodic != list_axes)
        active = list_axes.unsqueeze(-1)
        build_lattice = index.build_lattice.to(lattice.device)
        lattice_changed = periodic_changed | torch.any(
            torch.where(active, lattice != build_lattice, False)
        )
    elif structure.lattice is not None:
        raise ValueError(
            f"`structure.lattice` is set, but `{label}` is molecular; "
            "pass the current state of the `Structure` it was built from."
        )

    if displacement.numel() == 0:
        drift = positions.new_zeros(())
    else:
        drift = displacement.norm(dim=-1).max()

    # Negate `<=` rather than using `>` so non-finite real-atom drifts
    # (`NaN`/`Inf`) evaluate to `True` (stale) instead of silently fresh.
    return (~(drift <= index.skin / 2)) | lattice_changed | real_mask_changed
