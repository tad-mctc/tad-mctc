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
Data: Tables
============

Uniform construction, process-wide caching, and atomic-number lookup for
per-element tables (1D element tables and 2D pairwise tables) given either as
a :class:`Tensor` or as a :class:`TableFunction` such as
:func:`tad_mctc.data.radii.COV_D3`.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import Protocol, TypeVar

import torch

from ..autograd.unwrap import unwrap_primal, without_transforms
from ..convert.pytorch import normalize_device
from ..tools import is_compiling
from ..typing import Tensor

__all__ = ["TableFunction", "lookup_table", "resolve_table"]

_F = TypeVar("_F")


class TableFunction(Protocol):
    """
    A per-element table (such as ``radii.COV_D3``), created on the given
    device and dtype.

    The result must depend on ``device`` and ``dtype`` only: a
    :class:`~tad_mctc.ncoord.CNModel` builds each table once per
    device/dtype and reuses it for the rest of the process. To change the
    values, pass a new table (or a tensor) via
    :meth:`~tad_mctc.ncoord.CNModel.replace` instead of mutating state the
    callable reads.
    """

    def __call__(
        self, *, device: torch.device | None = None, dtype: torch.dtype
    ) -> Tensor:
        """Return the per-element table on ``device`` and ``dtype``."""


# Cache of the tensors built by a `TableFunction`, per device and dtype.
#
# The keys are weak references to the table functions: an entry lives only
# as long as its function. A function created anew for every call (a
# lambda, a `functools.partial`) therefore cannot grow the cache without
# bound, and its entry is dropped as soon as the function is freed. The
# module-level tables such as `radii.COV_D3` live for the whole process,
# and so do their entries.
#
# Weak keys also rule out a stale hit: unlike a bare `id()`, a weak
# reference is never mistaken for another object that later reuses the
# same address.
_TABLE_CACHE: weakref.WeakKeyDictionary[
    TableFunction, dict[tuple[torch.device, torch.dtype], Tensor]
] = weakref.WeakKeyDictionary()


def default_table_dtype(dtype: torch.dtype) -> Callable[[_F], _F]:
    """Tag a table factory with its default dtype for :func:`lookup_table`."""

    def mark(fn: _F) -> _F:
        setattr(fn, "_default_dtype", dtype)
        return fn

    return mark


def _default_dtype(table: Tensor | TableFunction) -> torch.dtype:
    """Default dtype of ``table`` when :func:`lookup_table` receives ``dtype=None``."""
    if isinstance(table, Tensor):
        return table.dtype
    return getattr(table, "_default_dtype", torch.double)


def build_table(
    values: Sequence[float] | Sequence[int] | Tensor,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    default_dtype: torch.dtype = torch.double,
) -> Tensor:
    """
    Construct a fresh, non-differentiable constant table tensor from immutable
    reference data (a Python sequence or a base CPU tensor).

    Used by all module-level atomic data tables in :mod:`tad_mctc.data` so they
    share one ``(device, dtype)`` contract and ``dtype=None`` fallback.
    """
    resolved_dtype = default_dtype if dtype is None else dtype
    if isinstance(values, Tensor):
        return values.to(device=device, dtype=resolved_dtype, copy=True)
    return torch.tensor(
        values, dtype=resolved_dtype, device=device, requires_grad=False
    )


def _resolve_cached(
    table: Tensor | TableFunction,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Resolve ``table`` to ``(device, dtype)`` using ``_TABLE_CACHE`` when
    safe (non-compiling and weakly referenceable)."""
    if isinstance(table, Tensor):
        return table.to(device=device, dtype=dtype)

    # A cold cache filled while tracing would make the table an output of
    # the graph. Inside a `torch.func` transform (e.g.
    # `torch.compile(jacrev(...))`), that output is a functorch wrapper,
    # which fails to compile with "Cannot access storage of TensorWrapper".
    # Without the cache, the table is just a constant of the graph.
    if is_compiling():
        return table(device=device, dtype=dtype)

    try:
        per_table = _TABLE_CACHE.setdefault(table, {})
    except TypeError:  # not weakly referenceable
        return table(device=device, dtype=dtype)

    key = (device, dtype)
    cached = per_table.get(key)
    if cached is None:
        # Build outside active `torch.func` layers so a cold cache filled
        # under `jacrev`/`jacfwd`/`vmap` always stores a plain Tensor.
        with without_transforms():
            cached = unwrap_primal(table(device=device, dtype=dtype))
        per_table[key] = cached
    return cached


def resolve_table(table: Tensor | TableFunction, like: Tensor) -> Tensor:
    """
    Resolve a per-element table on the device and dtype of `like`.

    A :class:`Tensor` is just moved with :meth:`Tensor.to` (a no-op if it is
    already on the right device and dtype). A :class:`TableFunction` is called
    once per device and dtype, and the table it builds is cached for as long as
    the function itself exists.

    The cache is bypassed while ``torch.compile`` traces, where the table is
    simply built as part of the graph, and for functions that cannot be
    weakly referenced, which are called anew every time.

    Parameters
    ----------
    table : Tensor | TableFunction
        Either an already-built table, or a function such as
        :func:`tad_mctc.data.radii.COV_D3` that builds one for a given
        device and dtype.
    like : Tensor
        Tensor whose device and dtype the table is resolved to.

    Returns
    -------
    Tensor
        The table, one entry per atomic number. Callers must treat it as
        read-only: it is shared, via the cache, with every other call
        site that resolves the same table on the same device and dtype.
    """
    return _resolve_cached(table, like.device, like.dtype)


def lookup_table(
    table: Tensor | TableFunction,
    numbers: Tensor,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Look up atomic constants for ``numbers`` from a cached per-element (1D) or
    pairwise (2D) table.

    Resolves ``table`` through the shared process-wide table cache on
    ``numbers.device`` (unless ``device`` is given explicitly) and ``dtype``
    (defaulting to ``table.dtype`` for a :class:`Tensor`, the table's own
    default dtype for built-in table factories, or ``torch.double`` for
    untagged :class:`TableFunction` callables). Because advanced indexing
    allocates a new tensor, callers may safely mutate the returned tensor
    without affecting the cache.

    Parameters
    ----------
    table : Tensor | TableFunction
        Per-element 1D table of shape ``(max_z + 1,)`` or pairwise 2D table of
        shape ``(max_z + 1, max_z + 1)``, or a :class:`TableFunction` building
        one.
    numbers : Tensor
        Atomic numbers of shape ``(..., nat)``.
    device : torch.device | str | None, optional
        Target device for the lookup result. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target dtype for the table values. Defaults to the table's own dtype
        (or ``torch.double`` for untagged callables).

    Returns
    -------
    Tensor
        Gathered atomic constants of shape ``(..., nat)`` for a 1D table or
        ``(..., nat, nat)`` for a 2D pairwise table.
    """
    target_device = (
        numbers.device if device is None else normalize_device(device)
    )
    target_dtype = _default_dtype(table) if dtype is None else dtype
    resolved = _resolve_cached(table, target_device, target_dtype)
    idx = numbers.to(device=target_device)
    if resolved.ndim == 2:
        return resolved[idx.unsqueeze(-1), idx.unsqueeze(-2)]
    return resolved[idx]
