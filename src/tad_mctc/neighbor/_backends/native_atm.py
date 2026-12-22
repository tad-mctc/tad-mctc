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
Native CPU ATM backend adapter
==============================

OpenMP CPU implementation of :class:`~tad_mctc.neighbor._backends.atm_backend.ATMBackend`
for CSR :class:`~tad_mctc.neighbor.triangles.Triangles`, mirroring
:mod:`.triton_atm` and :mod:`.triton_tile_atm`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ...typing import Tensor
from . import native
from .atm_backend import ATMSums, pack_csr_factors, unpack_csr_sums

if TYPE_CHECKING:
    from ..triangles import Triangles

__all__ = ["atm_backend"]


class _NativeATM:
    """CPU OpenMP ATM kernel adapter backed by the native C++ extension."""

    def __init__(self, module: Any) -> None:
        self._module = module

    def forward(
        self,
        triangles: Triangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        *,
        fuse: bool,
    ) -> tuple[Tensor, ATMSums | None]:
        damped = z is not None
        # Several threads add backward sums atomically; deterministically,
        # backward runs on one thread while forward keeps its threads.
        do_fuse = fuse and (
            not torch.are_deterministic_algorithms_enabled()
            or torch.get_num_threads() == 1
        )
        factors = pack_csr_factors(u, g, z, coefficient, need_inv_u=do_fuse)

        if do_fuse:
            energy: Tensor
            ones: Tensor
            energy, ones = self._module.atm_fused_cpu(
                *triangles._kernel_args(), factors, damped
            )
            return energy, unpack_csr_sums(ones, damped=damped)

        energy = self._module.atm_cpu(
            *triangles._kernel_args(), factors, damped
        )
        return energy, None

    def backward(
        self,
        triangles: Triangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        grad: Tensor,
    ) -> ATMSums:
        damped = z is not None
        factors = pack_csr_factors(u, g, z, coefficient, need_inv_u=True)
        sums: Tensor = self._module.atm_backward_cpu(
            *triangles._kernel_args(),
            factors,
            grad,
            torch.are_deterministic_algorithms_enabled(),
            damped,
        )
        return unpack_csr_sums(sums, damped=damped)


def atm_backend(
    index: tuple[Tensor, ...], factors: tuple[Tensor, ...]
) -> _NativeATM | None:
    """
    Select the native CPU backend of the ATM kernel.

    Parameters
    ----------
    index : tuple[Tensor, ...]
        Index tensors of the triangles.
    factors : tuple[Tensor, ...]
        Factors of the entries.

    Returns
    -------
    _NativeATM | None
        The backend, or ``None`` if a tensor is not on the CPU, the dtype is not
        supported or the extension is not loaded.
    """
    if not all(t.device.type == "cpu" for t in (*index, *factors)):
        return None

    dtypes = {t.dtype for t in factors}
    if len(dtypes) != 1 or not dtypes <= set(native.SUPPORTED_DTYPES):
        return None

    module, _ = native.load()
    return None if module is None else _NativeATM(module)
