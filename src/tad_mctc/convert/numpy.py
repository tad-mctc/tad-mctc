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
Conversion: numpy
=================

This module contains safe functions for numpy and pytorch interconversion.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import DTypeLike, NDArray

from ..autograd.checks import is_zerotensor
from ..autograd.unwrap import outside_transforms
from ..typing import Tensor, get_default_dtype

__all__ = ["numpy_to_tensor", "tensor_to_numpy"]


numpy_to_torch_dtype_dict = {
    np.dtype(np.bool_).type: torch.bool,
    np.dtype(np.float16).type: torch.float16,
    np.dtype(np.float32).type: torch.float32,
    np.dtype(np.float64).type: torch.float64,
    np.dtype(np.int8).type: torch.int8,
    np.dtype(np.int16).type: torch.int16,
    np.dtype(np.int32).type: torch.int32,
    np.dtype(np.int64).type: torch.int64,
    np.dtype(np.uint8).type: torch.uint8,
    np.dtype(np.uint16).type: torch.uint16,
    np.dtype(np.uint32).type: torch.uint32,
    np.dtype(np.uint64).type: torch.uint64,
    np.dtype(np.complex64).type: torch.complex64,
    np.dtype(np.complex128).type: torch.complex128,
}
"""Dict of NumPy dtype -> torch dtype (when the correspondence exists)"""


def numpy_to_tensor(
    x: NDArray[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Convert a numpy array to a PyTorch tensor.

    Parameters
    ----------
    x : NDArray[Any]
        Array to convert.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to `None`.
    dtype : :class:`torch.dtype` | None, optional
        Data type of the tensor. Defaults to `None`.

    Returns
    -------
    Tensor
        Converted PyTorch tensor.
    """
    if dtype is None:
        dtype = numpy_to_torch_dtype_dict.get(x.dtype.type, get_default_dtype())
    assert dtype is not None

    return torch.from_numpy(x).type(dtype).to(device)


def tensor_to_numpy(x: Tensor, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """
    Convert a PyTorch tensor to a numpy array.

    Works inside ``torch.func`` differentiation transforms (``jacrev``,
    ``jacfwd``) and eager ``torch.autograd.forward_ad`` by unwrapping primal
    values outside active transform layers. Always returns an independent
    copy.

    Parameters
    ----------
    x : Tensor
        Tensor to convert.
    dtype : DTypeLike | None, optional
        Data type of the array. Defaults to the tensor's matching NumPy dtype.

    Returns
    -------
    NDArray[Any]
        Converted numpy array.
    """
    with outside_transforms(x) as primal:
        if is_zerotensor(primal):
            np_dtype = (
                np.dtype(dtype)
                if dtype is not None
                else torch.empty((), dtype=primal.dtype, device="cpu")
                .numpy()
                .dtype
            )
            return np.zeros(tuple(primal.shape), dtype=np_dtype)

        on_cpu = primal.device.type == "cpu"
        arr: NDArray[Any] = primal.cpu().numpy(force=True)

    if dtype is None:
        return arr.copy() if on_cpu else arr

    return arr.astype(dtype, copy=on_cpu)
