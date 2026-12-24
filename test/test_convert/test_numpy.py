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
Test numpy and PyTorch interconversion.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch
from numpy.typing import DTypeLike
from torch.autograd import forward_ad
from torch.func import jacfwd, jacrev, vmap

from tad_mctc import convert
from tad_mctc._version import __tversion__
from tad_mctc.typing import DD, Generator, Tensor, get_default_dtype

from ..conftest import DEVICE


def test_np_to_torch_float32() -> None:
    """Test if the dtype is retained."""
    arr = np.zeros((10, 10), dtype=np.float32)
    tensor = convert.numpy_to_tensor(arr, dtype=torch.float32)

    assert isinstance(tensor, Tensor)
    assert tensor.dtype == torch.float32


def test_np_to_torch_float64() -> None:
    """Test if the dtype is retained."""
    arr = np.zeros((10, 10), dtype=np.float64)
    tensor = convert.numpy_to_tensor(arr, dtype=torch.float64)

    assert isinstance(tensor, Tensor)
    assert tensor.dtype == torch.float64


def test_np_to_torch_default() -> None:
    """Test if the dtype is retained."""
    arr = np.zeros((10, 10), dtype=np.float64)
    tensor = convert.numpy_to_tensor(arr, dtype=get_default_dtype())

    assert isinstance(tensor, Tensor)
    assert tensor.dtype == get_default_dtype()


def test_np_to_torch_default_context() -> None:
    """Test if the dtype is retained."""

    @contextmanager
    def torch_default_dtype(dtype: torch.dtype) -> Generator[None, None, None]:
        original_dtype = get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            yield
        finally:
            torch.set_default_dtype(original_dtype)

    with torch_default_dtype(torch.float64):
        arr = np.zeros((10, 10), dtype=np.float64)
        tensor = convert.numpy_to_tensor(arr)

        assert isinstance(tensor, Tensor)
        assert tensor.dtype == get_default_dtype()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_np_to_torch_with_dtype(dtype: torch.dtype) -> None:
    arr = np.zeros((10, 10))
    tensor = convert.numpy_to_tensor(arr, dtype=dtype)

    assert isinstance(tensor, Tensor)
    assert tensor.dtype == dtype


@pytest.mark.parametrize("dtype", [np.bool_, np.uint16, np.complex128])
def test_np_to_torch_keeps_dtype(dtype: type[np.generic]) -> None:
    """Without `dtype`, that of the array is kept: a complex array would lose
    its imaginary part otherwise."""
    arr = np.array([0, 1, 1j if dtype is np.complex128 else 1], dtype=dtype)
    back = convert.tensor_to_numpy(convert.numpy_to_tensor(arr))

    assert back.dtype == arr.dtype
    np.testing.assert_array_equal(back, arr)


@pytest.mark.parametrize("device_str", ["cpu"])
def test_np_to_torch_with_device(device_str: str) -> None:
    device = convert.str_to_device(device_str)

    arr = np.zeros((10, 10))
    tensor = convert.numpy_to_tensor(arr, device=device)

    assert isinstance(tensor, Tensor)
    assert tensor.device == device


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_torch_to_np_with_dtype(
    dtype: np.dtype[np.float32 | np.float64],
) -> None:
    tensor = torch.zeros((10, 10))
    arr = convert.tensor_to_numpy(tensor, dtype=dtype)

    assert isinstance(arr, np.ndarray)
    assert arr.dtype == dtype


@pytest.mark.parametrize("device_str", ["cpu"])
def test_torch_to_np_with_device(device_str: str) -> None:
    device = convert.str_to_device(device_str)

    tensor = torch.zeros((10, 10), device=device)
    arr = convert.tensor_to_numpy(tensor)

    assert isinstance(arr, np.ndarray)


@pytest.mark.skipif(__tversion__ > (2, 7, 1), reason="Requires torch<=2.7.1")
def test_torch_to_np_with_transforms_fail() -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    # Create a tensor with requires_grad=True
    x = torch.tensor([3, 3], **dd, requires_grad=True)
    y = torch.tensor([[3, 2], [1, 4]], dtype=torch.double)

    def simple_function(x: Tensor, y: Tensor) -> Tensor:
        _ = np.array(y.tolist())  # fails!
        return x**2

    jacobian_func = jacrev(simple_function)

    with pytest.raises(RuntimeError):
        jacobian_func(x, y)


@pytest.mark.parametrize("npdtype", [np.float32, np.float64, np.int64])
def test_torch_to_np_with_transforms(npdtype: DTypeLike) -> None:
    """Convert contiguous, sliced, and transposed tensors under transforms."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], **dd)
    y = torch.tensor([[3.0, 2.0], [1.0, 4.0]], **dd)
    x_ref = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=npdtype)
    y_ref = np.array([[3.0, 2.0], [1.0, 4.0]], dtype=npdtype)

    def convert_inside(a: Tensor, b: Tensor) -> Tensor:
        a_np = convert.tensor_to_numpy(a, dtype=npdtype)
        a_slice = convert.tensor_to_numpy(a[:, 1:], dtype=npdtype)
        a_t = convert.tensor_to_numpy(a.T, dtype=npdtype)
        b_np = convert.tensor_to_numpy(b, dtype=npdtype)

        assert a_np.dtype == npdtype
        assert b_np.dtype == npdtype
        np.testing.assert_array_equal(a_np, x_ref)
        np.testing.assert_array_equal(a_slice, x_ref[:, 1:])
        np.testing.assert_array_equal(a_t, x_ref.T)
        np.testing.assert_array_equal(b_np, y_ref)

        return (a**2).sum()

    jacrev(convert_inside)(x.clone().requires_grad_(), y)
    jacrev(jacrev(convert_inside))(x.clone().requires_grad_(), y)
    jacfwd(convert_inside)(x.clone(), y)
    jacfwd(jacrev(convert_inside))(x.clone().requires_grad_(), y)


def test_torch_to_np_forward_ad_and_copy() -> None:
    """Unpack eager forward-AD duals and return an independent copy."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], **dd)

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x, torch.ones_like(x))
        arr = convert.tensor_to_numpy(dual)

    np.testing.assert_array_equal(arr, [[1.0, 2.0], [3.0, 4.0]])

    arr[0, 0] = -99.0
    assert x[0, 0].item() == 1.0


def test_torch_to_np_vmap() -> None:
    """Allow unbatched tensors inside vmap and reject batched tensors."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    batch = torch.tensor([[1.0, 2.0], [3.0, 4.0]], **dd)
    const = torch.tensor([5.0, 6.0], **dd)

    def read_unbatched(row: Tensor) -> Tensor:
        np.testing.assert_array_equal(
            convert.tensor_to_numpy(const), [5.0, 6.0]
        )
        return row * 2.0

    def read_batched(row: Tensor) -> Tensor:
        convert.tensor_to_numpy(row)
        return row

    vmap(read_unbatched)(batch)

    with pytest.raises(RuntimeError):
        vmap(read_batched)(batch)


def test_torch_to_np_zerotensor() -> None:
    """Convert a PyTorch symbolic ZeroTensor to a writable numpy zero array,
    whatever the default device is."""
    zero = (
        torch.ops.aten._efficientzerotensor(  # pylint: disable=protected-access
            (2, 3), dtype=torch.double
        )
    )
    with torch.device("meta"):
        arr = convert.tensor_to_numpy(zero)

    assert arr.shape == (2, 3)
    assert arr.dtype == np.float64
    np.testing.assert_array_equal(arr, np.zeros((2, 3), dtype=np.float64))
    arr[0, 0] = 1.0
    assert arr[0, 0] == 1.0
