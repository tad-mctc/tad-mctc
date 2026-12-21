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
Test the packing utility functions.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tad_mctc.autograd import dgradcheck
from tad_mctc.batch import pack
from tad_mctc.convert import normalize_device
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.typing import DD

from ..conftest import DEVICE
from ..utils import _rng

mol1 = torch.tensor([1, 1])  # H2
mol2 = torch.tensor([8, 1, 1])  # H2O


def test_single_tensor() -> None:
    # dummy test: only give single tensor
    assert (mol1 == pack(mol1)).all()


def test_standard() -> None:
    # standard packing
    ref = torch.tensor(
        [
            [1, 1, 0],  # H2
            [8, 1, 1],  # H2O
        ],
    )
    packed = pack([mol1, mol2])
    assert (packed == ref).all()


def test_axis() -> None:
    ref = torch.tensor(
        [
            [1, 1, 0],  # H2
            [8, 1, 1],  # H2O
        ],
    )

    # different axis
    packed = pack([mol1, mol2], axis=-1)
    assert (packed == ref.T).all()


def test_size() -> None:
    ref = torch.tensor(
        [
            [1, 1, 0, 0],  # H2
            [8, 1, 1, 0],  # H2O
        ],
    )

    # one additional column of padding
    packed = pack([mol1, mol2], size=[4])
    assert (packed == ref).all()


def test_return_mask() -> None:
    packed, mask = pack(
        [
            torch.tensor([1.0]),
            torch.tensor([2.0, 2.0]),
            torch.tensor([3.0, 3.0, 3.0]),
        ],
        return_mask=True,
    )

    ref_packed = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [3.0, 3.0, 3.0],
        ]
    )

    ref_mask = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
            [True, True, True],
        ]
    )

    assert (packed == ref_packed).all()
    assert (mask == ref_mask).all()


def test_return_mask_axis() -> None:
    packed, mask = pack(
        [
            torch.tensor([1.0]),
            torch.tensor([2.0, 2.0]),
            torch.tensor([3.0, 3.0, 3.0]),
        ],
        axis=-1,
        return_mask=True,
    )

    ref_packed = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [3.0, 3.0, 3.0],
        ]
    )

    ref_mask = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
            [True, True, True],
        ]
    )

    # different axis
    assert (packed == ref_packed.T).all()
    assert (mask == ref_mask.T).all()


###############################################################################


def test_pack() -> None:
    """Sanity test of batch packing operation."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    # Generate matrix list
    sizes = np.random.randint(2, 8, (10,))
    matrices = [_rng((i, i), dd) for i in sizes]

    # Pack matrices into a single tensor
    packed = pack(matrices)

    # Construct a numpy equivalent
    max_size = max(packed.shape[1:])
    ref = np.stack(
        [np.pad(i.cpu().numpy(), (0, max_size - len(i))) for i in matrices]
    )

    equivalent = np.all((packed.cpu().numpy() - ref) < 1e-12)
    assert equivalent, "Check pack method against numpy"

    same_device = packed.device == normalize_device(DEVICE)
    assert same_device, "Device persistence check (packed tensor)"

    # Check that the mask is correct
    *_, mask = pack(
        [
            torch.rand(1, device=DEVICE),
            torch.rand(2, device=DEVICE),
            torch.rand(3, device=DEVICE),
        ],
        return_mask=True,
    )

    ref_mask = torch.tensor(
        [[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool, device=DEVICE
    )

    same_device_mask = mask.device == normalize_device(DEVICE)
    eq = torch.all(torch.eq(mask, ref_mask))

    assert eq, "Mask yielded an unexpected result"
    assert same_device_mask, "Device persistence check (mask)"


@pytest.mark.grad
def test_pack_grad() -> None:
    """Gradient stability test of batch packing operation."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    sizes = np.random.randint(2, 6, (3,))
    tensors = [_rng((i, i), dd).requires_grad_(True) for i in sizes]

    def proxy(*args: torch.Tensor) -> torch.Tensor:
        # Proxy function is used to prevent an undiagnosed error from occurring.
        return pack(list(args))

    grad_is_safe = dgradcheck(proxy, tensors, raise_exception=False)
    assert grad_is_safe, "Gradient stability test"


def test_pack_single_tensor_return_mask() -> None:
    """``pack(tensor, return_mask=True)`` honours its tuple return contract."""
    t = torch.tensor([1.0, 2.0, 3.0], device=DEVICE)
    packed, mask = pack(t, return_mask=True)
    assert torch.equal(packed, t)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, torch.ones_like(t, dtype=torch.bool))


def test_pack_rejects_empty_and_mismatched_inputs() -> None:
    """``pack`` rejects empty sequences, mixed dtypes/devices, and mismatched
    ranks explicitly instead of failing late or truncating silently."""
    with pytest.raises(ValueError, match="empty"):
        pack([])

    with pytest.raises(DtypeError, match="dtype"):
        pack(
            [
                torch.tensor([1.0], dtype=torch.float32),
                torch.tensor([1.0], dtype=torch.float64),
            ]
        )

    with pytest.raises(DeviceError, match="device"):
        pack(
            [
                torch.tensor([1.0], device="cpu"),
                torch.empty((1,), device="meta"),
            ]
        )

    with pytest.raises(ValueError, match="dimensions"):
        pack([torch.tensor([1.0]), torch.tensor([[1.0]])])


def test_pack_under_torch_func_transforms() -> None:
    """`pack` composes cleanly with `jacrev`, `jacfwd`, and `vmap`."""
    from torch.func import jacfwd, jacrev, vmap

    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], **dd)
    b = torch.tensor(
        [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0], [11.0, 12.0, 13.0]], **dd
    )

    def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        packed, mask = pack([x, y], return_mask=True)
        return (packed.pow(2) * mask).sum()

    jr = jacrev(fn, argnums=(0, 1))(a, b)
    jf = jacfwd(fn, argnums=(0, 1))(a, b)
    torch.testing.assert_close(jr[0], 2.0 * a)
    torch.testing.assert_close(jr[1], 2.0 * b)
    torch.testing.assert_close(jf[0], jr[0])
    torch.testing.assert_close(jf[1], jr[1])

    # Batched via vmap, including non-zero axis
    ab = torch.stack([a, 2.0 * a])
    bb = torch.stack([b, 3.0 * b])
    vmapped = vmap(lambda x, y: pack([x, y], axis=-1))(ab, bb)
    looped = torch.stack([pack([x, y], axis=-1) for x, y in zip(ab, bb)])
    torch.testing.assert_close(vmapped, looped)


def test_pack_under_compile() -> None:
    """`pack` traces cleanly under `torch.compile(fullgraph=True)`."""
    from tad_mctc.tools.compile import is_compile_supported

    if not is_compile_supported():
        pytest.skip("torch.compile not supported")

    from ..utils import compile_fullgraph

    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.tensor([1.0, 2.0], **dd)
    b = torch.tensor([3.0, 4.0, 5.0], **dd)

    def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return pack([x, y], value=-1.0)

    torch._dynamo.reset()  # pylint: disable=protected-access
    out = compile_fullgraph(fn)(a, b)
    torch.testing.assert_close(out, fn(a, b))


@pytest.mark.parametrize("axis", [-3, -2, -1, 0, 1, 2])
def test_pack_axis_parity_across_modes(axis: int) -> None:
    """Negative and positive axes match across no-grad, grad, and `vmap`."""
    from torch.func import vmap

    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], **dd)
    b = torch.arange(1.0, 10.0, **dd).reshape(3, 3)

    expected_dim = axis + 3 if axis < 0 else axis
    expected_shape = [3, 3]
    expected_shape.insert(expected_dim, 2)

    p_eager, m_eager = pack([a, b], axis=axis, return_mask=True)
    p_grad, m_grad = pack(
        [a.clone().requires_grad_(True), b], axis=axis, return_mask=True
    )

    assert list(p_eager.shape) == expected_shape
    assert list(m_eager.shape) == expected_shape
    assert torch.equal(p_eager, p_grad.detach())
    assert torch.equal(m_eager, m_grad)

    def pack_pair(
        x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return pack([x, y], axis=axis, return_mask=True)

    ab = torch.stack([a, 2.0 * a])
    bb = torch.stack([b, 3.0 * b])
    p_vmap, m_vmap = vmap(pack_pair)(ab, bb)
    looped = [pack_pair(x, y) for x, y in zip(ab, bb)]
    assert torch.equal(p_vmap, torch.stack([item[0] for item in looped]))
    assert torch.equal(m_vmap, torch.stack([item[1] for item in looped]))


def test_pack_rejects_out_of_range_axis_and_undersized_target() -> None:
    """Reject out-of-range axes and target sizes smaller than any input in both
    eager and grad/transform paths."""
    from torch.func import jacrev

    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.tensor([1.0, 2.0, 3.0], **dd)
    b = torch.tensor([4.0, 5.0], **dd)
    ag = a.clone().requires_grad_(True)

    for bad_axis in (-3, 2):
        with pytest.raises(IndexError, match="Dimension out of range"):
            pack([a, b], axis=bad_axis)
        with pytest.raises(IndexError, match="Dimension out of range"):
            pack([ag, b], axis=bad_axis)

    for bad_size in ([2], [3, 3]):
        with pytest.raises(RuntimeError):
            pack([a, b], size=bad_size)
        with pytest.raises(RuntimeError):
            pack([ag, b], size=bad_size)

    def pack_undersized(x: torch.Tensor) -> torch.Tensor:
        return pack([x, b], size=[2]).sum()

    with pytest.raises(RuntimeError, match="smaller than tensor shape"):
        jacrev(pack_undersized)(a)
