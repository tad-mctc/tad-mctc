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
Math: Norms
===========

Vector norm helpers.
"""

from __future__ import annotations

from ..typing import Tensor

__all__ = ["squared_norm"]


def squared_norm(vec: Tensor) -> Tensor:
    """
    Squared Euclidean norm along the trailing axis.

    For 3-vectors on the CPU, sums the three unbound components directly instead
    of calling ``(vec * vec).sum(-1)``: PyTorch's generic ``.sum(-1)`` reduction
    over a trailing axis of length 3 is 5-10x slower there and allocates an
    extra ``(..., 3)`` squared intermediate. On a GPU, the reduction is the
    faster one.

    Parameters
    ----------
    vec : Tensor
        Input vectors, shape ``(..., d)``.

    Returns
    -------
    Tensor
        Squared Euclidean norms ``sum_k vec[..., k] ** 2``, shape ``(...)``.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.math import squared_norm
    >>>
    >>> squared_norm(torch.tensor([[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]]))
    tensor([25.,  9.])
    """
    # Avoid PyTorch's generic length-3 `.sum(-1)` reduction on CPU and the
    # full `(..., 3)` squared temporary.
    if vec.shape[-1] == 3 and vec.device.type == "cpu":
        x, y, z = vec.unbind(-1)
        return x * x + y * y + z * z

    # Without the dtype, integers would be summed up as `int64`.
    return (vec * vec).sum(-1, dtype=vec.dtype)
