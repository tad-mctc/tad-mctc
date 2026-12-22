# This file is part of tad-mctc, modified from tbmalt/tbmalt.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
#
# Original file licensed under the LGPL-3.0 License by tbmalt/tbmalt.
# Modifications made by Grimme Group.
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
Batch Utility: Packing
======================

Pad a list of variable length tensors with zeros, or some other value, and
pack them into a single tensor.
"""

from __future__ import annotations

from typing import Literal, overload

import torch
import torch.nn.functional as F

from ..autograd.checks import in_transform
from ..exceptions import DeviceError, DtypeError
from ..typing import Size, Tensor, TensorOrTensors

__all__ = ["pack"]


@overload
def pack(
    tensors: TensorOrTensors,
    axis: int = 0,
    value: int | float = 0,
    size: Size | None = None,
    return_mask: Literal[False] = ...,
) -> Tensor: ...


@overload
def pack(
    tensors: TensorOrTensors,
    axis: int = 0,
    value: int | float = 0,
    size: Size | None = None,
    *,
    return_mask: Literal[True],
) -> tuple[Tensor, Tensor]: ...


def pack(
    tensors: TensorOrTensors,
    axis: int = 0,
    value: int | float = 0,
    size: Size | None = None,
    return_mask: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Pad a list of variable length tensors with zeros, or some other value, and
    pack them into a single tensor.

    Parameters
    ----------
    tensors : list[Tensor] | tuple[Tensor] | Tensor
        List of tensors to be packed, all with identical dtypes.
    axis : int, optional
        Axis along which tensors should be packed; ``0`` for the first axis,
        ``-1`` for the last axis, etc. This will be a new dimension. Defaults
        to ``0``.
    value : int | float, optional
        The value with which the tensor is to be padded. Defaults to ``0``.
    size : Size | None, optional
        Size of each dimension to which tensors should be padded. Defaults to
        ``None``, i.e., the largest size encountered along each dimension.
    return_mask : bool, optional
        If `True`, a mask identifying the padding values is returned.
        Defaults to `False`.

    Returns
    -------
    Tensor | tuple[Tensor, Tensor]
        Input tensors padded and packed into a single tensor. Optionally, the
        mask is also returned.

    Raises
    ------
    ValueError
        The sequence is empty, or the tensors differ in their number of
        dimensions.
    DeviceError
        The tensors live on different devices.
    DtypeError
        The tensors have different dtypes.
    RuntimeError
        ``size`` has the wrong number of dimensions or is smaller than one of
        the tensors.
    IndexError
        ``axis`` is out of range.

    Examples
    --------
    Multiple tensors can be packed into a single tensor like so:

    >>> import torch
    >>> from tad_mctc.batch import pack
    >>> a, b, c = torch.rand(2,2), torch.rand(3,3), torch.rand(4,4)
    >>> abc_packed_a = pack([a, b, c])
    >>> print(abc_packed_a.shape)
    torch.Size([3, 4, 4])
    >>> abc_packed_b = pack([a, b, c], axis=1)
    >>> print(abc_packed_b.shape)
    torch.Size([4, 3, 4])
    >>> abc_packed_c = pack([a, b, c], axis=-1)
    >>> print(abc_packed_c.shape)
    torch.Size([4, 4, 3])

    An optional mask identifying the padding values can also be returned:

    >>> packed, mask = pack(
    ...     [
    ...         torch.tensor([1.0]),
    ...         torch.tensor([2.0, 2.0]),
    ...         torch.tensor([3.0, 3.0, 3.0]),
    ...     ],
    ...     return_mask=True,
    ... )
    >>> print(packed)
    tensor([[1., 0., 0.],
            [2., 2., 0.],
            [3., 3., 3.]])
    >>> print(mask)
    tensor([[ True, False, False],
            [ True,  True, False],
            [ True,  True,  True]])
    """
    mask = None

    if isinstance(tensors, Tensor):
        if return_mask is True:
            return tensors, torch.ones_like(tensors, dtype=torch.bool)
        return tensors

    _count = len(tensors)
    if _count == 0:
        raise ValueError("Cannot pack an empty sequence of tensors.")

    _device = tensors[0].device
    _dtype = tensors[0].dtype
    _ndim = tensors[0].ndim

    for tensor in tensors[1:]:
        if tensor.device != _device:
            raise DeviceError(
                f"All tensors to pack must live on the same device; got "
                f"{_device} and {tensor.device}."
            )
        if tensor.dtype != _dtype:
            raise DtypeError(
                f"All tensors to pack must share one dtype; got "
                f"{_dtype} and {tensor.dtype}."
            )
        if tensor.ndim != _ndim:
            raise ValueError(
                f"All tensors to pack must have the same number of dimensions; "
                f"got {_ndim} and {tensor.ndim}."
            )

    # Identify the maximum size, if one was not specified.
    target_size = (
        [max(sizes) for sizes in zip(*(t.shape for t in tensors))]
        if size is None
        else list(size)
    )

    if size is not None:
        if len(target_size) != _ndim:
            raise RuntimeError(
                f"Target size {tuple(target_size)} must have {_ndim} "
                f"dimensions to match input tensors."
            )

        for source in tensors:
            for dim, (n, s) in enumerate(zip(target_size, source.shape)):
                if n < s:
                    raise RuntimeError(
                        f"Target size {tuple(target_size)} is smaller than "
                        f"tensor shape {tuple(source.shape)} along "
                        f"dimension {dim}."
                    )

    # Resolve any relative axes to their absolute equivalents to maintain
    # expected slicing behaviour when using the insert function.
    out_ndim = _ndim + 1
    norm_axis = out_ndim + axis if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= out_ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-out_ndim}, {out_ndim - 1}], but got {axis})."
        )

    # Transforms and autograd: pad each tensor and stack them, instead of
    # writing into a preallocated tensor in place.
    if in_transform() or any(t.requires_grad for t in tensors):
        padded_items: list[Tensor] = []
        for source in tensors:
            # `F.pad` takes (left, right) pairs, starting from the last
            # dimension; only the right side is padded.
            pad = [
                p
                for n, s in zip(reversed(target_size), reversed(source.shape))
                for p in (0, n - s)
            ]
            padded_items.append(
                F.pad(source, pad, value=value) if any(pad) else source
            )
        padded = torch.stack(padded_items, dim=norm_axis)

        if return_mask is False:
            return padded

        # Generate the mask, with the batch axis leading.
        mask = torch.full(
            (_count, *target_size), False, dtype=torch.bool, device=_device
        )
        for n, source in enumerate(tensors):
            mask_idx: tuple[int | slice, ...] = (
                n,
                *(slice(0, s) for s in source.shape),
            )
            mask[mask_idx] = True

        # "padded" is already stacked along "norm_axis"; only the mask must be
        # permuted.
        if norm_axis != 0:
            # Build a list of axes indices; but omit the axis on which the data
            # was concatenated (i.e. 0).
            order = list(range(1, mask.dim()))

            # Re-insert the concatenation axis as specified
            order.insert(norm_axis, 0)

            # Perform the permutation
            mask = mask.permute(order)

        return padded, mask

    # Tensor to pack into, filled with padding value
    padded = torch.full(
        (_count, *target_size), value, dtype=_dtype, device=_device
    )

    # Generate the mask if requested.
    if return_mask is True:
        mask = torch.full(
            (_count, *target_size), False, dtype=torch.bool, device=_device
        )

    # Loop over & pack "tensors" into "padded". A proxy index "n" must be used
    # for assignments rather than a slice to prevent in-place errors.
    for n, source in enumerate(tensors):
        # Slice operations not elegant but they are dimension agnostic & fast.
        idx: tuple[int | slice, ...] = (n, *(slice(0, s) for s in source.shape))
        padded[idx] = source

        # Update the mask if required.
        if return_mask is True and mask is not None:
            mask[idx] = True

    # If "axis" was anything other than 0, then "padded" must be permuted.
    if norm_axis != 0:
        # Build a list of axes indices; but omit the axis on which the data was
        # concatenated (i.e. 0).
        order = list(range(1, padded.dim()))

        # Re-insert the concatenation axis as specified
        order.insert(norm_axis, 0)

        # Perform the permutation
        padded = padded.permute(order)

        # Perform the permutation on the mask if present.
        if return_mask is True and mask is not None:
            mask = mask.permute(order)

    # Return the packed tensor, and the mask if requested.
    return (
        (padded, mask) if return_mask is True and mask is not None else padded
    )
