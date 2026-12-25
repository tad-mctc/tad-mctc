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
Conversion: PyTorch-specific Tools
==================================

This module contains PyTorch-specific conversion tools.
"""

from __future__ import annotations

from typing import Any

import torch

from ..typing import Tensor, get_default_device

__all__ = ["normalize_device", "str_to_device", "any_to_tensor"]


def normalize_device(device: torch.device | str | None) -> torch.device:
    """
    Convert any device input to :class:`torch.device`. Critically, this also
    sets the index for unindexed CUDA devices to
    :func:`torch.cuda.current_device`.

    Parameters
    ----------
    device : :class:`torch.device` | str | None
        Device specifier or ``None`` (resolved via
        :func:`~tad_mctc.typing.get_default_device`).

    Returns
    -------
    :class:`torch.device`
        Normalized PyTorch device.

    Raises
    ------
    KeyError
        Unknown device name is given or CUDA is requested without availability.
    """
    if device is None:
        dev = get_default_device()
    else:
        try:
            dev = torch.device(device)
        except RuntimeError as exc:
            raise KeyError(f"Unknown device '{device}' given.") from exc

    if dev.type == "cuda" and getattr(dev, "index", None) is None:
        if not torch.cuda.is_available():
            raise KeyError("No CUDA devices available.")
        return torch.device("cuda", index=torch.cuda.current_device())

    return dev


def str_to_device(s: str | None) -> torch.device:
    """
    Convert device name to :class:`torch.device`. Critically, this also sets
    the index for unindexed CUDA devices to :func:`torch.cuda.current_device`.

    Parameters
    ----------
    s : str | None
        Name of the device as string, or ``None`` for the default device.

    Returns
    -------
    torch.device
        Device as torch class.

    Raises
    ------
    KeyError
        Unknown device name is given or CUDA is requested without availability.
    """
    return normalize_device(s)


def any_to_tensor(
    x: Any,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Convert various types of inputs to a PyTorch tensor.

    The device and dtype of the tensor can be specified. If the input is
    already a tensor, it's converted to the specified device and dtype.

    Parameters
    ----------
    x : Any
        The input to convert. Can be of type Tensor, float, int, bool, or str,
        or a list containing float, int, or bool.
    device : :class:`torch.device` | None, optional
        The device on which to place the created tensor. If None, the default
        device is used.
    dtype : :class:`torch.dtype` | None, optional
        The desired data type for the tensor. If None, the default data type is
        used or inferred from the input.

    Returns
    -------
    Tensor
        A PyTorch tensor representation of the input.

    Raises
    ------
    ValueError
        If ``x`` is a string that cannot be converted to a float or if the list
        contains elements other than float, int, or bool.
    TypeError
        If ``x`` is of a type that cannot be converted to a tensor.

    Examples
    --------
    >>> import torch
    >>> from tad_mctc.convert import any_to_tensor
    >>> any_to_tensor(3.14)
    tensor(3.1400)

    >>> any_to_tensor(42, dtype=torch.float32)
    tensor(42.)

    >>> any_to_tensor(True)
    tensor(True)

    >>> any_to_tensor('2.718')
    tensor(2.7180)

    >>> any_to_tensor('not_a_number')
    Traceback (most recent call last):
        ...
    ValueError: Cannot convert string 'not_a_number' to float

    >>> any_to_tensor(["1", "2"])
    Traceback (most recent call last):
        ...
    ValueError: List must contain only float, int, or bool types.
    """
    if isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype)

    if isinstance(x, list):
        if all(isinstance(item, (float, int, bool)) for item in x):
            return torch.tensor(x, device=device, dtype=dtype)

        raise ValueError("List must contain only float, int, or bool types.")

    if isinstance(x, (float, int, bool)):
        return torch.tensor(x, device=device, dtype=dtype)

    if isinstance(x, str):
        try:
            return torch.tensor(float(x), device=device, dtype=dtype)
        except ValueError as e:
            raise ValueError(f"Cannot convert string '{x}' to float") from e

    raise TypeError(f"Tensor-incompatible type '{type(x)}' of variable {x}.")
