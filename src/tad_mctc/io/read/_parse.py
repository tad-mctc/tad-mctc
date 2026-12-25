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
I/O Read: Parser Primitives (internal)
======================================

Small parsing helpers shared across structure readers (element-symbol
resolution, unpaired electrons from a multiplicity, line reading with
format-specific EOF errors, and JSON loading and type predicates). Not part of
the public API.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from numbers import Real
from typing import IO, Any

from ...convert import symbol_to_number

__all__: list[str] = []


def parse_symbol(
    symbol: str,
    fileobj: IO[Any],
    error_cls: type[Exception],
    *,
    allow_atomic_number: bool = False,
) -> int:
    """
    Resolve an element symbol to an atomic number.

    Parameters
    ----------
    symbol : str
        Element symbol.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    error_cls : type[Exception]
        Exception raised for an unknown symbol.
    allow_atomic_number : bool, optional
        Also accept a positive integer, given as text. Defaults to ``False``.

    Returns
    -------
    int
        The atomic number.

    Raises
    ------
    error_cls
        The symbol cannot be resolved.
    """
    number = symbol_to_number(symbol)
    if number is not None:
        return number
    if allow_atomic_number:
        try:
            parsed = int(symbol)
        except ValueError:
            parsed = 0
        if parsed > 0:
            return parsed
    raise error_cls(
        f"Cannot map symbol {symbol!r} to an atomic number in '{fileobj}'."
    )


def unpaired_electrons(
    multiplicity: int, fileobj: IO[Any], error_cls: type[Exception]
) -> int:
    """
    Number of unpaired electrons of a spin multiplicity.

    Parameters
    ----------
    multiplicity : int
        Spin multiplicity, e.g. 1 for a singlet.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    error_cls : type[Exception]
        Exception raised for an impossible multiplicity.

    Returns
    -------
    int
        The number of unpaired electrons.

    Raises
    ------
    error_cls
        The multiplicity is smaller than one.
    """
    if multiplicity < 1:
        raise error_cls(
            f"Invalid spin multiplicity {multiplicity} in '{fileobj}': "
            "expected an integer >= 1."
        )

    return multiplicity - 1


def next_line(
    lines: Iterator[str],
    fileobj: IO[Any],
    context: str,
    error_cls: type[Exception],
    *,
    strip_newline: bool = False,
) -> str:
    """
    Pop the next line from ``lines``.

    Parameters
    ----------
    lines : Iterator[str]
        Remaining lines of the file.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    context : str
        What is being read, for the error message.
    error_cls : type[Exception]
        Exception raised at the end of the file.
    strip_newline : bool, optional
        Remove the trailing newline. Defaults to ``False``.

    Returns
    -------
    str
        The next line.

    Raises
    ------
    error_cls
        There is no line left.
    """
    try:
        line = next(lines)
    except StopIteration as e:
        raise error_cls(
            f"Unexpected end of file '{fileobj}' while reading {context}."
        ) from e
    return line.rstrip("\n") if strip_newline else line


def load_json(
    fileobj: IO[Any], error_cls: type[Exception] | None = None
) -> Any:
    """
    Load JSON from an open file.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.
    error_cls : type[Exception] | None, optional
        Exception that replaces a decoding error. Defaults to ``None``, which
        keeps the original one.

    Returns
    -------
    Any
        The parsed JSON value.

    Raises
    ------
    error_cls
        The file is not valid JSON.
    json.JSONDecodeError
        The file is not valid JSON and ``error_cls`` is ``None``.
    """
    try:
        return json.load(fileobj)
    except json.JSONDecodeError as e:
        if error_cls is not None:
            raise error_cls(f"Invalid JSON in '{fileobj}': {e}") from e
        raise


def is_json_number(value: Any) -> bool:
    """
    Whether ``value`` is a JSON number (``int`` or ``float``, not ``bool``).

    Parameters
    ----------
    value : Any
        Parsed JSON value.

    Returns
    -------
    bool
        ``True`` for a number.
    """
    return isinstance(value, Real) and not isinstance(value, bool)


def is_json_int(value: Any) -> bool:
    """
    Whether ``value`` is a JSON integer (``int``, not ``bool``).

    Parameters
    ----------
    value : Any
        Parsed JSON value.

    Returns
    -------
    bool
        ``True`` for an integer.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def json_charge_and_uhf(
    charge: Any,
    multiplicity: Any,
    fileobj: IO[Any],
    error_cls: type[Exception],
) -> tuple[float | None, int | None]:
    """
    Check the total charge and convert the spin multiplicity of a JSON file.

    Parameters
    ----------
    charge, multiplicity : Any
        Parsed JSON values, ``None`` for one that the file does not have.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    error_cls : type[Exception]
        Exception raised for an invalid value.

    Returns
    -------
    tuple[float | None, int | None]
        The charge and the number of unpaired electrons, ``None`` for one that
        the file does not have.

    Raises
    ------
    error_cls
        The charge is not a finite number, or the multiplicity is not a
        positive integer.
    """
    if charge is not None and not (
        is_json_number(charge) and math.isfinite(charge)
    ):
        raise error_cls(
            f"Invalid charge {charge!r} in '{fileobj}': expected a number."
        )

    if multiplicity is None:
        return charge, None

    # JSON does not distinguish 3 from 3.0.
    if not is_json_number(multiplicity) or not float(multiplicity).is_integer():
        raise error_cls(
            f"Invalid spin multiplicity {multiplicity!r} in '{fileobj}': "
            "expected an integer >= 1."
        )

    return charge, unpaired_electrons(int(multiplicity), fileobj, error_cls)
