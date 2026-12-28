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
I/O Wrappers (internal)
=======================

Name and documentation of the functions that take a path, which
:func:`~tad_mctc.io.read.frompath.create_path_reader` and
:func:`~tad_mctc.io.write.topath.create_path_writer` create from functions
that take an open file.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any

__all__: list[str] = []


def describe_path_function(
    path_function: Callable[..., Any],
    fileobj_function: Callable[..., Any],
    entries: dict[str, str],
) -> None:
    """
    Name and document a function that takes a path like the one it wraps.

    :func:`functools.wraps` would also show the signature of the wrapped
    function, which takes other arguments.

    Parameters
    ----------
    path_function : Callable[..., Any]
        Function that takes a path; changed in place.
    fileobj_function : Callable[..., Any]
        Function that takes an open file, e.g. ``read_xyz_fileobj``. Without
        this suffix, its name becomes the name of ``path_function``.
    entries : dict[str, str]
        Text that replaces an entry in the ``Parameters`` section of the
        docstring, for each parameter that only ``fileobj_function`` has.
    """
    name = getattr(fileobj_function, "__name__", path_function.__name__)
    name = name.removesuffix("_fileobj")
    path_function.__name__ = path_function.__qualname__ = name
    path_function.__module__ = fileobj_function.__module__

    # The type itself instead of its name, which only the module of the
    # wrapped function can resolve.
    signature = inspect.signature(fileobj_function, eval_str=True)
    path_function.__annotations__["return"] = signature.return_annotation

    # An entry is a line with name and type, and its indented description.
    doc = inspect.getdoc(fileobj_function) or ""
    for parameter, entry in entries.items():
        doc = re.sub(
            rf"^{parameter} : .*(\n {{4}}.*)+", entry, doc, flags=re.MULTILINE
        )
    path_function.__doc__ = doc
