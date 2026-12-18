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
Tools
-----

Collection of tools for:
- compile (introspection of the ``torch.compile`` tracing state)
- testing (`pytest` helpers; not imported here, since `pytest` is optional)
"""

from .compile import (
    compile_fullgraph,
    get_compile_backend,
    has_cxx_compiler,
    is_compile_supported,
    is_compiling,
    reject_forward_mode,
)

__all__ = [
    "compile_fullgraph",
    "get_compile_backend",
    "has_cxx_compiler",
    "is_compile_supported",
    "is_compiling",
    "reject_forward_mode",
]
