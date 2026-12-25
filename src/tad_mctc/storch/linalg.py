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
SafeOps: Linear Algebra
=======================

A collection of common mathematical functions.

This module contains a collection of batch-operable, back-propagatable
mathematical functions.

Taken from TBMaLT.
https://github.com/tbmalt/tbmalt/blob/main/tbmalt/common/maths/__init__.py
"""

from __future__ import annotations

from typing import Any, Literal

import torch

from ..autograd._function import CustomFunction, vmap_to_front
from ..autograd.checks import tracks_derivatives
from ..convert import symmetrize
from ..exceptions import DtypeError
from ..tools.compile import is_compiling
from ..typing import Callable, Tensor

__all__ = ["eighb", "inv_cholesky_factor", "matrix_function"]

# A module-level constant: Dynamo cannot read an attribute off an autograd
# `Function` class.
_KNOWN_METHODS = ("cond", "lorn", "none", None)


def estimate_minmax(amat: Tensor) -> tuple[Tensor, Tensor]:
    """
    Estimate maximum and minimum eigenvalue of a matrix using the Gershgorin
    circle theorem.

    Parameters
    ----------
    amat : Tensor
        A symmetric matrix for which the maximum and minimum eigenvalues are to be estimated.

    Returns
    -------
    tuple of Tensor
        A tuple containing two tensors. The first tensor represents the estimated
        minimum eigenvalue, and the second tensor represents the estimated maximum
        eigenvalue of the input matrix.

    Examples
    --------
    >>> amat = torch.tensor([
    ...     [[-1.1258, -0.1794,  0.1126],
    ...      [-0.1794,  0.5988,  0.1490],
    ...      [ 0.1126,  0.1490,  0.4681]],
    ...     [[-0.1577,  0.6080, -0.3301],
    ...      [ 0.6080,  1.5863,  0.9391],
    ...      [-0.3301,  0.9391,  1.2590]],
    ... ])
    >>> estimate_minmax(amat)
    (tensor([-1.4178, -1.0958]), tensor([0.9272, 3.1334]))
    >>> evals = torch.linalg.eigh(amat)[0]
    >>> evals.min(-1)[0], evals.max(-1)[0]
    (tensor([-1.1543, -0.5760]), tensor([0.7007, 2.4032]))

    Notes
    -----
    This function applies the Gershgorin circle theorem to estimate the
    minimum and maximum eigenvalues of a symmetric matrix. These estimates
    provide bounds but may not be exact eigenvalues.
    """
    center = amat.diagonal(dim1=-2, dim2=-1)
    radius = torch.sum(torch.abs(amat), dim=-1) - torch.abs(center)

    return (
        torch.min(center - radius, dim=-1)[0],
        torch.max(center + radius, dim=-1)[0],
    )


def _starts_level(w: Tensor, factor: Tensor | float, method: str) -> Tensor:
    """
    Whether each eigenvalue, except for the first, starts a new level.

    A level consists of eigenvalues that are connected by gaps within the
    broadening (``factor`` for "cond", the width ``sqrt(factor)`` for "lorn")
    or within the rounding error of the eigenvalues. For "none", every
    eigenvalue is a level of its own.

    Parameters
    ----------
    w : Tensor
        Eigenvalues in ascending order, shape ``(..., n)``.
    factor : Tensor | float
        Broadening factor, a scalar or of shape ``(..., 1, 1)``.
    method : str
        Broadening method ("cond", "lorn", or "none"), see :func:`eighb`.

    Returns
    -------
    Tensor
        Boolean mask of shape ``(..., n - 1)``.
    """
    gaps = torch.diff(w, dim=-1).unsqueeze(-1)
    if method == "none":
        return torch.ones_like(gaps, dtype=torch.bool).squeeze(-1)

    # A gap within the rounding error is arbitrary, and its inverse would
    # amplify the rounding error of the other factor. In practice, the error
    # stays below 8 eps times the Frobenius norm of the matrix, which is the
    # norm of its eigenvalues.
    norm = torch.linalg.vector_norm(w, dim=-1).unsqueeze(-1).unsqueeze(-1)
    noise = 32 * torch.finfo(w.dtype).eps * norm
    width = factor if method == "cond" else factor**0.5

    return ((gaps > noise) & (gaps > width)).squeeze(-1)


def _inverse_gaps(
    w: Tensor, factor: Tensor | float, method: str
) -> tuple[Tensor, Tensor]:
    """
    (Broadened) inverse gaps between the levels of :func:`_starts_level`.

    Built from whole-tensor operations only, so it is safe under
    ``torch.func.vmap``. The arguments are those of :func:`_starts_level`.

    Returns
    -------
    tuple[Tensor, Tensor]
        Two tensors of shape ``(..., n, n)`` without derivatives: the inverse
        of ``w_j - w_i``, which is zero within a level, and the mask of the
        pairs ``i != j`` within a level.
    """
    w = w.detach()
    if isinstance(factor, Tensor):
        factor = factor.detach()

    diag = torch.eye(w.shape[-1], dtype=torch.bool, device=w.device)

    # number of the level of each eigenvalue (cut for matrices of size zero)
    level = _starts_level(w, factor, method).cumsum(-1)
    level = torch.nn.functional.pad(level, (1, 0))[..., : w.shape[-1]]
    same = level.unsqueeze(-2) == level.unsqueeze(-1)

    # no `1/0` within a level
    gaps = torch.where(same, 1.0, w.unsqueeze(-2) - w.unsqueeze(-1))
    inverse = gaps / (gaps**2 + factor) if method == "lorn" else 1 / gaps

    return torch.where(same, 0.0, inverse), same & ~diag


class _LevelCoupling(CustomFunction):
    """
    Solve ``X H - H X = P`` for the elements of ``X`` between different levels.

    The matrix ``H = diag(w) + o`` couples only the members of a level: ``o``
    contains its off-diagonal elements, which are zero, but have derivatives.
    It is empty if every level has a single member. The solution is ``X = f * P``
    with the inverse gaps ``f`` of :func:`_inverse_gaps`. Its derivative solves
    the same equation,

    ``X' H - H X' = P' - (X H' - H' X)``,

    so derivatives of every order only contain gaps between different levels.
    """

    compile_name = "eighb"

    @staticmethod
    def forward(w: Tensor, o: Tensor, p: Tensor, f: Tensor) -> Tensor:
        return f * p

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Tensor) -> None:
        w, o, _, f = inputs
        ctx.set_materialize_grads(False)
        CustomFunction.save(ctx, w, o, output, f)

    @staticmethod
    def backward(ctx: Any, x_bar: Tensor | None) -> tuple[Tensor | None, ...]:
        if x_bar is None:
            return None, None, None, None

        # The operator is symmetric.
        w, o, x, f = CustomFunction.saved(ctx)
        p_bar = _LevelCoupling.apply(w, o, x_bar, f)
        if o.shape[-1] == 0:
            w_bar = (p_bar * x).sum(-1) - (p_bar * x).sum(-2)
            return w_bar, None, p_bar, None

        h_bar = p_bar @ x.mT - x.mT @ p_bar
        w_bar = torch.diagonal(h_bar, dim1=-2, dim2=-1)
        return w_bar, h_bar, p_bar, None

    @staticmethod
    def jvp(
        ctx: Any,
        w_dot: Tensor | None,
        o_dot: Tensor | None,
        p_dot: Tensor | None,
        f_dot: None,
    ) -> Tensor:
        del f_dot
        w, o, x, f = CustomFunction.saved(ctx)

        rhs = torch.zeros_like(x) if p_dot is None else p_dot
        if w_dot is not None:
            rhs = rhs - x * (w_dot.unsqueeze(-2) - w_dot.unsqueeze(-1))
        if o_dot is not None and o.shape[-1] > 0:
            rhs = rhs - (x @ o_dot - o_dot @ x)

        return _LevelCoupling.apply(w, o, rhs, f)

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], *args: Tensor
    ) -> tuple[Tensor, int]:
        size = info.batch_size
        args = tuple(vmap_to_front(x, d, size) for x, d in zip(args, in_dims))
        return _LevelCoupling.apply(*args), 0


class _SymEigBroad(CustomFunction):
    r"""
    Real symmetric eigen-decomposition with conditional or Lorentzian
    eigenvalue broadening in its backward and forward-mode derivatives.

    Besides the eigenvalues and eigenvectors, it returns the off-diagonal
    elements of :math:`U^T A U` within the levels of (nearly) degenerate
    eigenvalues, see :func:`_starts_level`. They are zero, but their derivatives
    contribute to the second and higher derivatives of the eigenvectors.
    Without such a level, this output is empty, except for compiled code, which
    does not know the eigenvalues.

    Notes
    -----
    The gradient is calculated as:

    .. math:: \bar{A} = U (\bar{\Lambda} + \operatorname{sym}(F \circ (U^T \bar{U}))) U^T

    where :math:`\bar{\Lambda}` is the diagonal matrix of eigenvalue gradients,
    :math:`\circ` is the Hadamard product, and :math:`F_{ij}` is the broadened
    inverse of :math:`\lambda_j - \lambda_i` for different levels and zero
    within a level. :meth:`jvp` uses the same :math:`F`, so forward and reverse
    mode agree.

    The derivative of an eigenvector therefore has no components in its own
    level, i.e., the vectors do not follow a splitting of the level. Instead,
    :math:`\Lambda` becomes block diagonal, and :class:`_LevelCoupling` contains
    its blocks. All derivatives are exact for functions of the eigenvectors that
    do not change if the vectors of a level are rotated among each other.

    References
    ----------
    .. [MS2019] Seeger, M., Hetzel, A., Dai, Z., & Meissner, E. Auto-
                Differentiating Linear Algebra. ArXiv:1710.08717 [Cs,
                Stat], Aug. 2019. arXiv.org, http://arxiv.org/abs/1710.08717.
    .. [LH2019] Liao, H.-J., Liu, J.-G., Wang, L., & Xiang, T. (2019).
                Differentiable Programming Tensor Networks. Physical
                Review X, 9(3).
    .. [Lapack] www.netlib.org/lapack/lug/node54.html (Accessed 21/04/2023)
    """

    compile_name = "eighb"

    @staticmethod
    def forward(
        a: Tensor,
        method: str = "cond",
        factor: Tensor | float = 1e-12,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Compute eigen-values & vectors
        w, v = torch.linalg.eigh(a)

        if is_compiling() or not _starts_level(w, factor, method).all():
            return w, v, torch.zeros_like(v)
        return w, v, v.new_zeros((*w.shape[:-1], 0, 0))

    @staticmethod
    def series(
        order: int, a: Tensor, method: str, factor: Tensor | float
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Perturbation theory for `A + dA` in the constant eigenbasis `U` of
        # `A`, where `dA` is tracked and zero.
        w, v = torch.linalg.eigh(a.detach())
        f, within = _inverse_gaps(w, factor, method)
        eye = torch.eye(w.shape[-1], dtype=w.dtype, device=w.device)
        block = within + eye
        delta = v.mT @ symmetrize(a - a.detach(), force=True) @ v

        # The columns of `U (1 + Z)` span the perturbed levels. `Z` only couples
        # different levels, and every step adds one order.
        z = torch.zeros_like(v)
        for _ in range(order):
            p = delta + delta @ z
            z = f * (p - z @ (block * p))

        # Orthonormalize the columns of each level with the binomial series of
        # `(1 + Y)^(-1/2)`, where `Y` is of second order.
        y = block * (z.mT @ z)
        norm = eye
        for k in range(order // 2, 0, -1):
            norm = eye + (0.5 / k - 1) * y @ norm
        u = (eye + z) @ norm

        h = u.mT @ (w.unsqueeze(-1) * u + delta @ u)
        return torch.diagonal(h, dim1=-2, dim2=-1), v @ u, within * h

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]
    ) -> None:
        _, method, factor = inputs

        # `None` instead of zeros for an output that is not used, which saves
        # the eigenvector term if only the eigenvalues are.
        ctx.set_materialize_grads(False)

        # Save tensors that will be needed in the backward and jvp passes, and
        # the selected broadening method.
        CustomFunction.save(ctx, *output, factor)
        ctx.bm = method

    @staticmethod
    def backward(
        ctx: Any,
        w_bar: Tensor | None,
        v_bar: Tensor | None,
        o_bar: Tensor | None,
    ) -> tuple[Tensor | None, None, None]:
        if w_bar is None and v_bar is None and o_bar is None:
            return None, None, None

        # Equation to variable legend
        #   w <- λ
        #   v <- U
        w, v, o, factor = CustomFunction.saved(ctx)

        # Construct the gradient following the equation in the doc-string.
        if v_bar is None and o_bar is None:
            # U diag(w_bar) U^T
            assert w_bar is not None
            a_bar = (v * w_bar.unsqueeze(-2)) @ v.mT
        else:
            f, within = _inverse_gaps(w, factor, ctx.bm)
            inner = torch.zeros_like(v)

            if v_bar is not None:
                inner = inner + _LevelCoupling.apply(w, o, v.mT @ v_bar, f)
            if o_bar is not None:
                inner = inner + torch.where(within, o_bar, 0.0)
            inner = symmetrize(inner, force=True)

            # Form the eigenvalue gradients into diagonal matrix
            if w_bar is not None:
                inner = inner + w_bar.diag_embed()

            a_bar = v @ inner @ v.mT

        # Return the gradient. PyTorch expects a gradient for each parameter
        # (method, factor) hence two extra Nones are returned
        return a_bar, None, None

    @staticmethod
    def jvp(
        ctx: Any,
        a_dot: Tensor | None,
        method_dot: None,
        factor_dot: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Forward-mode derivative using the same broadened ``F`` as ``backward``."""
        w, v, o, factor = CustomFunction.saved(ctx)
        if a_dot is None:
            # Only the broadening factor has a tangent, which is ignored.
            return torch.zeros_like(w), torch.zeros_like(v), torch.zeros_like(o)

        # With P = U^T sym(dA) U, the tangents are dw = diag(P) and
        # dU = U (F o P). As in the backward pass, the input tangent is
        # symmetrized first.
        f, within = _inverse_gaps(w, factor, ctx.bm)
        p = v.mT @ symmetrize(a_dot, force=True) @ v
        w_dot = torch.diagonal(p, dim1=-2, dim2=-1)
        v_dot = v @ _LevelCoupling.apply(w, o, p, f)

        if o.shape[-1] == 0:
            return w_dot, v_dot, torch.zeros_like(o)
        return w_dot, v_dot, torch.where(within, p, 0.0)

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        a: Tensor,
        method: str,
        factor: Tensor | float,
    ) -> tuple[tuple[Tensor, ...], tuple[int, ...]]:
        a = vmap_to_front(a, in_dims[0], info.batch_size)

        if in_dims[2] is not None:
            # One factor for each of the mapped matrices, which may themselves
            # have batch dimensions.
            assert isinstance(factor, Tensor)
            factor = factor.movedim(in_dims[2], 0)
            singletons = (1,) * (a.ndim - factor.ndim)
            factor = factor.reshape(-1, *singletons, *factor.shape[1:])

        return _SymEigBroad.apply(a, method, factor), (0, 0, 0)


def _eig_sort_out(w: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """
    Move ghost eigenvalues/vectors to the end of the array.

    This function addresses the issue of ghost eigenvalues/vectors that emerge
    from performing eigen-decomposition on zero-padded packed tensors. Ghosts
    are relocated to the end of the arrays for easy removal.

    Parameters
    ----------
    w : Tensor
        The eigenvalues.
    v : Tensor
        The eigenvectors.

    Returns
    -------
    Tensor
        The modified eigenvalues with ghosts moved to the end.
    Tensor
        The modified eigenvectors with ghosts moved to the end.

    Notes
    -----
    Ghost eigenvalues/vectors typically emerge when eigen-decomposition is
    performed on matrices that have been zero-padded. These can interfere with
    downstream processes. This function separates them by moving them to the
    end of the tensor, facilitating their removal if desired.
    """
    # A ghost mode has eigenvalue 0 and a one-hot eigenvector column (entries
    # in {0, 1} with at most a single 1 along the vector axis).
    is_one = v == 1
    mask = (
        (w == 0) & ((v == 0) | is_one).all(dim=-2) & (is_one.sum(dim=-2) <= 1)
    )

    # Stable sort moves masked (1) entries after unmasked (0) entries across
    # arbitrary batch shapes without data-dependent `torch.where` indexing,
    # keeping `vmap` and `torch.compile(fullgraph=True)` compatible.
    order = torch.argsort(mask.to(torch.int8), dim=-1, stable=True)

    # Fix the order of the eigen values and eigen vectors.
    w = w.gather(-1, order)
    v = v.gather(-1, order.unsqueeze(-2).expand_as(v))

    return w, v


def _trailing_zero_mask(mat: Tensor) -> Tensor:
    """
    Boolean mask of contiguous trailing all-zero rows and columns.

    Only a contiguous suffix of all-zero rows/columns can come from
    :func:`tad_mctc.batch.pack` zero-padding. Interior exact-zero rows and
    columns (e.g. decoupled coordinates of a linear molecule) stay ``False``
    so they are solved directly as genuine zero eigenvalues.
    """
    is_zero = torch.eq(mat, 0)
    zero_rc = torch.all(is_zero, dim=-1) & torch.all(is_zero, dim=-2)
    nonzero_from_right = (~zero_rc).to(torch.int64).flip(-1).cumsum(dim=-1)
    return nonzero_from_right.flip(-1) == 0


def _aux_shift(mat: Tensor) -> Tensor:
    """
    Auxiliary diagonal value strictly above every eigenvalue of ``mat``.

    Adds a positive margin above the Gershgorin upper bound so shifted
    zero-padding modes never collide with the real spectrum (avoiding
    degenerate eigenvector mixing at the largest eigenvalue). Detached so
    gradients do not flow through the arbitrary shift value.
    """
    # A matrix of size zero has no eigenvalues (and no Gershgorin bound).
    if mat.shape[-1] == 0:
        return mat.new_zeros((*mat.shape[:-2], 1))

    gmax = estimate_minmax(mat)[-1].detach()
    margin = torch.clamp(gmax.abs(), min=1.0)
    return (gmax + margin).unsqueeze(-1)


def inv_cholesky_factor(b: Tensor, is_posdef: bool = False) -> Tensor:
    """
    Inverse of the lower Cholesky factor of a positive definite matrix.

    The result can be passed to :func:`eighb` as `l_inv` to solve several
    generalised eigenvalue problems sharing the same metric `b`.

    Parameters
    ----------
    b : Tensor
        Real symmetric positive definite matrix (or batch thereof).
    is_posdef : bool, optional
        If True, `b` is assumed to be positive definite already. Otherwise,
        the diagonals of zero-padded rows/columns are set to 1, as done in
        :func:`eighb`. [DEFAULT=False]

    Returns
    -------
    Tensor
        Lower triangular :math:`L^{-1}` with :math:`B = LL^T`.

    Note
    ----
    The inverse is computed via a triangular solve. LU-based routines
    (`torch.linalg.solve`, `torch.inverse`) must be avoided: on CPU with more
    than one thread, batched LU factorisation returns corrupt pivots or
    deadlocks (pytorch/pytorch#142815).
    """
    if is_posdef is False:
        # Set the diagonals of zero-padded rows/columns to 1
        mask = _trailing_zero_mask(b)
        b = b + torch.diag_embed(mask.type(b.dtype))

    l = torch.linalg.cholesky(b)

    identity = torch.zeros_like(l)
    identity.diagonal(dim1=-2, dim2=-1)[:] = 1
    return torch.linalg.solve_triangular(l, identity, upper=False)


def eighb(
    a: Tensor,
    b: Tensor | None = None,
    scheme: Literal["chol", "lowd"] = "chol",
    broadening_method: Literal["cond", "lorn", "none"] | None = "cond",
    factor: Tensor | float = 1e-12,
    sort_out: bool = True,
    aux: bool = True,
    is_posdef: bool = False,
    l_inv: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Solves general & standard eigen-problems, with optional broadening.

    Solves standard and generalised eigenvalue problems of the form Az = λBz
    for a real symmetric matrix `a` and can apply conditional or Lorentzian
    broadening to the eigenvalues during the backwards pass to increase
    gradient stability. Multiple matrices may be passed in batch major form,
    i.e. the first axis iterates over entries.

    The derivatives are the same inside of ``torch.compile``, for every nesting
    of transforms that PyTorch can compile. Only the errors that Lorentzian
    broadening introduces into second and higher derivatives differ.

    Parameters
    ----------
    a : Tensor
        Real symmetric matrix whose eigen-values/vectors will be computed.
    b : Tensor | None, optional
        Complementary positive definite real symmetric matrix for the
        generalised eigenvalue problem.
    scheme : {"chol", "lowd"}, optional
        Scheme to convert generalised eigenvalue problems to standard ones.
        Options are:

        - "chol": Cholesky factorisation. [DEFAULT='chol']
        - "lowd": Löwdin orthogonalisation.

        Has no effect on solving standard problems.
    broadening_method : {"cond", "lorn", "none"} | None, optional
        Broadening method to use. Options are:

        - "cond": conditional broadening. [DEFAULT='cond']
        - "lorn": Lorentzian broadening.
        - None or "none": no broadening, i.e., every eigenvalue is its own
          level. The derivatives of the eigenvectors are not finite for equal
          eigenvalues and inaccurate for almost equal ones, as for
          `torch.linalg.eigh`. For distinct eigenvalues, they are also right in
          reverse mode over forward mode, in contrast to `torch.linalg.eigh`,
          which returns NaN (PyTorch 2.7 to 2.14).
    factor : Tensor | float, optional
        The degree of broadening (broadening factor), either for all matrices
        or of shape ``(..., 1, 1)``. It also decides which eigenvalues are
        treated as degenerate. The default is too small for higher derivatives
        with nearly degenerate eigenvalues, see Notes. It has no derivatives.
        [Default=1E-12]
    sort_out : bool, optional
        If True, eigen-vector/value tensors are reordered so that
        any "ghost" entries are moved to the end. "Ghost" are values which
        emerge as a result of zero-padding. [DEFAULT=True]
    aux : bool, optional
        Shifts trailing zero-padded diagonal entries strictly above the
        Gershgorin upper bound of the matrix so padded modes stay separated
        from the real spectrum during differentiation. [DEFAULT=True]
    is_posdef : bool, optional
        If True, `b` is assumed to be positive definite already and the
        identity-padding of its zero-padded rows/columns is skipped.
        [DEFAULT=False]
    l_inv : Tensor | None, optional
        Precomputed inverse of the lower Cholesky factor of the metric
        (see :func:`inv_cholesky_factor`), used instead of `b` to solve the
        generalised eigenvalue problem with the Cholesky scheme. As the
        metric is often fixed while `a` changes (e.g. the overlap in an SCF),
        this avoids refactorising and reinverting it on every call. Mutually
        exclusive with `b`. With `aux`, zero-padding is detected from the
        orthogonalised matrix.

    Returns
    -------
    tuple[Tensor, Tensor]
        The eigenvalues, in ascending order, and the eigenvectors.

    Raises
    ------
    ValueError
        The broadening method or the scheme is unknown, both `b` and `l_inv` are
        given, or `l_inv` is used with another scheme than "chol".

    Notes
    -----
    Results from backward passes through eigen-decomposition operations
    tend to suffer from numerical stability issues when operating
    on systems with degenerate eigenvalues. Fortunately, the stability
    of such operations can be increased through the application of eigen
    value broadening. However, such methods will induce small errors in
    the returned gradients as they effectively mutate the eigen-values
    in the backwards pass. Thus, it is important to be aware that while
    increasing the extent of broadening will help to improve stability
    it will also increase the error in the gradients.

    Two different broadening methods have been implemented within this
    class. Conditional broadening as described by Seeger [MS2019]_, and
    Lorentzian as detailed by Liao [LH2019]_. During the forward pass the
    `torch.linalg.eigh` function is used to calculate both the eigenvectors &
    the eigenvalues (U & :math:`\lambda` respectively). The gradient
    is then calculated following:

    .. math:: \bar{A} = U (\bar{\Lambda} + sym(F \circ (U^t \bar{U}))) U^T

    Where bar indicates a value's gradient, passed in from the previous
    layer, :math:`\Lambda` is the diagonal matrix associated with the
    :math:`\bar{\lambda}` values, :math:`\circ`  is the so called Hadamard
    product, :math:`sym` is the symmetrisation operator and F is:

    .. math:: F_{i, j} = \frac{1}{h(\lambda_j - \lambda_i)}

    for eigenvalues of different levels and zero within a level. A level
    consists of all eigenvalues that are connected by gaps up to a certain
    width (or up to the rounding error). For conditional broadening, this width
    is :math:`\epsilon` (`factor`) and h is:

    .. math:: h(t) = t

    For Lorentzian broadening, the width is :math:`\sqrt{\epsilon}` and h is:

    .. math:: h(t) = \frac{t^2 + \epsilon}{t}

    The advantage of conditional broadening is that it is only applied
    when needed, thus the errors induced in the gradients will be
    restricted to systems whose gradients would be nan's otherwise. The
    Lorentzian method, on the other hand, will apply broadening to all
    systems, irrespective of whether or not it is necessary. Note that if
    the h function is a unity operator then this is identical to a
    standard backwards pass through an eigen-solver.

    The eigenvectors of a level only span the correct space, i.e., their
    derivatives do not contain a rotation within the level. With conditional
    broadening, this is exact to every order for functions that treat the
    vectors of a level alike, regardless of the gaps in it.

    Between different levels, the rounding error of the k-th derivative grows
    with the inverse k-th power of the gap. In double precision and with the
    default method and `factor`, second derivatives have no correct digits for
    gaps of 1e-12 to 1e-8 and about four for a gap of 1e-6, and third
    derivatives about five for a gap of 1e-4. Such gaps are common, e.g., if the
    coordinates of a symmetric molecule are rounded. If the function treats
    these eigenvectors alike, a larger `factor` (e.g. 1e-6) restores the full
    accuracy with conditional broadening. It must stay below every gap that the
    function distinguishes, e.g. the one between the occupied and the empty
    orbitals.

    Mathematical discussions regarding the Cholesky decomposition are
    made with reference to the "Generalized Symmetric Definite
    Eigenproblems" chapter of Lapack. [Lapack]_

    When operating in batch mode the zero valued padding columns and rows
    will result in the generation of "ghost" eigen-values/vectors. These
    are mostly harmless, but make it more difficult to extract the actual
    eigen-values/vectors. This function will move the "ghost" entities to
    the ends of their respective lists, making it easy to clip them out.

    Warnings
    --------
    If operating upon zero-padded packed tensors then degenerate and zero
    valued eigen values will be encountered. This will **always** cause an
    error during the backwards pass unless broadening is enacted.

    As `torch.linalg.eigh` sorts its results prior to returning them, it is
    likely that any "ghost" eigen-values/vectors, which result from zero-
    padded packing, will be located in the middle of the returned arrays.
    This makes down-stream processing more challenging. Thus, the sort_out
    option is enabled by default. This results in the "ghost" values being
    moved to the end. **However**, this method identifies any entry with a
    zero-valued eigenvalue and an eigenvector which can be interpreted as
    a column of an identity matrix as a ghost.

    With degenerate eigenvalues, only functions that do not depend on the
    choice of the eigenvectors of a degenerate level have derivatives. These are
    right, to every order, if the weight of these eigenvectors and eigenvalues
    is the same for the whole level and does not depend on the eigenvalue (e.g.
    the density matrix of filled levels and the sum of their eigenvalues).
    **Otherwise, they are finite, but wrong**: the first derivatives of the
    density matrix of a partly filled level (Fermi smearing) and of the
    energy-weighted density matrix, and the second derivatives of a sum over a
    nonlinear function of the eigenvalues. The derivative of the weight cannot
    be recovered from the eigenvalues and eigenvectors. Use
    :func:`matrix_function` for these cases. Without smearing, the
    energy-weighted density matrix also follows from the density matrix (as
    :math:`PFP/2`).

    References
    ----------
    .. [MS2019] Seeger, M., Hetzel, A., Dai, Z., & Meissner, E. Auto-
                Differentiating Linear Algebra. ArXiv:1710.08717 [Cs,
                Stat], Aug. 2019. arXiv.org,
                http://arxiv.org/abs/1710.08717.
    .. [LH2019] Liao, H.-J., Liu, J.-G., Wang, L., & Xiang, T. (2019).
                Differentiable Programming Tensor Networks. Physical
                Review X, 9(3).
    .. [Lapack] www.netlib.org/lapack/lug/node54.html (Accessed 21/04/2023)
    """
    mask = None  # satisfy type checker
    v: Tensor
    w: Tensor

    # Validated here, not inside the autograd `Function`.
    if broadening_method not in _KNOWN_METHODS:
        raise ValueError(
            f"Unknown broadening method '{broadening_method}' selected."
        )

    def solve(mat: Tensor) -> tuple[Tensor, Tensor]:
        # The derivatives below are only those of real matrices.
        if mat.is_complex():
            return torch.linalg.eigh(mat)

        method = "none" if broadening_method is None else broadening_method
        return _SymEigBroad.apply(mat, method, factor)[:2]

    if l_inv is not None:
        if b is not None:
            raise ValueError("Pass either `b` or `l_inv`, not both.")
        if scheme != "chol":
            raise ValueError("`l_inv` is only supported by the 'chol' scheme.")

    if b is None and l_inv is None:  # For standard eigenvalue problem
        if aux:
            # Shift trailing zero-padding strictly above the real spectrum
            mask = _trailing_zero_mask(a)
            a = a + torch.diag_embed(_aux_shift(a) * mask)

        w, v = solve(a)  # Call the required eigen-solver

    else:  # Otherwise it will be a general eigenvalue problem
        # Cholesky decomposition can only act on positive definite matrices;
        # which is problematic for zero-padded tensors. Similar issues are
        # encountered in the Löwdin scheme. To ensure positive definiteness
        # the diagonals of padding columns/rows are therefore set to 1.

        if b is not None and is_posdef is False:
            # Mask contiguous trailing zero-padded rows/columns of `b`
            mask = _trailing_zero_mask(b)

            # Set the diagonals at these locations to 1
            b = b + torch.diag_embed(mask.type(b.dtype))

        # Any matrix X with X B X^{T} = 1 reduces the problem to a standard one,
        # and the eigenvalues and eigenvectors do not depend on this choice.
        if l_inv is not None:
            x = l_inv
        elif scheme == "chol":
            # Inverse of the Cholesky factor L of B (B = LL^{T}); B is already
            # identity-padded here
            assert b is not None
            x = inv_cholesky_factor(b, is_posdef=True)
        elif scheme == "lowd":
            # Symmetric orthogonalisation B^{-1/2} = V b^{-1/2} V^{T}. It is
            # kept constant, since the weights b^{-1/2} have no derivatives for
            # degenerate eigenvalues of B (see the warning above). Instead, the
            # Cholesky factor of B^{-1/2} B B^{-1/2}, i.e. of the identity,
            # contains the derivatives.
            assert b is not None
            w, v = torch.linalg.eigh(b.detach())
            b_so = (v * w.unsqueeze(-2) ** -0.5) @ v.mT
            x = inv_cholesky_factor(b_so @ b @ b_so, is_posdef=True) @ b_so
        else:  # If an unknown scheme was specified
            raise ValueError("Unknown scheme selected.")

        # To obtain C, perform the reduction operation C = XAX^{T}, i.e.
        # C = L^{-1}AL^{-T} in the Cholesky scheme
        c = x @ a @ x.mT

        if aux:
            if mask is None:
                mask = _trailing_zero_mask(c)

            # Shift trailing zero-padding strictly above the real spectrum
            c = c + torch.diag_embed(_aux_shift(c) * mask)

        # The eigenvalues of Az = λBz are the same as Cy = λy; hence:
        w, y = solve(c)

        # Eigenvectors, however, are not, so they must be recovered: z = X^{T}y
        v = x.mT @ y

    # If sort_out is enabled, nullify the "ghost" eigen-values
    if sort_out:
        if aux and mask is not None:
            w = torch.where(
                ~mask,
                w,
                torch.tensor(0, device=w.device, dtype=w.dtype),
            )
        else:
            w, v = _eig_sort_out(w, v)

    # Return the eigenvalues and eigenvectors
    return w, v


def _elementwise_derivative(
    fn: Callable[[Tensor], Tensor],
) -> Callable[[Tensor], Tensor]:
    """Derivative of an elementwise function."""

    def total(x: Tensor) -> Tensor:
        return fn(x).sum()

    return torch.func.grad(total)


def matrix_function(
    a: Tensor,
    fn: Callable[[Tensor], Tensor],
    factor: Tensor | float = 1e-6,
    order: int = 5,
) -> Tensor:
    r"""
    Function of a real symmetric matrix, :math:`f(A) = V f(\Lambda) V^T`.

    Use it instead of the eigenvalues and eigenvectors of :func:`eighb` if the
    weight of an eigenvector depends on its eigenvalue, e.g. for a density
    matrix with Fermi smearing (or its trace for a sum over the eigenvalues).
    With degenerate eigenvalues, such an expression in terms of ``eighb`` has
    wrong derivatives, since the derivative of ``fn`` is lost there.

    Parameters
    ----------
    a : Tensor
        Real symmetric matrix of shape ``(..., n, n)``.
    fn : Callable[[Tensor], Tensor]
        Elementwise, differentiable function of the eigenvalues, which are a
        tensor of shape ``(..., n)``. Further variables (e.g. the chemical
        potential) can be captured from outside and are differentiated, too.
        They must not be calculated from the eigenvalues within ``fn``. With
        degenerate levels and in compiled code, the derivatives of ``fn`` up to
        ``order`` must be finite (e.g., use ``torch.sigmoid`` for the Fermi
        function, as the exponential function overflows).
    factor : Tensor | float, optional
        Eigenvalues that are connected by gaps up to this value form one level.
        Within a level, the derivatives are those of the Taylor series of ``fn``
        around the mean eigenvalue, so a level must be narrow compared to the
        scale on which ``fn`` varies (e.g. the thermal energy for the Fermi
        function). Between levels, the rounding error of the k-th derivative
        grows with the inverse k-th power of the gap. For higher derivatives,
        0.1 to 1 % of the scale is therefore the best choice. Defaults to
        ``1e-6``, which is safe for scales above ``1e-5``.
    order : int, optional
        Order of the Taylor series, i.e., the highest order of the derivatives
        that are exact for degenerate eigenvalues. For a level of finite width,
        the error of the k-th derivative is of the order ``order + 1 - k`` in the
        width. In eager mode, derivatives of every order are exact if no matrix
        of the batch has a level of several eigenvalues. Defaults to 5.

    Returns
    -------
    Tensor
        Symmetric matrix of shape ``(..., n, n)``. For zero-padded matrices, the
        diagonal of the padding is ``fn(0)``.

    Raises
    ------
    DtypeError
        The matrix is complex.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch import matrix_function
    >>> a = torch.eye(2, dtype=torch.double, requires_grad=True)
    >>> b = matrix_function(a, torch.exp)
    >>> (grad,) = torch.autograd.grad(b[0, 1], a)
    >>> torch.allclose(grad, 0.5 * torch.e * (1 - torch.eye(2).double()))
    True
    """
    if a.is_complex():
        raise DtypeError("Only functions of real matrices are supported.")

    w, v, o = _SymEigBroad.apply(a, "cond", factor)
    if o.shape[-1] == 0 or not tracks_derivatives(a):
        return (v * fn(w).unsqueeze(-2)) @ v.mT

    # `V^T A V` is block diagonal, with a block for every level. The deviation
    # `d` of a block from the mean of its eigenvalues is small, so its power k
    # mainly contributes to derivatives from the order k on.
    _, within = _inverse_gaps(w, factor, "cond")
    block = within + torch.eye(w.shape[-1], dtype=w.dtype, device=w.device)
    mean = (block @ w.detach().unsqueeze(-1)).squeeze(-1) / block.sum(-1)
    d = torch.diag_embed(w - mean) + o

    # Taylor series f(c) + d (f'(c) + d/2 (f''(c) + d/3 (...)))
    derivatives = [fn]
    for _ in range(order):
        derivatives.append(_elementwise_derivative(derivatives[-1]))

    result = torch.diag_embed(derivatives[order](mean))
    for k in range(order, 0, -1):
        result = torch.diag_embed(derivatives[k - 1](mean)) + d @ result / k

    # Only the derivatives come from the series.
    value = torch.diag_embed(fn(w).detach())
    return v @ (value + (result - result.detach())) @ v.mT
