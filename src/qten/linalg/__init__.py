"""
Linear-algebra routines built on top of QTen tensors.

This package contains decomposition algorithms and tensor-aware numerical
helpers that operate on [`Tensor`][qten.linalg.tensors.Tensor] objects while
preserving symbolic dimension metadata.

Decompositions
--------------
- [`eig`][qten.linalg.decompose.eig]
  General eigendecomposition for square tensor-valued matrices.
- [`eigh`][qten.linalg.decompose.eigh]
  Hermitian eigendecomposition.
- [`eigvals`][qten.linalg.decompose.eigvals]
  General eigenvalues only.
- [`eigvalsh`][qten.linalg.decompose.eigvalsh]
  Hermitian eigenvalues only.
- [`qr`][qten.linalg.decompose.qr]
  QR factorization.
- [`lowdin_orthonormalize`][qten.linalg.orthogonalize.lowdin_orthonormalize]
  Symmetric orthonormalization of matrix columns.
- [`lowdin_join`][qten.linalg.orthogonalize.lowdin_join]
  Fast joint Lowdin orthonormalization for near-orthogonal block pairs.
- [`orthogonal_complement`][qten.linalg.complement.orthogonal_complement]
  Forward-only orthonormal basis for the complement of a column frame.
- [`schur_complement`][qten.linalg.schur.schur_complement]
  General block Schur complement via linear solves.
- [`solve`][qten.linalg.ops.solve]
  Batched linear system solver ``A X = B`` with dtype promotion.
- [`project`][qten.linalg.ops.project]
  Sandwiched operator projection ``L† H R``.
- [`hermitize`][qten.linalg.ops.hermitize]
  Hermitian symmetrization along the final two axes.
- [`diagonal_shift`][qten.linalg.ops.diagonal_shift]
  Scalar identity shift along the final two square axes.
- [`trace`][qten.linalg.ops.trace]
  Matrix trace over the final two square axes.
- [`traceless`][qten.linalg.ops.traceless]
  Trace-removed operator along the final two square axes.
- [`isfinite`][qten.linalg.ops.isfinite]
  Element-wise finiteness predicate preserving symbolic dims.
- [`svd`][qten.linalg.decompose.svd]
  Singular value decomposition.
- [`svdvals`][qten.linalg.decompose.svdvals]
  Singular values only.

Convenience re-exports
----------------------
- [`einsum`][qten.linalg.tensors.einsum]
  Tensor contraction helper re-exported from [`qten.linalg.tensors`][qten.linalg.tensors].
- [`norm`][qten.linalg.tensors.norm]
  Tensor norm helper re-exported from [`qten.linalg.tensors`][qten.linalg.tensors].

Related modules
---------------
- [`qten.linalg.tensors`][qten.linalg.tensors]
- [`qten.linalg.decompose`][qten.linalg.decompose]
"""

from .complement import orthogonal_complement as orthogonal_complement
from .decompose import (
    eig as eig,
    eigh as eigh,
    eigvalsh as eigvalsh,
    eigvals as eigvals,
    matrix_exp as matrix_exp,
    qr as qr,
    svd as svd,
    svdvals as svdvals,
)
from .ops import (
    diagonal_shift as diagonal_shift,
    hermitize as hermitize,
    isfinite as isfinite,
    project as project,
    solve as solve,
    trace as trace,
    traceless as traceless,
)
from .orthogonalize import (
    lowdin_join as lowdin_join,
    lowdin_orthonormalize as lowdin_orthonormalize,
)
from .schur import schur_complement as schur_complement
from .tensors import (
    atan2 as atan2,
    clamp as clamp,
    divide as divide,
    einsum as einsum,
    exp as exp,
    fftn as fftn,
    from_numpy as from_numpy,
    ifftn as ifftn,
    multiply as multiply,
    offset as offset,
    inference_mode as inference_mode,
    norm as norm,
    reshape as reshape,
    rsqrt as rsqrt,
    sqrt as sqrt,
    stack as stack,
    sum as sum,
    zeros_like as zeros_like,
)
