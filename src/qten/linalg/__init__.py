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
- [`spectral_projector`][qten.linalg.ops.spectral_projector]
  Hermitian spectral projector ``W diag(f(E)) W†`` in aligned symbolic dims.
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
    SLogDet as SLogDet,
    eig as eig,
    eigh as eigh,
    eigvalsh as eigvalsh,
    eigvals as eigvals,
    matrix_exp as matrix_exp,
    qr as qr,
    slogdet as slogdet,
    svd as svd,
    svdvals as svdvals,
)
from .ops import (
    concat_frames as concat_frames,
    diagonal_shift as diagonal_shift,
    hermitize as hermitize,
    identity_frame as identity_frame,
    isfinite as isfinite,
    matrix_norm as matrix_norm,
    orbital_basis_frame as orbital_basis_frame,
    project as project,
    projector_distance as projector_distance,
    select_spectral_subspace as select_spectral_subspace,
    solve as solve,
    spectral_projector as spectral_projector,
    subspace_overlap_svdvals as subspace_overlap_svdvals,
    trace as trace,
    traceless as traceless,
    verify_sector_decomposition as verify_sector_decomposition,
)
from .orthogonalize import (
    lowdin_join as lowdin_join,
    lowdin_orthonormalize as lowdin_orthonormalize,
)
from .schur import schur_complement as schur_complement
from .symmetry import (
    FrobeniusSchurType as FrobeniusSchurType,
    IsotypicBlock as IsotypicBlock,
    IsotypicDecomposition as IsotypicDecomposition,
    ManifoldOptResult as ManifoldOptResult,
    SymmetryAdaptedBasis as SymmetryAdaptedBasis,
    align_representation_basis as align_representation_basis,
    antiunitary_intertwiner as antiunitary_intertwiner,
    classify_frobenius_schur_structure as classify_frobenius_schur_structure,
    irrep_projector as irrep_projector,
    isotypic_decomposition as isotypic_decomposition,
    optimize_grassmann_symmetric as optimize_grassmann_symmetric,
    optimize_stiefel_symmetric as optimize_stiefel_symmetric,
    symmetry_adapted_basis as symmetry_adapted_basis,
    symmetry_preserving_complement as symmetry_preserving_complement,
    symmetry_preserving_polar as symmetry_preserving_polar,
    symmetry_preserving_qr as symmetry_preserving_qr,
    symmetry_preserving_svd as symmetry_preserving_svd,
    symmetrize_grassmann_tangent as symmetrize_grassmann_tangent,
    symmetrize_stiefel_tangent as symmetrize_stiefel_tangent,
    unitary_intertwiner as unitary_intertwiner,
)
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
