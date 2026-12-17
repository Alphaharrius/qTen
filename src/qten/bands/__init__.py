r"""
Band-structure helpers for momentum-resolved QTen tensors.

This module provides utilities for transforming, folding, unfolding, filling,
and selecting bands represented as [`Tensor`][qten.linalg.tensors.Tensor]
objects. The common convention is that a band tensor has dimensions
`(MomentumSpace, HilbertSpace, HilbertSpace)`: the
[`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] axis indexes
crystal momenta and the two
[`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] axes form the
Hamiltonian or operator matrix at each momentum.

Mathematical convention
-----------------------
A band tensor represents a family of matrices indexed by crystal momentum:
\(H : k \mapsto H(k)\), with
\(H(k)_{ab} = \langle a | H(k) | b \rangle\).

In code this is stored as a rank-3 [`Tensor`][qten.linalg.tensors.Tensor] with
dims `(K, B_left, B_right)`, where `K` is a
[`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] and the two
Hilbert-space axes provide the row and column basis labels for each matrix
block.

Geometry transformations act on both parts of this object:
\(k \mapsto k'\) and
\(H(k) \mapsto U(k)\,H(k)\,U(k)^\dagger\).

where the \(k\)-dependent change-of-basis matrix \(U(k)\) is assembled from
symbolic Hilbert-space relabeling and finite Fourier transforms.

Repository usage
----------------
The functions here sit between geometry, symbolic Hilbert-space labels, and
linear algebra. Geometry objects provide real and reciprocal lattice structure,
symbolic state spaces label tensor axes, and linear algebra routines diagonalize
the momentum-sector matrices when filling or selecting bands.
"""

from .filters import (
    ErfcShiftFilter as ErfcShiftFilter,
    FilterSpec as FilterSpec,
    Gevrey2Filter as Gevrey2Filter,
    OneSidedPowerFilter as OneSidedPowerFilter,
    erfc_shift as erfc_shift,
    filter_spec as filter_spec,
    gevrey2 as gevrey2,
    one_sided_gaussian as one_sided_gaussian,
    one_sided_p4 as one_sided_p4,
    spectral_filter as spectral_filter,
    spectral_weights as spectral_weights,
)
from .occupations import (
    assert_pure as assert_pure,
    bandcounts as bandcounts,
    bandfillings as bandfillings,
    bandselect as bandselect,
    nearest_bands as nearest_bands,
    von_neumann as von_neumann,
)
from .transform import (
    bandfold as bandfold,
    bandtransform as bandtransform,
    bandunfold as bandunfold,
    cartesian_scale as cartesian_scale,
    get_band_fold as get_band_fold,
    get_band_transform as get_band_transform,
)
from .sampling import (
    interpolate_path as interpolate_path,
    upsample as upsample,
)
from .projection import (
    proj_wannierization as proj_wannierization,
    svd_projection as svd_projection,
)
from .sampling import _restore_inverted_sublattice as _restore_inverted_sublattice
from .transform import _probe_affine as _probe_affine

__all__ = [
    "ErfcShiftFilter",
    "FilterSpec",
    "Gevrey2Filter",
    "OneSidedPowerFilter",
    "assert_pure",
    "bandcounts",
    "bandfillings",
    "bandfold",
    "bandselect",
    "bandtransform",
    "bandunfold",
    "cartesian_scale",
    "erfc_shift",
    "filter_spec",
    "get_band_fold",
    "get_band_transform",
    "gevrey2",
    "interpolate_path",
    "nearest_bands",
    "one_sided_gaussian",
    "one_sided_p4",
    "proj_wannierization",
    "spectral_filter",
    "spectral_weights",
    "svd_projection",
    "upsample",
    "von_neumann",
]
