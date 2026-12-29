"""Wannier localization, gauge-invariant spread, stencils, and SMV disentanglement.

Public facade over the acyclic :mod:`qten.wannier` subpackage:
- :mod:`qten.wannier.stencil`: finite-difference reciprocal stencils.
- :mod:`qten.wannier.spread`: gauge-invariant spread and hopping moments.
- :mod:`qten.wannier.localization`: Riemannian L-BFGS Marzari-Vanderbilt localization.
- :mod:`qten.wannier.disentangle`: hard-subspace SMV and Grassmann disentanglement.
- :mod:`qten.wannier.symmetric`: symmetry-preserving magnetic SMV disentanglement.
"""

from __future__ import annotations

from typing import Any

from . import localization as _localization
from .disentangle import (
    DisentangleResult as DisentangleResult,
    DisentangleStep as DisentangleStep,
    SnapshotMode as SnapshotMode,
    StopReason as StopReason,
    disentangle_subspace as disentangle_subspace,
)
from .localization import (
    _COVARIANT_TOL as _COVARIANT_TOL,
    _DEFAULT_ITERS as _DEFAULT_ITERS,
    _GRAD_TOL as _GRAD_TOL,
    _LBFGS_MEMORY as _LBFGS_MEMORY,
    _RELATIVE_DROP as _RELATIVE_DROP,
    _STALL_STEPS as _STALL_STEPS,
    ExtraMoment as ExtraMoment,
    LocalizationOptions as LocalizationOptions,
    LocalizationStep as LocalizationStep,
    _armijo as _armijo,
    _coefficient_momenta as _coefficient_momenta,
    _convergence_decision as _convergence_decision,
    _covariant_residual as _covariant_residual,
    _curvature_accepted as _curvature_accepted,
    _descent_direction as _descent_direction,
    _gauge_mesh as _gauge_mesh,
    _lbfgs_direction as _lbfgs_direction,
    _remember_curvature as _remember_curvature,
    _stencil_inverse as _stencil_inverse,
    _trial_rejected as _trial_rejected,
    algebra_inner as algebra_inner,
    line_search_step as line_search_step,
    mesh_preconditioner as mesh_preconditioner,
    minimize_spread as minimize_spread,
    optimize_gauge as optimize_gauge,
    optimize_magnetic_gauge as optimize_magnetic_gauge,
    subspace_sewing as subspace_sewing,
    symmetrize_algebra as symmetrize_algebra,
    symmetrize_magnetic_algebra as symmetrize_magnetic_algebra,
)
from .spread import (
    _FOURTH_Q_FLOOR as _FOURTH_Q_FLOOR,
    _apply_gauge as _apply_gauge,
    _mesh_laplacian as _mesh_laplacian,
    _num as _num,
    _on as _on,
    _orbital_positions as _orbital_positions,
    _positive_area as _positive_area,
    _scalar as _scalar,
    bond_phases as bond_phases,
    characteristic_area as characteristic_area,
    gauge_invariant_spread as gauge_invariant_spread,
    hopping_fourth_and_gradient as hopping_fourth_and_gradient,
    hopping_norm as hopping_norm,
    overlap_map as overlap_map,
    spread_and_gradient as spread_and_gradient,
)
from .stencil import (
    NeighborStencil as NeighborStencil,
    _mesh_index as _mesh_index,
    _neighbor_table as _neighbor_table,
    _space_mesh as _space_mesh,
    _validate_stencil_arrays as _validate_stencil_arrays,
    build_neighbor_stencil as build_neighbor_stencil,
    finite_difference_neighbors as finite_difference_neighbors,
    shortest_shell_neighbors as shortest_shell_neighbors,
)
from .symmetric import (
    SymmetricDisentangleResult as SymmetricDisentangleResult,
    disentangle_subspace_symmetric as disentangle_subspace_symmetric,
)

# Compatibility fallback for legacy research scripts that referenced linalg helpers
# through ``import qten.wannier as W`` when ``qten.wannier`` was a single flat file.
_LEGACY_LINALG_ATTRS = frozenset({"einsum", "eye", "from_numpy"})


def __getattr__(name: str) -> Any:
    if name in _LEGACY_LINALG_ATTRS:
        return getattr(_localization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DisentangleResult",
    "DisentangleStep",
    "ExtraMoment",
    "LocalizationOptions",
    "LocalizationStep",
    "NeighborStencil",
    "SnapshotMode",
    "StopReason",
    "SymmetricDisentangleResult",
    "algebra_inner",
    "bond_phases",
    "build_neighbor_stencil",
    "characteristic_area",
    "disentangle_subspace",
    "disentangle_subspace_symmetric",
    "finite_difference_neighbors",
    "gauge_invariant_spread",
    "hopping_fourth_and_gradient",
    "hopping_norm",
    "line_search_step",
    "mesh_preconditioner",
    "minimize_spread",
    "optimize_gauge",
    "optimize_magnetic_gauge",
    "overlap_map",
    "shortest_shell_neighbors",
    "spread_and_gradient",
    "subspace_sewing",
    "symmetrize_algebra",
    "symmetrize_magnetic_algebra",
]
