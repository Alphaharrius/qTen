r"""
Convenience namespace for QTen operation helpers.

This module re-exports commonly used functional operations from geometry,
symbolic, band-structure, and point-group modules. It is intended as a compact
import surface for workflows that combine several parts of QTen without needing
to remember each helper's implementation module.

Geometry operations
-------------------
- [`nearest_sites()`][qten.geometries.ops.nearest_sites]
- [`region_tile()`][qten.geometries.ops.region_tile]
- [`region_centering()`][qten.geometries.ops.region_centering]
- [`center_of_region()`][qten.geometries.ops.center_of_region]
- [`interstitial_centers()`][qten.geometries.ops.interstitial_centers]
- [`get_strip_region_2d()`][qten.geometries.ops.get_strip_region_2d]

Fourier and band operations
---------------------------
- [`fourier_kernel()`][qten.geometries.fourier.fourier_kernel]
- [`fourier_transform()`][qten.geometries.fourier.fourier_transform]
- [`fourier_apply()`][qten.geometries.fourier.fourier_apply]
- [`fourier_sandwich()`][qten.geometries.fourier.fourier_sandwich]
- [`fourier_restrict_columns()`][qten.geometries.fourier.fourier_restrict_columns]
- [`real_space_operator()`][qten.geometries.fourier.real_space_operator]
- [`region_bloch_map()`][qten.geometries.fourier.region_bloch_map]
- [`region_transfer()`][qten.geometries.fourier.region_transfer]
- [`region_restrict()`][qten.geometries.fourier.region_restrict]
- [`interpolate_path()`][qten.bands.interpolate_path]
- [`upsample()`][qten.bands.upsample]
- [`svd_projection()`][qten.bands.svd_projection]

Symbolic operations
-------------------
- [`translate_opr()`][qten.symbolics.ops.translate_opr]
- [`rebase_opr()`][qten.symbolics.ops.rebase_opr]
- [`fractional_opr()`][qten.symbolics.ops.fractional_opr]
- [`region_hilbert()`][qten.symbolics.ops.region_hilbert]
- [`hilbert_opr_repr()`][qten.symbolics.ops.hilbert_opr_repr]
  One-to-one symbolic representation; it cannot express \(SU(2)\) spin mixing.

Point-group operations
----------------------
- [`hilbert_repr()`][qten.pointgroups.ops.hilbert_repr]
  Hilbert-space `D(g)`, including the \(SU(2)\) factor on a spinful space.
- [`irrep_content()`][qten.pointgroups.ops.irrep_content]
- [`little_group()`][qten.pointgroups.ops.little_group]
- [`axis_stabilizer()`][qten.pointgroups.ops.axis_stabilizer]
- [`little_group_irreps()`][qten.pointgroups.ops.little_group_irreps]
- [`space_group_character_tables()`][qten.pointgroups.ops.space_group_character_tables]
- [`space_group_irreps()`][qten.pointgroups.ops.space_group_irreps]
- [`ebr_decomposition()`][qten.pointgroups.ops.ebr_decomposition]
- [`ebr_lattice_decomposition()`][qten.pointgroups.ops.ebr_lattice_decomposition]
- [`ebr_indicator()`][qten.pointgroups.ops.ebr_indicator]
- [`inversion_indicators()`][qten.pointgroups.ops.inversion_indicators]
- [`joint_point_group_basis()`][qten.pointgroups.ops.joint_point_group_basis]
- [`point_group_column_symmetrize()`][qten.pointgroups.ops.point_group_column_symmetrize]
- [`point_group_operator_symmetrize()`][qten.pointgroups.ops.point_group_operator_symmetrize]
- [`joint_point_group_column_symmetrize()`][qten.pointgroups.ops.joint_point_group_column_symmetrize]
- [`get_direct_transform()`][qten.pointgroups.ops.get_direct_transform]

Gaussian kernel & Cayley/Pade unitary operations
------------------------------------------------
- [`GaussianKernel`][qten.gaussian.GaussianKernel]
- [`unitary_winding`][qten.gaussian.unitary_winding]
- [`factor_onsite_unitary`][qten.gaussian.factor_onsite_unitary]
- [`cayley_generator`][qten.gaussian.cayley_generator]
- [`cayley_unitary`][qten.gaussian.cayley_unitary]
- [`pade_unitary_roots`][qten.gaussian.pade_unitary_roots]
- [`bond_svd_to_kernel`][qten.gaussian.bond_svd_to_kernel]
- [`schur_complement`][qten.gaussian.schur_complement]
- [`compose_gaussian_kernels`][qten.gaussian.compose_gaussian_kernels]
- [`block_gaussian_kernel`][qten.gaussian.block_gaussian_kernel]
- [`gaussian_kernel_to_fock`][qten.gaussian.gaussian_kernel_to_fock]
- [`slater_fidelity`][qten.gaussian.slater_fidelity]

Notes
-----
The full behavioral contracts are documented on the original functions linked
above. This module does not wrap or alter the imported functions.
"""

from .geometries.fourier import (
    fourier_apply as fourier_apply,
    fourier_kernel as fourier_kernel,
    fourier_restrict_columns as fourier_restrict_columns,
    fourier_sandwich as fourier_sandwich,
    fourier_transform as fourier_transform,
    real_space_operator as real_space_operator,
    region_bloch_map as region_bloch_map,
    region_restrict as region_restrict,
    region_transfer as region_transfer,
)
from .geometries import (
    center_of_region as center_of_region,
    get_strip_region_2d as get_strip_region_2d,
    interstitial_centers as interstitial_centers,
    nearest_sites as nearest_sites,
    region_centering as region_centering,
    region_tile as region_tile,
)
from .symbolics import (
    fractional_opr as fractional_opr,
    region_hilbert as region_hilbert,
    hilbert_opr_repr as hilbert_opr_repr,
    rebase_opr as rebase_opr,
    translate_opr as translate_opr,
)
from .bands import (
    interpolate_path as interpolate_path,
    svd_projection as svd_projection,
    upsample as upsample,
)
from .pointgroups.ops import (
    axis_stabilizer as axis_stabilizer,
    get_direct_transform as get_direct_transform,
    hilbert_repr as hilbert_repr,
    irrep_content as irrep_content,
    joint_point_group_basis as joint_point_group_basis,
    joint_point_group_column_symmetrize as joint_point_group_column_symmetrize,
    little_group as little_group,
    little_group_irreps as little_group_irreps,
    space_group_character_tables as space_group_character_tables,
    space_group_irreps as space_group_irreps,
    ebr_decomposition as ebr_decomposition,
    ebr_lattice_decomposition as ebr_lattice_decomposition,
    ebr_indicator as ebr_indicator,
    inversion_indicators as inversion_indicators,
    point_group_column_symmetrize as point_group_column_symmetrize,
    point_group_operator_symmetrize as point_group_operator_symmetrize,
)
from .gaussian import (
    GaussianKernel as GaussianKernel,
    block_gaussian_kernel as block_gaussian_kernel,
    bond_svd_to_kernel as bond_svd_to_kernel,
    cayley_generator as cayley_generator,
    cayley_unitary as cayley_unitary,
    compose_gaussian_kernels as compose_gaussian_kernels,
    factor_onsite_unitary as factor_onsite_unitary,
    gaussian_kernel_to_fock as gaussian_kernel_to_fock,
    pade_unitary_roots as pade_unitary_roots,
    schur_complement as schur_complement,
    slater_fidelity as slater_fidelity,
    unitary_winding as unitary_winding,
)
