r"""
Point-group symmetry helpers.

Two rules decide spin and geometry:

1. Spin follows the Hilbert space. If a basis already carries
   [`Spin`][qten.phys.spin.Spin], projection uses the \(SU(2)\) lift. If it does
   not, the group is ordinary. There is no `.with_spin`.
2. Geometry is written in the constructor. `plane=` / `axis=` / `spin=` belong
   on that one `pointgroup(...)` call. Move the origin later with `fixpoint=`
   on the single-group helpers, or `fixpoint_at` on a `PointGroupOpr`. Joint
   projection has no `fixpoint=`; center each operator first.

[`pointgroup`][qten.pointgroups.pointgroup] chooses the object
from the query, not from whether the group is abelian.

How to construct
----------------
Named crystallographic symbols return a
[`FinitePointGroup`][qten.pointgroups.finite.FinitePointGroup] with ordinary
Bilbao characters and spinor characters from QTen's lift. Affine queries such
as `c4-xy:xy` return one
[`PointGroupElement`][qten.pointgroups.elements.PointGroupElement].

```python
from qten.pointgroups import pointgroup

td = pointgroup("Td")                   # tetrahedral; rotation3 is the spatial matrix
c4v = pointgroup("C4v", plane="xy")     # 2x2 spatial, 3D C4v kept for spin
c3v = pointgroup("C3v", axis=(1, 1, 1)) # still 3D; C3 about [111]
mirror = pointgroup("Cs", plane="x")    # 1D spatial [[-1]], rotation3 = σ_yz
c4 = pointgroup("C4", plane="xy")       # fourfold in xy
flavor = pointgroup("C4v", spin="trivial")  # u(g)=I; define-time only
```

`C4v-xy` is the same as `plane="xy"`. A 2D or 1D custom matrix group with no
`rotation3` cannot lift spin: rewrite the constructor with `plane=` / `axis=`,
do not pad the small matrix later.

How to use with spin
--------------------
Put `Spin` on the basis, then symmetrize. The group is not told twice.

```python
from qten.phys import Spin
from qten.pointgroups import (
    PointGroupOpr,
    hilbert_repr,
    point_group_column_symmetrize,
    point_group_operator_symmetrize,
)
from qten.symbolics import U1Basis

# lattice, C_R, seed, center, and space come from the surrounding model
A_up = U1Basis.new(lattice.at("A"), Spin.up)
td = pointgroup("-43m")
C_sym = point_group_operator_symmetrize(td, C_R, fixpoint=center)
w = point_group_column_symmetrize(td, seed, fixpoint=center)
D = hilbert_repr(PointGroupOpr(td.elements()[0]).fixpoint_at(center), space)
```

Mathematics
-----------
On a spinless space, \(D(g)=D_{\mathrm{orb}}(g)\). On a spinful space
\[
D(g)=D_{\mathrm{orb}}(g)\otimes u(g),
\]
where \(u(g)\in SU(2)\) is the principal lift of \(R_+(g)=(\det R(g))\,R(g)\).
The section is a 2-cocycle,
\(u(g)u(h)=\omega(g,h)\,u(gh)\) with \(\omega(g,h)\in\{\pm 1\}\).

Finite groups use the character projector
\[
P^\mu=\frac{d_\mu}{|G|}\sum_{g\in G}\chi^\mu(g)^*D(g).
\]
Ordinary (linear) \(\chi\) if the space has no `Spin`; projective spinor
\(\chi\) if it does, unless the group was built with `spin="trivial"`.
Class-wise spinor rows vanish on non-\(\omega\)-regular classes; the
projector uses the element-wise hat-table section, not those averages.

A cyclic [`PointGroupOpr`][qten.pointgroups.elements.PointGroupOpr] of
spatial order \(n\) is the abelian case of the same formula,
\[
P_\zeta=\frac{1}{N}\sum_{k=0}^{N-1}\zeta^{-k}D(g)^k,\qquad\zeta^N=1,
\]
with \(N=n\) spinless and \(N=2n\) spinful (\(u(2\pi)=-I\)). Operator
twirling needs no \(\chi\):
\(A_G=|G|^{-1}\sum_g D(g)AD(g)^\dagger\). The sign of each lift cancels
between \(D(g)\) and \(D(g)^\dagger\).

Joint spinful projection of several operators needs `group=` the same
already-defined \(G\).

Dispatch
--------
- Affine queries (`c4-xy:xy`, `m-xyz:yz`) → one element, phase-sector
  projection after wrapping in `PointGroupOpr`.
- Named symbols (`4mm`, `C4v`, `-43m`) → finite group, packaged ordinary
  table plus QTen spinor table.
- `plane="xy"` or suffix `-xy` shrinks spatial matrices only. A group that
  is not faithful on that plane (for example `4/m`) raises.
- `axis=(1,1,1)` reorients a 3D group; ordinary class labels follow
  conjugation. `plane=(1,1,1)` is a 2D cut of that reoriented group, still
  with the 3D `rotation3`.

Core exports
------------
[`pointgroup`][qten.pointgroups.pointgroup] parses a compact query
or named symbol.
[`PointGroupElement`][qten.pointgroups.elements.PointGroupElement] is one
linear operation (`irrep` on the model, `rotation3` in \(O(3)\)).
[`PointGroupOpr`][qten.pointgroups.elements.PointGroupOpr] adds a translation
via [`seitz`][qten.pointgroups.elements.PointGroupOpr.seitz] or `fixpoint_at`.
[`SpaceGroup`][qten.pointgroups.spacegroup.SpaceGroup] is a finite Seitz
factor group.
[`FinitePointGroup`][qten.pointgroups.finite.FinitePointGroup] is the closure
of generators, with ordinary / spinor class tables.
[`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis] labels polynomial
sectors.
[`FiniteIrrepSector`][qten.pointgroups.sectors.FiniteIrrepSector] /
[`SpinorIrrepSector`][qten.pointgroups.sectors.SpinorIrrepSector] /
[`SpinfulPhaseSector`][qten.pointgroups.sectors.SpinfulPhaseSector] /
[`JointSpinfulPhaseSector`][qten.pointgroups.sectors.JointSpinfulPhaseSector]
label projected columns.
[`SymmetryDegeneracy`][qten.pointgroups.sectors.SymmetryDegeneracy] tags repeated
copies of the same sector.
[`hilbert_repr`][qten.pointgroups.ops.hilbert_repr] assembles \(D(g)\).
[`spinful_hilbert_opr_repr`][qten.pointgroups.ops.spinful_hilbert_opr_repr] /
[`spinful_transform_basis`][qten.pointgroups.ops.spinful_transform_basis]
are the spinful fast path used by that assembler.
[`point_group_column_symmetrize`][qten.pointgroups.ops.point_group_column_symmetrize]
projects columns.
[`irrep_content`][qten.pointgroups.ops.irrep_content] counts labelled irreps.
[`little_group`][qten.pointgroups.ops.little_group] /
[`little_group_irreps`][qten.pointgroups.ops.little_group_irreps]
evaluate little-group characters at a caller `KPointSet`.
[`space_group_character_tables`][qten.pointgroups.ops.space_group_character_tables]
aligns linear little-group χ to Seitz order.
[`space_group_irreps`][qten.pointgroups.ops.space_group_irreps] /
[`ebr_decomposition`][qten.pointgroups.ops.ebr_decomposition] /
[`ebr_lattice_decomposition`][qten.pointgroups.ops.ebr_lattice_decomposition] /
[`ebr_indicator`][qten.pointgroups.ops.ebr_indicator] /
[`inversion_indicators`][qten.pointgroups.ops.inversion_indicators]
are the Seitz / EBR-cone / indicator counterparts.
[`axis_stabilizer`][qten.pointgroups.ops.axis_stabilizer]
is the real-space line stabilizer of a vector.
[`point_group_operator_symmetrize`][qten.pointgroups.ops.point_group_operator_symmetrize]
twirls an operator (no \(\chi\) needed).
[`hermiticity_error`][qten.pointgroups.residuals.hermiticity_error],
[`point_group_symmetry_error`][qten.pointgroups.residuals.point_group_symmetry_error],
[`time_reversal_partner`][qten.pointgroups.residuals.time_reversal_partner],
[`spinless_time_reversal_error`][qten.pointgroups.residuals.spinless_time_reversal_error],
[`polish_spinless_time_reversal`][qten.pointgroups.residuals.polish_spinless_time_reversal],
[`time_reversal_error`][qten.pointgroups.residuals.time_reversal_error], and
[`polish_symmetry`][qten.pointgroups.residuals.polish_symmetry] measure and
clean a Bloch operator. Time reversal is optional.
[`joint_point_group_column_symmetrize`][qten.pointgroups.ops.joint_point_group_column_symmetrize]
and [`joint_point_group_basis`][qten.pointgroups.ops.joint_point_group_basis]
handle a commuting family.
"""

from ._pointgroups import pointgroup as pointgroup

from .elements import (
    PointGroupElement as PointGroupElement,
    PointGroupOpr as PointGroupOpr,
)
from .spacegroup import SpaceGroup as SpaceGroup
from .basis import PointGroupBasis as PointGroupBasis
from .finite import FinitePointGroup as FinitePointGroup
from .sectors import (
    FiniteIrrepSector as FiniteIrrepSector,
    JointSpinfulPhaseSector as JointSpinfulPhaseSector,
    SpinorIrrepSector as SpinorIrrepSector,
    SpinfulPhaseSector as SpinfulPhaseSector,
    SymmetryDegeneracy as SymmetryDegeneracy,
)
from .residuals import (
    hermiticity_error as hermiticity_error,
    point_group_average as point_group_average,
    point_group_subspace_error as point_group_subspace_error,
    point_group_symmetry_error as point_group_symmetry_error,
    polish_spinless_time_reversal as polish_spinless_time_reversal,
    polish_symmetry as polish_symmetry,
    spinless_time_reversal_error as spinless_time_reversal_error,
    time_reversal_average as time_reversal_average,
    time_reversal_error as time_reversal_error,
    time_reversal_partner as time_reversal_partner,
    time_reversal_unitary as time_reversal_unitary,
)
from .ops import (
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
    spinful_hilbert_opr_repr as spinful_hilbert_opr_repr,
    spinful_transform_basis as spinful_transform_basis,
)
from .action import (
    BoundMagneticAction as BoundMagneticAction,
    RepresentativeMode as RepresentativeMode,
    SewingConvention as SewingConvention,
    SymmetryGroupLike as SymmetryGroupLike,
    bind_symmetry as bind_symmetry,
)
from .magnetic import (
    AntiunitarySquareInfo as AntiunitarySquareInfo,
    MagneticOpr as MagneticOpr,
    MagneticPointElement as MagneticPointElement,
    MagneticPointGroup as MagneticPointGroup,
    PlacedMagneticPointGroup as PlacedMagneticPointGroup,
    antiunitary_real_basis as antiunitary_real_basis,
    build_time_reversal_unitary as build_time_reversal_unitary,
    classify_antiunitary_matrix as classify_antiunitary_matrix,
    kramers_canonical_basis as kramers_canonical_basis,
)
from .magnetic_spacegroup import (
    MagneticSpaceGroup as MagneticSpaceGroup,
    MagneticSpaceGroupType as MagneticSpaceGroupType,
    NumericImportReport as NumericImportReport,
    shift_orbital_space as shift_orbital_space,
)
from .corep import (
    CompatibilityTable as CompatibilityTable,
    CorepInfo as CorepInfo,
    CorepType as CorepType,
    Corepresentation as Corepresentation,
    LittleGroupDecomposition as LittleGroupDecomposition,
    MagneticLittleGroup as MagneticLittleGroup,
    ProjectiveIrrep as ProjectiveIrrep,
    build_corepresentation as build_corepresentation,
    compatibility_relations as compatibility_relations,
    compute_projective_irreps as compute_projective_irreps,
    decompose_little_group_representation as decompose_little_group_representation,
    herring_wigner_indicator as herring_wigner_indicator,
    kramers_pairing as kramers_pairing,
    magnetic_little_group as magnetic_little_group,
    verify_projective_irrep as verify_projective_irrep,
)
from .msg_catalog import (
    MagneticSpaceGroupInfo as MagneticSpaceGroupInfo,
    identify_magnetic_spacegroup as identify_magnetic_spacegroup,
    list_magnetic_spacegroups as list_magnetic_spacegroups,
    lookup_magnetic_spacegroup as lookup_magnetic_spacegroup,
    magnetic_spacegroup_database_conversion as magnetic_spacegroup_database_conversion,
    magnetic_spacegroup_from_database as magnetic_spacegroup_from_database,
    transform_conventional_positions as transform_conventional_positions,
)
from .wyckoff import (
    BandRepElementarity as BandRepElementarity,
    ElementaryStatus as ElementaryStatus,
    InducedBandRep as InducedBandRep,
    MagneticEBR as MagneticEBR,
    MagneticOrbitalRep as MagneticOrbitalRep,
    SiteSymmetryGroup as SiteSymmetryGroup,
    WyckoffOrbit as WyckoffOrbit,
    classify_band_representation_elementarity as classify_band_representation_elementarity,
    elementary_band_representation as elementary_band_representation,
    elementary_band_representations as elementary_band_representations,
    induce_band_representation as induce_band_representation,
    induce_band_representations as induce_band_representations,
    relabel_orbital_cells as relabel_orbital_cells,
    site_symmetry_group as site_symmetry_group,
    wyckoff_orbit as wyckoff_orbit,
)
