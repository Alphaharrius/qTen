"""Symmetry-adapted linear algebra, intertwiners, equivariant decompositions,
and symmetry-constrained manifold optimization.

All public routines are ``qten.Tensor``-first, preserve symbolic dimension
metadata, respect dtype / device / autograd contracts where applicable, and
avoid ``MomentumSpace`` materialization.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import numpy as np
import torch

from ..symbolics import HilbertSpace, same_rays
from ..symbolics.state_space import IndexSpace
from ._numerics import (
    require_finite_tensor,
    stable_polar_orthonormalize,
    validate_nonneg_finite,
    validate_pos_finite,
)
from ._parallel import batched_cpu_linalg
from ._validation import (
    align_bloch_frame as _align_bloch_frame_spaces,
    scalar_residual as _scalar_residual,
)
from .tensors import Tensor

if TYPE_CHECKING:
    from ..pointgroups.action import BoundMagneticAction
    from ..pointgroups.corep import CorepInfo, MagneticLittleGroup, ProjectiveIrrep

FrobeniusSchurType = Literal["real", "complex", "quaternionic"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _as_square_matrix_tensor(
    obj: Tensor[Any] | torch.Tensor, label: str
) -> tuple[torch.Tensor, Any]:
    if isinstance(obj, Tensor):
        if obj.rank() != 2 or obj.data.shape[0] != obj.data.shape[1]:
            raise ValueError(
                f"{label} must be a square rank-2 Tensor, got shape {tuple(obj.data.shape)}."
            )
        require_finite_tensor(obj.data, label)
        return obj.data, obj.dims[0]
    if isinstance(obj, torch.Tensor):
        if obj.ndim != 2 or obj.shape[0] != obj.shape[1]:
            raise ValueError(
                f"{label} must be a square 2D tensor, got shape {tuple(obj.shape)}."
            )
        require_finite_tensor(obj, label)
        return obj, IndexSpace.linear(int(obj.shape[0]))
    raise TypeError(
        f"{label} must be Tensor or torch.Tensor, got {type(obj).__name__}."
    )


def _normalize_rep_list(
    rep_mats: Sequence[Tensor[Any] | torch.Tensor], label: str
) -> tuple[list[torch.Tensor], Any]:
    if not rep_mats:
        raise ValueError(f"{label} cannot be empty.")
    mats: list[torch.Tensor] = []
    first_dim: Any = None
    shape0: tuple[int, ...] | None = None
    for idx, item in enumerate(rep_mats):
        mat, dim_obj = _as_square_matrix_tensor(item, f"{label}[{idx}]")
        if shape0 is None:
            shape0 = tuple(mat.shape)
            first_dim = dim_obj
        elif tuple(mat.shape) != shape0:
            raise ValueError(
                f"{label}[{idx}] shape {tuple(mat.shape)} != expected {shape0}."
            )
        mats.append(mat)
    return mats, first_dim


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        return torch.complex64
    return torch.complex128


def _align_bloch_frame(
    frame: Tensor[Any], action: BoundMagneticAction, label: str
) -> Tensor[Any]:
    return _align_bloch_frame_spaces(
        frame, action.momentum_space, action.orbital_space, label
    )


def _align_bloch_operator(
    operator: Tensor[Any], action: BoundMagneticAction, label: str
) -> Tensor[Any]:
    if operator.rank() != 3:
        raise ValueError(
            f"{label} must be rank-3 (k, orb, orb), got rank {operator.rank()}."
        )
    out = operator
    if (
        out.dims[0] is not action.momentum_space
        and out.dims[0] != action.momentum_space
    ):
        out = out.align(0, action.momentum_space)
    if out.dims[1] is not action.orbital_space and out.dims[1] != action.orbital_space:
        out = out.align(1, action.orbital_space)
    if out.dims[2] is not action.orbital_space and out.dims[2] != action.orbital_space:
        out = out.align(2, action.orbital_space)
    return out


# ---------------------------------------------------------------------------
# 1. Irrep Projectors, Isotypic Decomposition, Frobenius-Schur & Symmetry-Adapted Basis
# ---------------------------------------------------------------------------


def irrep_projector(
    rep_mats: Sequence[Tensor[Any] | torch.Tensor],
    target_irrep: ProjectiveIrrep | Sequence[complex],
    *,
    irrep_dim: int | None = None,
    hermitize: bool = True,
) -> Tensor[Any]:
    r"""Construct the exact isotypic character projector :math:`P^\mu = \frac{d_\mu}{|H|} \sum_{h \in H} \chi_\mu(h)^* D(h)`.

    Works identically for ordinary and projective irreps (provided ``rep_mats``
    and ``target_irrep`` share the same projective factor system :math:`\Omega_q`).
    """
    from ..pointgroups.corep import ProjectiveIrrep

    mats, space_dim = _normalize_rep_list(rep_mats, "rep_mats")
    order = len(mats)
    if isinstance(target_irrep, ProjectiveIrrep):
        chars = target_irrep.characters
        d_mu = target_irrep.dim
    else:
        chars = tuple(complex(c) for c in target_irrep)
        if len(chars) != order:
            raise ValueError(
                f"Character length {len(chars)} != number of group elements {order}."
            )
        if irrep_dim is None:
            d_val = chars[0].real
            d_mu = int(round(d_val))
            if d_mu <= 0 or abs(chars[0] - complex(d_mu, 0.0)) > 1e-6:
                raise ValueError(
                    f"Cannot infer positive integer irrep_dim from chi(e)={chars[0]!r}; pass irrep_dim explicitly."
                )
        else:
            d_mu = int(irrep_dim)
            if d_mu <= 0:
                raise ValueError(f"irrep_dim must be positive, got {irrep_dim}.")

    if len(chars) != order:
        raise ValueError(f"target_irrep has {len(chars)} characters, expected {order}.")

    out_dtype = _complex_dtype(mats[0].dtype)
    device = mats[0].device
    acc = torch.zeros(mats[0].shape, dtype=torch.complex128, device=device)
    for mat, ch in zip(mats, chars, strict=True):
        acc = acc + complex(ch).conjugate() * mat.to(dtype=torch.complex128)
    acc = acc * (float(d_mu) / float(order))
    if hermitize:
        acc = 0.5 * (acc + acc.mH)
    return Tensor(data=acc.to(dtype=out_dtype), dims=(space_dim, space_dim))


@dataclass(frozen=True)
class IsotypicBlock:
    """Single isotypic component in an :class:`IsotypicDecomposition`."""

    irrep: ProjectiveIrrep
    multiplicity: int
    subspace_dim: int
    projector: Tensor[Any]
    basis: Tensor[Any]


@dataclass(frozen=True)
class IsotypicDecomposition:
    """Complete orthogonal isotypic decomposition :math:`V = \\bigoplus_\\mu V_\\mu`."""

    blocks: tuple[IsotypicBlock, ...]
    total_dim: int
    completeness_residual: float
    orthogonality_residual: float

    def block_for(self, label: str) -> IsotypicBlock:
        for blk in self.blocks:
            if blk.irrep.label == label:
                return blk
        raise KeyError(f"No isotypic block found for irrep label {label!r}.")


def isotypic_decomposition(
    rep_mats: Sequence[Tensor[Any] | torch.Tensor],
    irreps: Sequence[ProjectiveIrrep],
    *,
    tol: float = 1e-6,
) -> IsotypicDecomposition:
    """Decompose a unitary / projective representation into orthogonal isotypic subspaces."""
    tol_f = validate_nonneg_finite(tol, "tol")
    mats, space_dim = _normalize_rep_list(rep_mats, "rep_mats")
    if not irreps:
        raise ValueError("irreps cannot be empty.")
    n_dim = int(mats[0].shape[0])
    out_dtype = _complex_dtype(mats[0].dtype)
    device = mats[0].device

    blocks: list[IsotypicBlock] = []
    proj_sum = torch.zeros((n_dim, n_dim), dtype=torch.complex128, device=device)
    bases_work: list[torch.Tensor] = []

    for irr in irreps:
        p_t = irrep_projector(mats, irr, hermitize=True)
        p_work = p_t.data.to(dtype=torch.complex128)
        proj_sum = proj_sum + p_work
        evals, evecs = batched_cpu_linalg(torch.linalg.eigh, p_work)
        keep = evals > 0.5
        sub_dim = int(torch.count_nonzero(keep).item())
        if sub_dim > 0:
            # Verify projector eigenvalues are cleanly near 0 or 1.
            err_ones = float(torch.max(torch.abs(evals[keep] - 1.0)).item())
            if err_ones > max(tol_f, 1e-4):
                raise ValueError(
                    f"Isotypic projector for {irr.label} is not idempotent (max |eig - 1|={err_ones:.3e})."
                )
        if sub_dim % irr.dim != 0:
            raise ValueError(
                f"Isotypic subspace dimension {sub_dim} is not divisible by irrep dim {irr.dim} "
                f"for {irr.label}."
            )
        mult = sub_dim // irr.dim
        q_work = evecs[:, keep] if sub_dim > 0 else evecs[:, :0]
        bases_work.append(q_work)
        q_t = Tensor(
            data=q_work.to(dtype=out_dtype),
            dims=(space_dim, IndexSpace.linear(sub_dim)),
        )
        blocks.append(
            IsotypicBlock(
                irrep=irr,
                multiplicity=mult,
                subspace_dim=sub_dim,
                projector=p_t,
                basis=q_t,
            )
        )

    eye_n = torch.eye(n_dim, dtype=torch.complex128, device=device)
    scale = math.sqrt(float(max(n_dim, 1)))
    comp_res = (
        float(torch.linalg.matrix_norm(proj_sum - eye_n, ord="fro").item()) / scale
    )

    orth_res = 0.0
    for i, bi in enumerate(bases_work):
        if bi.shape[1] == 0:
            continue
        for j in range(i + 1, len(bases_work)):
            bj = bases_work[j]
            if bj.shape[1] == 0:
                continue
            ov = float(torch.linalg.matrix_norm(bi.mH @ bj, ord="fro").item())
            orth_res = max(orth_res, ov)

    if comp_res > max(tol_f, 1e-4):
        raise ValueError(
            f"Isotypic projectors failed completeness sum P_mu == I (residual={comp_res:.3e})."
        )
    return IsotypicDecomposition(
        blocks=tuple(blocks),
        total_dim=n_dim,
        completeness_residual=comp_res,
        orthogonality_residual=orth_res,
    )


def classify_frobenius_schur_structure(
    target: CorepInfo | Tensor[Any] | ProjectiveIrrep,
    *,
    little_group: MagneticLittleGroup | None = None,
    mul_table: np.ndarray | None = None,
    tol: float = 1e-6,
) -> FrobeniusSchurType:
    """Classify a representation / corepresentation / antiunitary operator into ``"real"``, ``"complex"``, or ``"quaternionic"``.

    - For :class:`CorepInfo`: Wigner ``"a"`` -> ``"real"``, ``"b"`` -> ``"quaternionic"``, ``"c"`` -> ``"complex"``.
    - For a rank-2 antiunitary sewing :class:`Tensor`: ``M M* = +I`` -> ``"real"``, ``M M* = -I`` -> ``"quaternionic"``, else ``"complex"``.
    - For a :class:`ProjectiveIrrep`: if ``little_group`` with antiunitary coset is given, uses
      Herring-Wigner indicator; otherwise computes the unitary Frobenius-Schur indicator
      :math:`\\frac{1}{|H|}\\sum_{h\\in H} \\chi(h^2)` (requires ``mul_table`` or ``little_group``).
    """
    from ..pointgroups.corep import CorepInfo, ProjectiveIrrep, herring_wigner_indicator
    from ..pointgroups.magnetic import classify_antiunitary_matrix

    tol_f = validate_nonneg_finite(tol, "tol")
    if isinstance(target, CorepInfo):
        if not target.applicable or target.corep_type is None:
            return "complex"
        if target.corep_type == "a":
            return "real"
        if target.corep_type == "b":
            return "quaternionic"
        return "complex"

    if isinstance(target, Tensor):
        info = classify_antiunitary_matrix(target, tol=tol_f)
        if info.classification == "real":
            return "real"
        if info.classification == "kramers":
            return "quaternionic"
        return "complex"

    if isinstance(target, ProjectiveIrrep):
        if little_group is not None and little_group.has_antiunitary:
            c_info = herring_wigner_indicator(little_group, target, tol=tol_f)
            return classify_frobenius_schur_structure(c_info, tol=tol_f)
        mt = little_group.unitary_mul_table if little_group is not None else mul_table
        if mt is None:
            raise ValueError(
                "Classifying a unitary ProjectiveIrrep without antiunitary little_group "
                "requires either little_group or mul_table."
            )
        n_u = len(target.characters)
        mats_c = [m.to(dtype=torch.complex128) for m in target.matrices]
        d_irr = int(mats_c[0].shape[0])
        if little_group is not None:
            om_tbl = np.asarray(little_group.unitary_omega_table, dtype=np.complex128)
        else:
            om_tbl = np.empty((n_u, n_u), dtype=np.complex128)
            for g in range(n_u):
                for h in range(n_u):
                    gh = int(mt[g, h])
                    prod = mats_c[g] @ mats_c[h]
                    om_gh = complex((mats_c[gh].conj() * prod).sum().item()) / float(
                        d_irr
                    )
                    err_gh = float(
                        torch.linalg.matrix_norm(
                            prod - om_gh * mats_c[gh], ord="fro"
                        ).item()
                    ) / math.sqrt(float(max(d_irr, 1)))
                    if err_gh > max(tol_f, 1e-6):
                        raise ValueError(
                            "ProjectiveIrrep matrices are inconsistent with mul_table "
                            f"at ({g}, {h}) (residual={err_gh:.3e})."
                        )
                    om_tbl[g, h] = om_gh

        # Frobenius-Schur averaging over rho(h)^2 is only gauge-well-defined for
        # a fixed real factor system Omega(g, h) in {+1, -1} (including linear
        # irreps Omega == +1 and spinorial double groups). Reject non-real
        # complex cocycles rather than returning a gauge-dependent label.
        imag_max = float(np.max(np.abs(om_tbl.imag))) if om_tbl.size > 0 else 0.0
        if imag_max > max(tol_f, 1e-8):
            raise ValueError(
                "Frobenius-Schur classification of a unitary ProjectiveIrrep with a "
                f"non-real complex factor system (max |Im Omega|={imag_max:.3e}) is "
                "gauge-dependent without a conjugation-intertwining structure; "
                "use a real cocycle section or supply an antiunitary little_group "
                "for Herring-Wigner classification."
            )
        fs = sum(
            complex(om_tbl[h, h].real) * complex(target.characters[int(mt[h, h])])
            for h in range(n_u)
        ) / float(n_u)
        if abs(fs - 1.0) <= max(tol_f, 1e-4):
            return "real"
        if abs(fs + 1.0) <= max(tol_f, 1e-4):
            return "quaternionic"
        if abs(fs) <= max(tol_f, 1e-4):
            return "complex"
        raise ValueError(f"Non-canonical Frobenius-Schur indicator {fs!r}.")

    raise TypeError(
        f"Unsupported target type {type(target).__name__} for Frobenius-Schur classification."
    )


@dataclass(frozen=True)
class SymmetryAdaptedBasis:
    """Orthonormal symmetry-adapted basis at a single momentum ``k_index``."""

    k_index: int
    basis: Tensor[Any]
    block_slices: tuple[tuple[str, slice, FrobeniusSchurType], ...]
    decomposition: IsotypicDecomposition
    max_orthogonality_error: float


def symmetry_adapted_basis(
    little_group: MagneticLittleGroup,
    subspace_at_k: Tensor[Any] | None = None,
    *,
    canonicalize_antiunitary: bool = True,
    tol: float = 1e-6,
) -> SymmetryAdaptedBasis:
    """Build an orthonormal symmetry-adapted basis at ``little_group.k_index``.

    Decomposes the ambient orbital space (or the invariant ``subspace_at_k``)
    into orthogonal isotypic blocks of :math:`H_q`. When ``canonicalize_antiunitary``
    is True and :math:`A_q \\neq \\varnothing`, blocks whose antiunitary restriction
    satisfies :math:`M M^* = +I` (real) or :math:`M M^* = -I` (quaternionic/Kramers)
    are rotated into canonical real or symplectic Kramers form.
    """
    from ..pointgroups.corep import herring_wigner_indicator
    from ..pointgroups.magnetic import (
        antiunitary_real_basis,
        classify_antiunitary_matrix,
        kramers_canonical_basis,
    )

    tol_f = validate_nonneg_finite(tol, "tol")
    orb_space = little_group.action.orbital_space
    device = little_group.action._device

    if subspace_at_k is None:
        n_orb = orb_space.dim
        frame = Tensor(
            data=torch.eye(n_orb, dtype=torch.complex128, device=device),
            dims=(orb_space, IndexSpace.linear(n_orb)),
        )
    else:
        if subspace_at_k.rank() != 2:
            raise ValueError(
                f"subspace_at_k must be rank-2 (orb, rank), got rank {subspace_at_k.rank()}."
            )
        frame = (
            subspace_at_k
            if subspace_at_k.dims[0] == orb_space
            else subspace_at_k.align(0, orb_space)
        )

    u_mats = little_group.subspace_representation(
        frame, unitary_only=True, tol=max(tol_f, 1e-6)
    )
    irreps = little_group.unitary_irreps(tol=min(tol_f, 1e-8))
    decomp = isotypic_decomposition(u_mats, irreps, tol=max(tol_f, 1e-5))

    u_a0: Tensor[Any] | None = None
    if canonicalize_antiunitary and little_group.has_antiunitary:
        u_a0 = little_group.sewing(little_group.n_unitary, convention="type_ii")

    frame_data = frame.data.to(dtype=torch.complex128)
    out_dtype = _complex_dtype(frame.data.dtype)
    cols: list[torch.Tensor] = []
    slices: list[tuple[str, slice, FrobeniusSchurType]] = []
    cursor = 0

    for blk in decomp.blocks:
        if blk.subspace_dim == 0:
            continue
        q_blk_sub = blk.basis.data.to(dtype=torch.complex128)
        q_blk_amb = frame_data @ q_blk_sub  # (n_orb, sub_dim)
        c_info = herring_wigner_indicator(little_group, blk.irrep, tol=max(tol_f, 1e-5))
        fs_type = classify_frobenius_schur_structure(
            c_info, little_group=little_group, tol=max(tol_f, 1e-5)
        )
        if u_a0 is not None and fs_type in ("real", "quaternionic"):
            q_t = Tensor(
                data=q_blk_amb,
                dims=(orb_space, IndexSpace.linear(blk.subspace_dim)),
            )
            m_blk = (
                q_blk_amb.mH @ u_a0.data.to(dtype=torch.complex128) @ q_blk_amb.conj()
            )
            m_info = classify_antiunitary_matrix(
                Tensor(
                    data=m_blk,
                    dims=(
                        IndexSpace.linear(blk.subspace_dim),
                        IndexSpace.linear(blk.subspace_dim),
                    ),
                ),
                tol=max(tol_f, 1e-5),
            )
            if m_info.classification == "real":
                q_blk_amb = antiunitary_real_basis(
                    q_t, u_a0, tol=max(tol_f, 1e-5)
                ).data.to(dtype=torch.complex128)
            elif m_info.classification == "kramers":
                q_blk_amb = kramers_canonical_basis(
                    q_t, u_a0, tol=max(tol_f, 1e-5)
                ).data.to(dtype=torch.complex128)
        cols.append(q_blk_amb)
        slices.append(
            (blk.irrep.label, slice(cursor, cursor + blk.subspace_dim), fs_type)
        )
        cursor += blk.subspace_dim

    if cols:
        full_basis = torch.cat(cols, dim=1)
    else:
        full_basis = torch.empty(
            (orb_space.dim, 0), dtype=torch.complex128, device=device
        )

    eye_r = torch.eye(cursor, dtype=torch.complex128, device=device)
    orth_err = (
        float(
            torch.linalg.matrix_norm(
                full_basis.mH @ full_basis - eye_r, ord="fro"
            ).item()
        )
        if cursor > 0
        else 0.0
    )
    basis_t = Tensor(
        data=full_basis.to(dtype=out_dtype),
        dims=(orb_space, IndexSpace.linear(cursor)),
    )
    return SymmetryAdaptedBasis(
        k_index=little_group.k_index,
        basis=basis_t,
        block_slices=tuple(slices),
        decomposition=decomp,
        max_orthogonality_error=orth_err,
    )


# ---------------------------------------------------------------------------
# 2. Unitary & Antiunitary Intertwiners and Basis Alignment
# ---------------------------------------------------------------------------


def unitary_intertwiner(
    rho_left: Sequence[Tensor[Any] | torch.Tensor],
    rho_right: Sequence[Tensor[Any] | torch.Tensor],
    *,
    seed: int = 0,
    tol: float = 1e-7,
) -> Tensor[Any]:
    r"""Find a unitary matrix :math:`U` intertwining two equivalent representations:
    :math:`\rho_{\mathrm{right}}(g)\, U = U\, \rho_{\mathrm{left}}(g)` for all :math:`g`.

    Computes the group average :math:`M = \frac{1}{|G|} \sum_g \rho_{\mathrm{right}}(g) X \rho_{\mathrm{left}}(g)^\dagger`
    over deterministic probe matrices :math:`X` and extracts the polar unitary
    factor :math:`U = M (M^\dagger M)^{-1/2}`.
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    left_mats, left_dim = _normalize_rep_list(rho_left, "rho_left")
    right_mats, right_dim = _normalize_rep_list(rho_right, "rho_right")
    if len(left_mats) != len(right_mats):
        raise ValueError(
            f"Representation lengths differ: {len(left_mats)} vs {len(right_mats)}."
        )
    d = int(left_mats[0].shape[0])
    if int(right_mats[0].shape[0]) != d:
        raise ValueError(
            f"Representation dimensions differ: {d} vs {int(right_mats[0].shape[0])}."
        )
    out_dtype = _complex_dtype(
        torch.promote_types(left_mats[0].dtype, right_mats[0].dtype)
    )
    device = left_mats[0].device

    left_c = [m.to(dtype=torch.complex128, device=device) for m in left_mats]
    right_c = [m.to(dtype=torch.complex128, device=device) for m in right_mats]
    n_g = len(left_c)

    # Probe with canonical basis matrices E_{ab} first (deterministic), then seeded random probes.
    probes: list[torch.Tensor] = [torch.eye(d, dtype=torch.complex128, device=device)]
    rng = np.random.default_rng(seed)
    for _ in range(16):
        x_np = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        probes.append(torch.from_numpy(x_np).to(device=device, dtype=torch.complex128))

    scale = math.sqrt(float(max(d, 1)))
    best_u: torch.Tensor | None = None
    best_err = float("inf")

    for x_probe in probes:
        m_avg = torch.zeros((d, d), dtype=torch.complex128, device=device)
        for rl, rr in zip(left_c, right_c, strict=True):
            m_avg = m_avg + rr @ x_probe @ rl.mH
        m_avg = m_avg / float(n_g)
        svals = batched_cpu_linalg(torch.linalg.svdvals, m_avg)
        if float(svals[-1].item()) <= 1e-8 * max(1.0, float(svals[0].item())):
            continue
        u_cand = stable_polar_orthonormalize(m_avg, min_sv=1e-12, label="intertwiner")
        err = max(
            float(torch.linalg.matrix_norm(rr @ u_cand - u_cand @ rl, ord="fro").item())
            / scale
            for rl, rr in zip(left_c, right_c, strict=True)
        )
        if err < best_err:
            best_err = err
            best_u = u_cand
        if err <= tol_f:
            break

    if best_u is None or best_err > tol_f:
        raise ValueError(
            "Failed to find a unitary intertwiner between rho_left and rho_right "
            f"(representations may be inequivalent; best residual={best_err:.3e} > tol={tol_f:.3e})."
        )
    return Tensor(data=best_u.to(dtype=out_dtype), dims=(right_dim, left_dim))


def antiunitary_intertwiner(
    t_left: Tensor[Any] | torch.Tensor,
    t_right: Tensor[Any] | torch.Tensor,
    *,
    tol: float = 1e-7,
) -> Tensor[Any]:
    r"""Find a unitary matrix :math:`U` intertwining two antiunitary operators:
    :math:`U\, T_{\mathrm{left}}\, U^T = T_{\mathrm{right}}`.

    When :math:`T_{\mathrm{right}} = e^{i\theta} T_{\mathrm{left}}` (common after
    aligning unitary irrep matrices up to an overall U(1) phase), returns the
    minimal scalar phase matrix :math:`e^{i\theta/2} I` so existing unitary
    intertwiners are preserved identically. Otherwise uses canonical real
    (:math:`T T^* = +I`) or Kramers (:math:`T T^* = -I`) decompositions to
    construct :math:`U = V_{\mathrm{right}} V_{\mathrm{left}}^\dagger`.
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    tl_raw, left_dim = _as_square_matrix_tensor(t_left, "t_left")
    tr_raw, right_dim = _as_square_matrix_tensor(t_right, "t_right")
    d = int(tl_raw.shape[0])
    if int(tr_raw.shape[0]) != d:
        raise ValueError(
            f"Dimension mismatch: t_left is {d}x{d}, t_right is {tr_raw.shape[0]}x{tr_raw.shape[1]}."
        )

    out_dtype = _complex_dtype(torch.promote_types(tl_raw.dtype, tr_raw.dtype))
    device = tl_raw.device
    tl = tl_raw.to(dtype=torch.complex128, device=device)
    tr = tr_raw.to(dtype=torch.complex128, device=device)
    scale = math.sqrt(float(max(d, 1)))

    # Fast path: proportional T_right = e^{i theta} T_left -> scalar half-phase U = e^{i theta / 2} I.
    if d > 0:
        ov = complex((tl.conj() * tr).sum().item()) / float(d)
        if abs(abs(ov) - 1.0) <= tol_f:
            phase_full = ov / abs(ov)
            err_prop = (
                float(torch.linalg.matrix_norm(tr - phase_full * tl, ord="fro").item())
                / scale
            )
            if err_prop <= tol_f:
                half_angle = 0.5 * math.atan2(phase_full.imag, phase_full.real)
                u_phase = complex(
                    math.cos(half_angle), math.sin(half_angle)
                ) * torch.eye(d, dtype=torch.complex128, device=device)
                return Tensor(
                    data=u_phase.to(dtype=out_dtype), dims=(right_dim, left_dim)
                )

    from ..pointgroups.magnetic import (
        antiunitary_real_basis,
        classify_antiunitary_matrix,
        kramers_canonical_basis,
    )

    # General real (+I) or Kramers (-I) canonical intertwining.
    sp = IndexSpace.linear(d)
    info_l = classify_antiunitary_matrix(
        Tensor(data=tl, dims=(sp, sp)), tol=max(tol_f, 1e-6)
    )
    info_r = classify_antiunitary_matrix(
        Tensor(data=tr, dims=(sp, sp)), tol=max(tol_f, 1e-6)
    )
    if info_l.classification != info_r.classification or info_l.classification not in (
        "real",
        "kramers",
    ):
        raise ValueError(
            "t_left and t_right must share the same 'real' or 'kramers' antiunitary type "
            f"(got {info_l.classification!r} and {info_r.classification!r})."
        )

    eye_t = Tensor(
        data=torch.eye(d, dtype=torch.complex128, device=device), dims=(sp, sp)
    )
    tl_t = Tensor(data=tl, dims=(sp, sp))
    tr_t = Tensor(data=tr, dims=(sp, sp))
    if info_l.classification == "real":
        # Note: antiunitary_real_basis returns V such that V^H T V* = I => T = V V^T.
        v_l = antiunitary_real_basis(eye_t, tl_t, tol=max(tol_f, 1e-6)).data.to(
            dtype=torch.complex128
        )
        v_r = antiunitary_real_basis(eye_t, tr_t, tol=max(tol_f, 1e-6)).data.to(
            dtype=torch.complex128
        )
    else:
        # kramers_canonical_basis returns V such that V^H T V* = J => T = V J V^T.
        v_l = kramers_canonical_basis(eye_t, tl_t, tol=max(tol_f, 1e-6)).data.to(
            dtype=torch.complex128
        )
        v_r = kramers_canonical_basis(eye_t, tr_t, tol=max(tol_f, 1e-6)).data.to(
            dtype=torch.complex128
        )

    u_mat = v_r @ v_l.mH
    err = (
        float(torch.linalg.matrix_norm(u_mat @ tl @ u_mat.T - tr, ord="fro").item())
        / scale
    )
    if err > max(tol_f, 1e-6):
        raise ValueError(
            f"Constructed antiunitary intertwiner failed verification (residual={err:.3e})."
        )
    return Tensor(data=u_mat.to(dtype=out_dtype), dims=(right_dim, left_dim))


def align_representation_basis(
    reference_basis: Tensor[Any],
    target_basis: Tensor[Any],
    unitary_operators: Sequence[Tensor[Any] | torch.Tensor],
    *,
    tr_operator: Tensor[Any] | torch.Tensor | None = None,
    seed: int = 0,
    tol: float = 1e-7,
) -> Tensor[Any]:
    r"""Rotate ``target_basis`` by a unitary :math:`R` so ``aligned = target_basis @ R``
    realizes the exact same symmetry matrices as ``reference_basis``.

    Specifically, if :math:`D_1(g) = V_1^\dagger O_g V_1` and
    :math:`D_2(g) = V_2^\dagger O_g V_2`, finds :math:`R` such that
    :math:`R^\dagger D_2(g) R = D_1(g)` for every :math:`O_g` in
    ``unitary_operators``. If antiunitary ``tr_operator`` :math:`U_T` is also
    provided, aligns the relative :math:`U(1)` phase so
    :math:`R^\dagger (V_2^\dagger U_T V_2^*) R^* = V_1^\dagger U_T V_1^*`
    (Kramers / real gauge alignment).
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    if reference_basis.rank() != 2 or target_basis.rank() != 2:
        raise ValueError(
            "reference_basis and target_basis must be rank-2 Tensors (ambient, r)."
        )
    v1_t = reference_basis
    v2_t = (
        target_basis
        if target_basis.dims[0] == v1_t.dims[0]
        else target_basis.align(0, v1_t.dims[0])
    )
    n_amb, r = int(v1_t.data.shape[0]), int(v1_t.data.shape[1])
    if int(v2_t.data.shape[1]) != r:
        raise ValueError(
            f"Basis ranks differ: reference has rank {r}, target has rank {v2_t.data.shape[1]}."
        )
    out_dtype = _complex_dtype(torch.promote_types(v1_t.data.dtype, v2_t.data.dtype))
    device = v1_t.data.device
    v1 = v1_t.data.to(dtype=torch.complex128, device=device)
    v2 = v2_t.data.to(dtype=torch.complex128, device=device)

    ops_c: list[torch.Tensor] = []
    for idx, op in enumerate(unitary_operators):
        if isinstance(op, Tensor):
            op_al = op
            if op_al.dims[0] != v1_t.dims[0]:
                op_al = op_al.align(0, v1_t.dims[0])
            if op_al.dims[1] != v1_t.dims[0]:
                op_al = op_al.align(1, v1_t.dims[0])
            om = op_al.data
        else:
            om = op
        if om.shape != (n_amb, n_amb):
            raise ValueError(
                f"unitary_operators[{idx}] shape {tuple(om.shape)} != ({n_amb}, {n_amb})."
            )
        ops_c.append(om.to(dtype=torch.complex128, device=device))

    rho1 = [v1.mH @ om @ v1 for om in ops_c]
    rho2 = [v2.mH @ om @ v2 for om in ops_c]
    scale = math.sqrt(float(max(r, 1)))

    if tr_operator is not None:
        if isinstance(tr_operator, Tensor):
            tr_al = tr_operator
            if tr_al.dims[0] != v1_t.dims[0]:
                tr_al = tr_al.align(0, v1_t.dims[0])
            if tr_al.dims[1] != v1_t.dims[0]:
                tr_al = tr_al.align(1, v1_t.dims[0])
            u_tr = tr_al.data.to(dtype=torch.complex128, device=device)
        else:
            u_tr = tr_operator.to(dtype=torch.complex128, device=device)
        t1 = v1.mH @ u_tr @ v1.conj()
        t2 = v2.mH @ u_tr @ v2.conj()

        if ops_c:
            # Joint real-linear intertwiner system for R = A + i B:
            #   D_2(g) R - R D_1(g) = 0  and  R T_1 - T_2 R^* = 0.
            # Because D_1, D_2, T_1, T_2 are unitary, polar orthonormalization of any
            # full-rank real linear combination in the joint nullspace preserves BOTH
            # unitary and antiunitary intertwining simultaneously.
            eye_r = np.eye(r, dtype=np.complex128)
            rows_real: list[np.ndarray] = []

            def _append_complex_eq(
                m_r: np.ndarray, m_rconj: np.ndarray | None = None
            ) -> None:
                # For eq: m_r @ vec(R) + m_rconj @ vec(R^*) = 0 with R = A + i B:
                # Re: (Re(m_r) + Re(m_rc)) a + (-Im(m_r) + Im(m_rc)) b = 0
                # Im: (Im(m_r) + Im(m_rc)) a + ( Re(m_r) - Re(m_rc)) b = 0
                mr_re, mr_im = m_r.real, m_r.imag
                if m_rconj is None:
                    rows_real.append(np.hstack([mr_re, -mr_im]))
                    rows_real.append(np.hstack([mr_im, mr_re]))
                else:
                    mc_re, mc_im = m_rconj.real, m_rconj.imag
                    rows_real.append(np.hstack([mr_re + mc_re, -mr_im + mc_im]))
                    rows_real.append(np.hstack([mr_im + mc_im, mr_re - mc_re]))

            for d1_t, d2_t in zip(rho1, rho2, strict=True):
                d1_np = d1_t.detach().cpu().numpy()
                d2_np = d2_t.detach().cpu().numpy()
                # vec(D2 R - R D1) = (I (x) D2 - D1^T (x) I) vec(R) (column-major vec)
                # Using row-major vec: vec_row(A R B) = (A (x) B^T) vec_row(R)
                m_u = np.kron(d2_np, eye_r) - np.kron(eye_r, d1_np.T)
                _append_complex_eq(m_u)

            t1_np = t1.detach().cpu().numpy()
            t2_np = t2.detach().cpu().numpy()
            # vec_row(R T1 - T2 R^*) = (I (x) T1^T) vec_row(R) - (T2 (x) I) vec_row(R^*)
            _append_complex_eq(np.kron(eye_r, t1_np.T), -np.kron(t2_np, eye_r))

            sys_mat = np.vstack(rows_real)
            _u_s, s_vals, vh_s = np.linalg.svd(sys_mat, full_matrices=True)
            null_tol = max(1e-10, tol_f * 1e-2) * (
                float(s_vals[0]) if s_vals.size > 0 else 1.0
            )
            n_rank = int(np.sum(s_vals > null_tol))
            null_basis = vh_s[n_rank:, :]  # (k_null, 2 * r^2)
            if null_basis.shape[0] == 0:
                raise ValueError(
                    "No joint unitary+antiunitary intertwiner exists between reference_basis and target_basis."
                )
            basis_mats: list[torch.Tensor] = []
            for row_vec in null_basis:
                a_blk = row_vec[: r * r].reshape(r, r)
                b_blk = row_vec[r * r :].reshape(r, r)
                basis_mats.append(
                    torch.from_numpy(a_blk + 1j * b_blk).to(
                        device=device, dtype=torch.complex128
                    )
                )

            rng = np.random.default_rng(seed)
            best_r: torch.Tensor | None = None
            best_err = float("inf")
            n_null = len(basis_mats)
            trial_weights: list[np.ndarray] = [np.ones(n_null, dtype=np.float64)]
            for _ in range(24):
                trial_weights.append(rng.normal(size=n_null))
            for coeffs in trial_weights:
                x_cand = torch.zeros((r, r), dtype=torch.complex128, device=device)
                for c_k, q_k in zip(coeffs, basis_mats, strict=True):
                    x_cand = x_cand + float(c_k) * q_k
                s_x = batched_cpu_linalg(torch.linalg.svdvals, x_cand)
                if float(s_x[-1].item()) <= 1e-8 * max(1.0, float(s_x[0].item())):
                    continue
                r_cand = stable_polar_orthonormalize(
                    x_cand, min_sv=1e-12, label="joint_intertwiner"
                )
                u_err = max(
                    float(
                        torch.linalg.matrix_norm(
                            r_cand.mH @ d2_t @ r_cand - d1_t, ord="fro"
                        ).item()
                    )
                    / scale
                    for d1_t, d2_t in zip(rho1, rho2, strict=True)
                )
                tr_err = (
                    float(
                        torch.linalg.matrix_norm(
                            r_cand.mH @ t2 @ r_cand.conj() - t1, ord="fro"
                        ).item()
                    )
                    / scale
                )
                tot_err = max(u_err, tr_err)
                if tot_err < best_err:
                    best_err = tot_err
                    best_r = r_cand
                if tot_err <= tol_f:
                    break
            if best_r is None or best_err > tol_f:
                raise ValueError(
                    "Failed to construct a joint unitary+antiunitary representation alignment "
                    f"(best residual={best_err:.3e} > tol={tol_f:.3e})."
                )
            v2_aligned = v2 @ best_r
        else:
            # Antiunitary-only alignment: find Q with Q^H t2 Q* = t1.
            u_anti = antiunitary_intertwiner(t2, t1, tol=tol_f).data.to(
                dtype=torch.complex128, device=device
            )
            v2_aligned = v2 @ u_anti.mH
            t2_post = v2_aligned.mH @ u_tr @ v2_aligned.conj()
            tr_err = (
                float(torch.linalg.matrix_norm(t2_post - t1, ord="fro").item()) / scale
            )
            if tr_err > tol_f:
                raise ValueError(
                    f"Antiunitary alignment failed verification (residual={tr_err:.3e} > tol={tol_f:.3e})."
                )
    else:
        if ops_c:
            r_mat = unitary_intertwiner(rho1, rho2, seed=seed, tol=tol_f).data.to(
                dtype=torch.complex128, device=device
            )
        else:
            r_mat = torch.eye(r, dtype=torch.complex128, device=device)
        v2_aligned = v2 @ r_mat

    return Tensor(
        data=v2_aligned.to(dtype=out_dtype),
        dims=(v1_t.dims[0], v2_t.dims[1]),
    )


# ---------------------------------------------------------------------------
# 3. Symmetry-Preserving Polar, QR, SVD, and Orthogonal Complement
# ---------------------------------------------------------------------------


def _symmetrize_bloch_frame_data(
    frame: Tensor[Any],
    action: BoundMagneticAction,
    sewings: Sequence[Tensor[Any]] | None,
    *,
    symmetrize: bool,
    min_gap: float = 1e-6,
    min_sv: float = 1e-12,
) -> tuple[torch.Tensor, Any, torch.dtype]:
    frame_al = _align_bloch_frame(frame, action, "frame")
    orig_dtype = frame_al.data.dtype
    if not symmetrize:
        return frame_al.data.to(dtype=torch.complex128), frame_al.dims[2], orig_dtype

    if sewings is not None:
        avg = action.average_frame(
            frame_al,
            sewings,
            orthonormalize=False,
            check_rank=True,
            min_sv=max(min_sv, 1e-12),
        )
        return avg.data.to(dtype=torch.complex128), frame_al.dims[2], orig_dtype

    # Without explicit target sewings, extract the EXACT G-equivariant rank-r spectral
    # subspace Q_s of the group-averaged projector via action.average_subspace (which
    # validates spectral gap), then project A onto col(Q_s): A_s = Q_s (Q_s^H A).
    a_work = frame_al.data.to(dtype=torch.complex128)
    r = int(a_work.shape[2])
    if r == 0 or int(a_work.shape[0]) == 0:
        return a_work, frame_al.dims[2], orig_dtype
    q_init = stable_polar_orthonormalize(
        a_work, min_sv=max(min_sv, 1e-12), label="frame"
    )
    q_init_t = Tensor(data=q_init, dims=frame_al.dims)
    q_sym_t = action.average_subspace(
        q_init_t, min_gap=min_gap, check_orthonormal=False
    )
    q_s = q_sym_t.data.to(device=a_work.device, dtype=torch.complex128)
    a_sym = torch.matmul(q_s, torch.matmul(q_s.mH, a_work))
    with torch.no_grad():
        svals = batched_cpu_linalg(torch.linalg.svdvals, a_sym)
        s_min = float(svals.amin().item()) if svals.numel() else 0.0
    sv_thresh = max(min_sv, 1e-12)
    if not math.isfinite(s_min) or s_min <= sv_thresh:
        raise ValueError(
            "Projected frame collapsed or became rank-deficient on the symmetrized "
            f"spectral subspace (min singular value {s_min:.3e} <= threshold {sv_thresh:.3e})."
        )
    return a_sym, frame_al.dims[2], orig_dtype


def symmetry_preserving_polar(
    frame: Tensor[Any],
    action: BoundMagneticAction,
    sewings: Sequence[Tensor[Any]] | None = None,
    *,
    symmetrize: bool = True,
    return_factor: bool = False,
    min_gap: float = 1e-6,
    sym_tol: float = 1e-6,
) -> Tensor[Any] | tuple[Tensor[Any], Tensor[Any]]:
    r"""Symmetry-preserving polar orthonormalization :math:`A = Q H` on a Bloch frame.

    Distinguishes two symmetry contracts:

    - **Frame covariance** (``sewings`` :math:`\{B_g(q)\}` provided): averages
      :math:`A` over ``action`` before computing :math:`Q = A (A^\dagger A)^{-1/2}`,
      guaranteeing exact column-basis covariance
      :math:`U_g(q) Q(q)^{(*)} = Q(gq) B_g(q)` and preserving autograd via the
      shared Sylvester polar backward.
    - **Subspace equivariance** (``sewings=None``): extracts the exact leading
      rank-:math:`r` spectral subspace :math:`Q_s` of the averaged projector
      via :meth:`~qten.pointgroups.magnetic.BoundMagneticAction.average_subspace`,
      projects :math:`A_s = Q_s (Q_s^\dagger A)`, and polar-orthonormalizes
      :math:`A_s` so :math:`Q Q^\dagger = Q_s Q_s^\dagger` is strictly
      :math:`G`-equivariant.
    """
    tol_sym = validate_nonneg_finite(sym_tol, "sym_tol")
    a_work, band_dim, orig_dtype = _symmetrize_bloch_frame_data(
        frame, action, sewings, symmetrize=symmetrize, min_gap=min_gap
    )
    out_dtype = _complex_dtype(orig_dtype)
    q_work = stable_polar_orthonormalize(
        a_work, min_sv=1e-12, label="symmetry_preserving_polar"
    )
    q_t = Tensor(
        data=q_work.to(dtype=out_dtype),
        dims=(action.momentum_space, action.orbital_space, band_dim),
    )
    if symmetrize and int(q_work.shape[0]) > 0 and int(q_work.shape[2]) > 0:
        with torch.no_grad():
            res = (
                _scalar_residual(action.frame_residual(q_t, sewings))
                if sewings is not None
                else _scalar_residual(action.subspace_residual(q_t))
            )
        if not math.isfinite(res) or res > tol_sym:
            raise ValueError(
                f"symmetry_preserving_polar output violated symmetry contract (residual={res:.3e} > tol={tol_sym:.3e})."
            )
    if not return_factor:
        return q_t
    h_work = torch.matmul(q_work.mH, a_work)
    h_work = 0.5 * (h_work + h_work.mH)
    h_t = Tensor(
        data=h_work.to(dtype=out_dtype),
        dims=(action.momentum_space, band_dim, band_dim),
    )
    return q_t, h_t


def symmetry_preserving_qr(
    frame: Tensor[Any],
    action: BoundMagneticAction,
    sewings: Sequence[Tensor[Any]] | None = None,
    *,
    mode: Literal["qr", "polar"] = "qr",
    symmetrize: bool = True,
    min_gap: float = 1e-6,
    sym_tol: float = 1e-6,
) -> tuple[Tensor[Any], Tensor[Any]]:
    r"""Symmetry-preserving QR / polar-QR factorization :math:`A = Q R` on a Bloch frame.

    - ``mode="qr"`` (**subspace equivariance**): projects ``frame`` onto the
      exact :math:`G`-equivariant spectral subspace (or averages under
      ``sewings`` if supplied) and performs positive-diagonal canonical QR so
      the column subspace :math:`Q Q^\dagger` is strictly :math:`G`-equivariant.
      Note: upper-triangular QR does **not** in general preserve an arbitrary
      non-triangular column representation :math:`B_g(q)` on individual columns;
      use ``mode="polar"`` for exact frame covariance under target ``sewings``.
    - ``mode="polar"`` (**frame covariance** when ``sewings`` is provided):
      returns the polar factorization :math:`A = Q H` with Hermitian
      positive-semidefinite :math:`R = H = Q^\dagger A`.
    """
    if mode not in ("qr", "polar"):
        raise ValueError(f"mode must be 'qr' or 'polar', got {mode!r}.")
    if mode == "polar":
        res = symmetry_preserving_polar(
            frame,
            action,
            sewings,
            symmetrize=symmetrize,
            return_factor=True,
            min_gap=min_gap,
            sym_tol=sym_tol,
        )
        assert isinstance(res, tuple)
        return res

    tol_sym = validate_nonneg_finite(sym_tol, "sym_tol")
    a_work, band_dim, orig_dtype = _symmetrize_bloch_frame_data(
        frame, action, sewings, symmetrize=symmetrize, min_gap=min_gap
    )
    out_dtype = _complex_dtype(orig_dtype)
    q_raw, r_raw = batched_cpu_linalg(
        lambda x: torch.linalg.qr(x, mode="reduced"), a_work
    )
    # Canonicalize diagonal of R to positive real numbers so QR is unique on full-rank frames.
    diag_r = torch.diagonal(r_raw, dim1=-2, dim2=-1)
    abs_diag = torch.abs(diag_r)
    safe_diag = torch.where(
        abs_diag > 1e-14, diag_r / abs_diag.clamp_min(1e-14), torch.ones_like(diag_r)
    )
    q_can = q_raw * safe_diag.unsqueeze(-2)
    r_can = safe_diag.conj().unsqueeze(-1) * r_raw
    r_dim = IndexSpace.linear(int(q_can.shape[-1]))
    q_t = Tensor(
        data=q_can.to(dtype=out_dtype),
        dims=(action.momentum_space, action.orbital_space, r_dim),
    )
    if symmetrize and int(q_can.shape[0]) > 0 and int(q_can.shape[2]) > 0:
        with torch.no_grad():
            res_sub = _scalar_residual(action.subspace_residual(q_t))
        if not math.isfinite(res_sub) or res_sub > tol_sym:
            raise ValueError(
                f"symmetry_preserving_qr output violated subspace symmetry (residual={res_sub:.3e} > tol={tol_sym:.3e})."
            )
    r_t = Tensor(
        data=r_can.to(dtype=out_dtype),
        dims=(action.momentum_space, r_dim, band_dim),
    )
    return q_t, r_t


def symmetry_preserving_svd(
    tensor: Tensor[Any],
    action: BoundMagneticAction,
    sewings: Sequence[Tensor[Any]] | None = None,
    *,
    symmetrize: bool = True,
    min_gap: float = 1e-6,
    sym_tol: float = 1e-6,
) -> tuple[Tensor[Any], Tensor[Any], Tensor[Any]]:
    r"""Symmetry-preserving reduced SVD :math:`M = U \operatorname{diag}(S) V^\dagger`.

    - For a square Bloch operator ``(k, orb, orb)`` with ``sewings=None``,
      symmetrizes via ``action.average_operator(tensor)`` before SVD so singular
      values are strictly :math:`G`-orbit-invariant and singular subspaces are
      :math:`G`-equivariant.
    - For a rectangular Bloch frame ``(k, orb, band)``, projects onto the exact
      :math:`G`-equivariant spectral subspace via ``average_subspace`` when
      ``sewings=None`` (guaranteeing :math:`U U^\dagger` is strictly
      :math:`G`-equivariant), or frame-averages via ``action.average_frame``
      when ``sewings`` is provided (so singular values are strictly
      :math:`G`-orbit-invariant and :math:`U V^\dagger` is frame-covariant).
    """
    tol_sym = validate_nonneg_finite(sym_tol, "sym_tol")
    if tensor.rank() != 3:
        raise ValueError(f"tensor must be rank-3, got rank {tensor.rank()}.")
    orig_dtype = tensor.data.dtype
    out_dtype = _complex_dtype(orig_dtype)
    real_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64

    is_square_op = (
        sewings is None
        and isinstance(tensor.dims[1], HilbertSpace)
        and isinstance(tensor.dims[2], HilbertSpace)
        and same_rays(tensor.dims[1], action.orbital_space)
        and same_rays(tensor.dims[2], action.orbital_space)
    )
    if is_square_op:
        op_al = _align_bloch_operator(tensor, action, "tensor")
        work = (
            action.average_operator(op_al, hermitize=False).data.to(
                dtype=torch.complex128
            )
            if symmetrize
            else op_al.data.to(dtype=torch.complex128)
        )
        right_dim: Any = action.orbital_space
    else:
        work, right_dim, _ = _symmetrize_bloch_frame_data(
            tensor, action, sewings, symmetrize=symmetrize, min_gap=min_gap
        )

    u_raw, s_raw, vh_raw = batched_cpu_linalg(
        lambda x: torch.linalg.svd(x, full_matrices=False), work
    )
    sv_dim = IndexSpace.linear(int(s_raw.shape[-1]))
    u_t = Tensor(
        data=u_raw.to(dtype=out_dtype),
        dims=(action.momentum_space, action.orbital_space, sv_dim),
    )
    if (
        symmetrize
        and not is_square_op
        and int(u_raw.shape[0]) > 0
        and int(u_raw.shape[2]) > 0
    ):
        with torch.no_grad():
            res_sub = _scalar_residual(action.subspace_residual(u_t))
        if not math.isfinite(res_sub) or res_sub > tol_sym:
            raise ValueError(
                f"symmetry_preserving_svd left subspace violated symmetry (residual={res_sub:.3e} > tol={tol_sym:.3e})."
            )
    s_t = Tensor(
        data=s_raw.to(dtype=real_dtype),
        dims=(action.momentum_space, sv_dim),
    )
    vh_t = Tensor(
        data=vh_raw.to(dtype=out_dtype),
        dims=(action.momentum_space, sv_dim, right_dim),
    )
    return u_t, s_t, vh_t


def symmetry_preserving_complement(
    subspace: Tensor[Any],
    action: BoundMagneticAction,
    *,
    outer: Tensor[Any] | None = None,
    sym_tol: float = 1e-6,
    chunk_size: int | None = None,
) -> Tensor[Any]:
    r"""Construct an orthonormal :math:`G`-equivariant orthogonal complement of ``subspace``.

    Computes the complement inside ``outer`` if given, otherwise inside the full
    ambient ``action.orbital_space``. Symmetrizes the complement projector
    :math:`P_\perp = P_{\mathrm{outer}} - P_{\mathrm{sub}}` over ``action`` and
    extracts its unit-eigenvalue eigenspace so the returned frame satisfies
    :math:`W_\perp^\dagger W_\perp = I`, :math:`W^\dagger W_\perp = 0`, and
    ``action.subspace_residual(W_perp) < 1e-12``.
    """
    tol_f = validate_nonneg_finite(sym_tol, "sym_tol")
    sub_al = _align_bloch_frame(subspace, action, "subspace")
    out_dtype = _complex_dtype(sub_al.data.dtype)
    n_k, n_orb, r_sub = (
        int(sub_al.data.shape[0]),
        int(sub_al.data.shape[1]),
        int(sub_al.data.shape[2]),
    )
    device = action._device

    sub_res = _scalar_residual(action.subspace_residual(sub_al))
    if sub_res > tol_f:
        raise ValueError(
            f"subspace is not symmetry-equivariant (subspace_residual={sub_res:.3e} > sym_tol={tol_f:.3e})."
        )

    sub_work = stable_polar_orthonormalize(
        sub_al.data.to(device=device, dtype=torch.complex128),
        min_sv=1e-12,
        label="subspace",
    )
    p_sub = torch.matmul(sub_work, sub_work.mH)

    if outer is not None:
        outer_al = _align_bloch_frame(outer, action, "outer")
        out_res = _scalar_residual(action.subspace_residual(outer_al))
        if out_res > tol_f:
            raise ValueError(
                f"outer is not symmetry-equivariant (subspace_residual={out_res:.3e} > sym_tol={tol_f:.3e})."
            )
        r_outer = int(outer_al.data.shape[2])
        if r_sub > r_outer:
            raise ValueError(f"subspace rank {r_sub} exceeds outer rank {r_outer}.")
        outer_work = stable_polar_orthonormalize(
            outer_al.data.to(device=device, dtype=torch.complex128),
            min_sv=1e-12,
            label="outer",
        )
        # Verify subspace is contained in outer.
        leak = float(
            torch.linalg.matrix_norm(
                sub_work
                - torch.matmul(outer_work, torch.matmul(outer_work.mH, sub_work)),
                ord="fro",
            )
            .amax()
            .item()
        )
        if leak > max(tol_f, 1e-6) * math.sqrt(float(max(r_sub, 1))):
            raise ValueError(
                f"subspace is not contained in outer (max leakage={leak:.3e})."
            )
        p_outer = torch.matmul(outer_work, outer_work.mH)
        r_comp = r_outer - r_sub
    else:
        p_outer = (
            torch.eye(n_orb, dtype=torch.complex128, device=device)
            .unsqueeze(0)
            .expand(n_k, -1, -1)
        )
        r_comp = n_orb - r_sub

    if r_comp == 0:
        return Tensor(
            data=torch.empty((n_k, n_orb, 0), dtype=out_dtype, device=device),
            dims=(action.momentum_space, action.orbital_space, IndexSpace.linear(0)),
        )

    p_comp_raw = Tensor(
        data=p_outer - p_sub,
        dims=(action.momentum_space, action.orbital_space, action.orbital_space),
    )
    p_comp = action.average_operator(p_comp_raw, hermitize=True).data.to(
        dtype=torch.complex128
    )

    step = n_k if chunk_size is None else max(1, int(chunk_size))
    comp_out = torch.empty((n_k, n_orb, r_comp), dtype=torch.complex128, device=device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        evals, evecs = batched_cpu_linalg(torch.linalg.eigh, p_comp[k0:k1])
        top_vals = evals[:, -r_comp:]
        if float(torch.min(top_vals).item()) < 0.5:
            raise ValueError(
                "Complement projector failed clean rank separation "
                f"(min top eigenvalue={float(torch.min(top_vals).item()):.3e})."
            )
        comp_out[k0:k1] = evecs[:, :, -r_comp:]

    return Tensor(
        data=comp_out.to(dtype=out_dtype),
        dims=(action.momentum_space, action.orbital_space, IndexSpace.linear(r_comp)),
    )


# ---------------------------------------------------------------------------
# 4. Symmetry-Constrained Stiefel & Grassmann Manifold Optimization
# ---------------------------------------------------------------------------


def symmetrize_stiefel_tangent(
    frame: Tensor[Any],
    euclidean_grad: Tensor[Any],
    action: BoundMagneticAction,
    sewings: Sequence[Tensor[Any]],
) -> Tensor[Any]:
    r"""Project an ambient gradient ``euclidean_grad`` onto the :math:`G`-equivariant
    Stiefel tangent space at ``frame``:
    :math:`Z = E - W \frac{W^\dagger E + E^\dagger W}{2}`, followed by equivariant
    group averaging with ``sewings``.
    """
    w_al = _align_bloch_frame(frame, action, "frame")
    e_al = _align_bloch_frame(euclidean_grad, action, "euclidean_grad")
    if w_al.data.shape != e_al.data.shape:
        raise ValueError(
            f"frame shape {tuple(w_al.data.shape)} != euclidean_grad shape {tuple(e_al.data.shape)}."
        )
    out_dtype = _complex_dtype(torch.promote_types(w_al.data.dtype, e_al.data.dtype))
    w = w_al.data.to(dtype=torch.complex128)
    e = e_al.data.to(dtype=torch.complex128)
    sym_we = 0.5 * (torch.matmul(w.mH, e) + torch.matmul(e.mH, w))
    z_st = e - torch.matmul(w, sym_we)
    z_t = Tensor(data=z_st, dims=w_al.dims)
    z_sym = action.average_frame(z_t, sewings, orthonormalize=False, check_rank=False)
    return Tensor(data=z_sym.data.to(dtype=out_dtype), dims=w_al.dims)


def symmetrize_grassmann_tangent(
    frame: Tensor[Any],
    euclidean_grad: Tensor[Any],
    action: BoundMagneticAction,
    *,
    outer: Tensor[Any] | None = None,
    sewings: Sequence[Tensor[Any]] | None = None,
) -> Tensor[Any]:
    r"""Project ``euclidean_grad`` onto the :math:`G`-equivariant horizontal Grassmann
    tangent space at ``frame``: :math:`Z = (P_{\mathrm{outer}} - W W^\dagger) E`,
    averaged using the induced (or caller-supplied) sewings of ``frame``.
    """
    w_al = _align_bloch_frame(frame, action, "frame")
    e_al = _align_bloch_frame(euclidean_grad, action, "euclidean_grad")
    if w_al.data.shape != e_al.data.shape:
        raise ValueError(
            f"frame shape {tuple(w_al.data.shape)} != euclidean_grad shape {tuple(e_al.data.shape)}."
        )
    out_dtype = _complex_dtype(torch.promote_types(w_al.data.dtype, e_al.data.dtype))
    w = w_al.data.to(dtype=torch.complex128)
    e = e_al.data.to(dtype=torch.complex128)
    if outer is not None:
        f_al = _align_bloch_frame(outer, action, "outer")
        require_finite_tensor(f_al.data, "outer")
        f = f_al.data.to(dtype=torch.complex128)
        r_out = int(f.shape[-1])
        r_w = int(w.shape[-1])
        if r_out < r_w:
            raise ValueError(f"outer rank ({r_out}) must be >= frame rank ({r_w}).")
        if r_out > 0 and int(f.shape[0]) > 0:
            eye_f = torch.eye(r_out, dtype=torch.complex128, device=f.device).unsqueeze(
                0
            )
            f_orth_err = float(
                torch.linalg.matrix_norm(f.mH @ f - eye_f, ord="fro").amax().item()
            )
            if not math.isfinite(f_orth_err) or f_orth_err > 1e-6:
                raise ValueError(
                    f"outer frame must have orthonormal columns (max ||F^H F - I||_F={f_orth_err:.3e})."
                )
        e_in = torch.matmul(f, torch.matmul(f.mH, e))
    else:
        e_in = e
    z_gr = e_in - torch.matmul(w, torch.matmul(w.mH, e_in))
    eff_sewings = (
        list(sewings)
        if sewings is not None
        else [action.induced_sewing(w_al, g) for g in range(action.order)]
    )
    z_t = Tensor(data=z_gr, dims=w_al.dims)
    z_sym = action.average_frame(
        z_t, eff_sewings, orthonormalize=False, check_rank=False
    )
    # Re-project horizontally to cancel 1e-16 numerical drift along W.
    z_sym_d = z_sym.data.to(dtype=torch.complex128)
    z_sym_d = z_sym_d - torch.matmul(w, torch.matmul(w.mH, z_sym_d))
    return Tensor(data=z_sym_d.to(dtype=out_dtype), dims=w_al.dims)


class ManifoldOptResult(TypedDict):
    """Structured result returned by symmetric Stiefel / Grassmann optimizers."""

    frame: Tensor[Any]
    loss_before: float
    loss_after: float
    loss_history: tuple[float, ...]
    converged: bool
    iterations: int
    final_grad_norm: float
    max_orth_error: float
    max_symmetry_residual: float


def _eval_loss_and_egrad(
    objective: Callable[[Tensor[Any]], Tensor[Any] | torch.Tensor],
    w_data: torch.Tensor,
    dims: tuple[Any, ...],
) -> tuple[float, torch.Tensor]:
    w_param = w_data.detach().clone().requires_grad_(True)
    w_t = Tensor(data=w_param, dims=dims)
    val = objective(w_t)
    loss_t = val.data if isinstance(val, Tensor) else val
    if loss_t.numel() != 1:
        raise ValueError(
            f"objective must return a scalar loss, got shape {tuple(loss_t.shape)}."
        )
    if loss_t.is_complex():
        loss_t = loss_t.real
    grad_w = torch.autograd.grad(loss_t, w_param)[0]
    # PyTorch autograd returns Wirtinger conjugate gradient (dL/dW*), which equals
    # Euclidean gradient E such that dL = Re Tr(E^H dW) when W is complex!
    return float(loss_t.detach().item()), grad_w.detach()


def optimize_stiefel_symmetric(
    initial_frame: Tensor[Any],
    action: BoundMagneticAction,
    sewings: Sequence[Tensor[Any]],
    objective: Callable[[Tensor[Any]], Tensor[Any] | torch.Tensor],
    *,
    max_iter: int = 100,
    step_size: float = 0.5,
    grad_tol: float = 1e-7,
    armijo_c: float = 1e-4,
    max_backtrack: int = 16,
    sym_tol: float = 1e-6,
) -> ManifoldOptResult:
    """Minimize a smooth real scalar ``objective(W)`` over the symmetry-constrained Stiefel manifold.

    Preserves exact orthonormality and exact frame equivariance
    :math:`U_g(q) W(q)^{(*)} = W(gq) B_g(q)` at every iteration via equivariant
    tangent projection and polar retraction with Armijo backtracking.
    """
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError(f"max_iter must be a non-negative integer, got {max_iter!r}.")
    if (
        isinstance(max_backtrack, bool)
        or not isinstance(max_backtrack, int)
        or max_backtrack < 1
    ):
        raise ValueError(
            f"max_backtrack must be a positive integer, got {max_backtrack!r}."
        )
    step_f = validate_pos_finite(step_size, "step_size")
    grad_tol_f = validate_nonneg_finite(grad_tol, "grad_tol")
    armijo_f = validate_pos_finite(armijo_c, "armijo_c")
    if armijo_f >= 1.0:
        raise ValueError(f"armijo_c must lie in (0, 1), got {armijo_c!r}.")
    sym_tol_f = validate_nonneg_finite(sym_tol, "sym_tol")

    w_al = _align_bloch_frame(initial_frame, action, "initial_frame")
    require_finite_tensor(w_al.data, "initial_frame")
    orig_dtype = w_al.data.dtype
    out_dtype = _complex_dtype(orig_dtype)
    dims = w_al.dims
    n_k = int(w_al.data.shape[0])

    # Project initial frame cleanly onto the equivariant Stiefel manifold.
    w_cur = symmetry_preserving_polar(w_al, action, sewings, symmetrize=True)
    assert isinstance(w_cur, Tensor)
    w_data = w_cur.data.to(dtype=torch.complex128)
    init_res = action.frame_residual(Tensor(data=w_data, dims=dims), sewings)
    if not math.isfinite(init_res) or init_res > sym_tol_f:
        raise ValueError(
            f"Projected initial_frame failed symmetry check (frame_residual={init_res:.3e} > sym_tol={sym_tol_f:.3e})."
        )

    loss_cur, egrad = _eval_loss_and_egrad(objective, w_data, dims)
    loss_before = loss_cur
    history: list[float] = [loss_cur]
    alpha = step_f
    converged = False
    iters_done = 0
    grad_norm = 0.0

    for it in range(max_iter):
        z_t = symmetrize_stiefel_tangent(
            Tensor(data=w_data, dims=dims),
            Tensor(data=egrad, dims=dims),
            action,
            sewings,
        )
        z = z_t.data.to(dtype=torch.complex128)
        grad_norm = math.sqrt(
            float((z.conj() * z).real.sum().item()) / float(max(n_k, 1))
        )
        if grad_norm <= grad_tol_f:
            converged = True
            break

        # Directional derivative <egrad, -z> = -Re Tr(z^H z)
        gn_sq_raw = float((z.conj() * z).real.sum().item())
        accepted = False
        cur_alpha = alpha
        for _ in range(max_backtrack):
            w_try = stable_polar_orthonormalize(
                w_data - cur_alpha * z, min_sv=1e-12, label="stiefel_retract"
            )
            with torch.no_grad():
                val_try = objective(Tensor(data=w_try, dims=dims))
                l_try = val_try.data if isinstance(val_try, Tensor) else val_try
                loss_try = float((l_try.real if l_try.is_complex() else l_try).item())
            if (
                math.isfinite(loss_try)
                and loss_try <= loss_cur - armijo_f * cur_alpha * gn_sq_raw
            ):
                w_data = w_try
                loss_cur = loss_try
                history.append(loss_cur)
                alpha = min(2.0, cur_alpha * 1.25)
                accepted = True
                break
            cur_alpha *= 0.5

        iters_done = it + 1
        if not accepted:
            break
        loss_cur, egrad = _eval_loss_and_egrad(objective, w_data, dims)

    # Evaluate final telemetry and convergence directly on the actual returned frame.
    out_frame = Tensor(data=w_data.to(dtype=out_dtype), dims=dims)
    w_eval = out_frame.data.to(dtype=torch.complex128)
    loss_after, egrad_fin = _eval_loss_and_egrad(objective, w_eval, dims)
    z_fin = symmetrize_stiefel_tangent(
        Tensor(data=w_eval, dims=dims),
        Tensor(data=egrad_fin, dims=dims),
        action,
        sewings,
    ).data.to(dtype=torch.complex128)
    grad_norm = math.sqrt(
        float((z_fin.conj() * z_fin).real.sum().item()) / float(max(n_k, 1))
    )
    converged = math.isfinite(grad_norm) and grad_norm <= grad_tol_f

    eye_r = torch.eye(
        int(w_eval.shape[-1]), dtype=torch.complex128, device=w_eval.device
    ).unsqueeze(0)
    orth_err = float(
        torch.linalg.matrix_norm(w_eval.mH @ w_eval - eye_r, ord="fro").amax().item()
    )
    sym_res = action.frame_residual(out_frame, sewings)
    return {
        "frame": out_frame,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "loss_history": tuple(history),
        "converged": converged,
        "iterations": iters_done,
        "final_grad_norm": grad_norm,
        "max_orth_error": orth_err,
        "max_symmetry_residual": sym_res,
    }


def optimize_grassmann_symmetric(
    initial_frame: Tensor[Any],
    action: BoundMagneticAction,
    objective: Callable[[Tensor[Any]], Tensor[Any] | torch.Tensor],
    *,
    outer: Tensor[Any] | None = None,
    max_iter: int = 100,
    step_size: float = 0.5,
    grad_tol: float = 1e-7,
    armijo_c: float = 1e-4,
    max_backtrack: int = 16,
    sym_tol: float = 1e-6,
) -> ManifoldOptResult:
    """Minimize a gauge-invariant real scalar ``objective(W)`` over the symmetry-constrained Grassmann manifold.

    Preserves exact orthonormality, optional ``outer`` containment, and exact
    subspace equivariance ``action.subspace_residual(W) < 1e-12`` at every step.
    """
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError(f"max_iter must be a non-negative integer, got {max_iter!r}.")
    if (
        isinstance(max_backtrack, bool)
        or not isinstance(max_backtrack, int)
        or max_backtrack < 1
    ):
        raise ValueError(
            f"max_backtrack must be a positive integer, got {max_backtrack!r}."
        )
    step_f = validate_pos_finite(step_size, "step_size")
    grad_tol_f = validate_nonneg_finite(grad_tol, "grad_tol")
    armijo_f = validate_pos_finite(armijo_c, "armijo_c")
    if armijo_f >= 1.0:
        raise ValueError(f"armijo_c must lie in (0, 1), got {armijo_c!r}.")
    sym_tol_f = validate_nonneg_finite(sym_tol, "sym_tol")

    w_al = _align_bloch_frame(initial_frame, action, "initial_frame")
    require_finite_tensor(w_al.data, "initial_frame")
    outer_al = _align_bloch_frame(outer, action, "outer") if outer is not None else None
    orig_dtype = w_al.data.dtype
    out_dtype = _complex_dtype(orig_dtype)
    dims = w_al.dims
    n_k = int(w_al.data.shape[0])

    if outer_al is not None:
        require_finite_tensor(outer_al.data, "outer")
        f_d = outer_al.data.to(dtype=torch.complex128)
        r_out = int(f_d.shape[-1])
        r_w = int(w_al.data.shape[-1])
        if r_out < r_w:
            raise ValueError(
                f"outer rank ({r_out}) must be >= initial_frame rank ({r_w})."
            )
        if r_out > 0 and n_k > 0:
            eye_f = torch.eye(
                r_out, dtype=torch.complex128, device=f_d.device
            ).unsqueeze(0)
            f_orth_err = float(
                torch.linalg.matrix_norm(f_d.mH @ f_d - eye_f, ord="fro").amax().item()
            )
            if not math.isfinite(f_orth_err) or f_orth_err > max(sym_tol_f, 1e-6):
                raise ValueError(
                    f"outer frame must have orthonormal columns (max ||F^H F - I||_F={f_orth_err:.3e})."
                )
        outer_sym_res = _scalar_residual(action.subspace_residual(outer_al))
        if not math.isfinite(outer_sym_res) or outer_sym_res > sym_tol_f:
            raise ValueError(
                f"outer frame failed subspace equivariance check (residual={outer_sym_res:.3e} > sym_tol={sym_tol_f:.3e})."
            )

    # Project initial frame onto the G-equivariant Grassmann manifold.
    w_pol = symmetry_preserving_polar(w_al, action, None, symmetrize=True)
    assert isinstance(w_pol, Tensor)
    w_data = w_pol.data.to(dtype=torch.complex128)
    if outer_al is not None:
        f_d = outer_al.data.to(dtype=torch.complex128)
        w_in = torch.matmul(f_d, torch.matmul(f_d.mH, w_data))
        outer_leak = float(
            torch.linalg.matrix_norm(w_data - w_in, ord="fro").amax().item()
        )
        if not math.isfinite(outer_leak) or outer_leak > max(sym_tol_f, 1e-6):
            raise ValueError(
                f"initial_frame is not contained in outer subspace (max leakage={outer_leak:.3e})."
            )
        w_data = stable_polar_orthonormalize(w_in, min_sv=1e-12, label="grassmann_init")
    init_res = _scalar_residual(
        action.subspace_residual(Tensor(data=w_data, dims=dims))
    )
    if not math.isfinite(init_res) or init_res > sym_tol_f:
        raise ValueError(
            f"Projected initial_frame failed subspace equivariance check (residual={init_res:.3e} > sym_tol={sym_tol_f:.3e})."
        )

    loss_cur, egrad = _eval_loss_and_egrad(objective, w_data, dims)
    loss_before = loss_cur
    history: list[float] = [loss_cur]
    alpha = step_f
    converged = False
    iters_done = 0
    grad_norm = 0.0

    for it in range(max_iter):
        z_t = symmetrize_grassmann_tangent(
            Tensor(data=w_data, dims=dims),
            Tensor(data=egrad, dims=dims),
            action,
            outer=outer_al,
        )
        z = z_t.data.to(dtype=torch.complex128)
        grad_norm = math.sqrt(
            float((z.conj() * z).real.sum().item()) / float(max(n_k, 1))
        )
        if grad_norm <= grad_tol_f:
            converged = True
            break

        gn_sq_raw = float((z.conj() * z).real.sum().item())
        accepted = False
        cur_alpha = alpha
        for _ in range(max_backtrack):
            w_try = stable_polar_orthonormalize(
                w_data - cur_alpha * z, min_sv=1e-12, label="grassmann_retract"
            )
            with torch.no_grad():
                val_try = objective(Tensor(data=w_try, dims=dims))
                l_try = val_try.data if isinstance(val_try, Tensor) else val_try
                loss_try = float((l_try.real if l_try.is_complex() else l_try).item())
            if (
                math.isfinite(loss_try)
                and loss_try <= loss_cur - armijo_f * cur_alpha * gn_sq_raw
            ):
                w_data = w_try
                loss_cur = loss_try
                history.append(loss_cur)
                alpha = min(2.0, cur_alpha * 1.25)
                accepted = True
                break
            cur_alpha *= 0.5

        iters_done = it + 1
        if not accepted:
            break
        loss_cur, egrad = _eval_loss_and_egrad(objective, w_data, dims)

    # Evaluate final telemetry and convergence directly on the actual returned frame.
    out_frame = Tensor(data=w_data.to(dtype=out_dtype), dims=dims)
    w_eval = out_frame.data.to(dtype=torch.complex128)
    loss_after, egrad_fin = _eval_loss_and_egrad(objective, w_eval, dims)
    z_fin = symmetrize_grassmann_tangent(
        Tensor(data=w_eval, dims=dims),
        Tensor(data=egrad_fin, dims=dims),
        action,
        outer=outer_al,
    ).data.to(dtype=torch.complex128)
    grad_norm = math.sqrt(
        float((z_fin.conj() * z_fin).real.sum().item()) / float(max(n_k, 1))
    )
    converged = math.isfinite(grad_norm) and grad_norm <= grad_tol_f

    eye_r = torch.eye(
        int(w_eval.shape[-1]), dtype=torch.complex128, device=w_eval.device
    ).unsqueeze(0)
    orth_err = float(
        torch.linalg.matrix_norm(w_eval.mH @ w_eval - eye_r, ord="fro").amax().item()
    )
    sym_res = _scalar_residual(action.subspace_residual(out_frame))
    return {
        "frame": out_frame,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "loss_history": tuple(history),
        "converged": converged,
        "iterations": iters_done,
        "final_grad_norm": grad_norm,
        "max_orth_error": orth_err,
        "max_symmetry_residual": sym_res,
    }


__all__ = [
    "FrobeniusSchurType",
    "IsotypicBlock",
    "IsotypicDecomposition",
    "ManifoldOptResult",
    "SymmetryAdaptedBasis",
    "align_representation_basis",
    "antiunitary_intertwiner",
    "classify_frobenius_schur_structure",
    "irrep_projector",
    "isotypic_decomposition",
    "optimize_grassmann_symmetric",
    "optimize_stiefel_symmetric",
    "symmetry_adapted_basis",
    "symmetry_preserving_complement",
    "symmetry_preserving_polar",
    "symmetry_preserving_qr",
    "symmetry_preserving_svd",
    "symmetrize_grassmann_tangent",
    "symmetrize_stiefel_tangent",
    "unitary_intertwiner",
]
