"""Band occupation counting, window selection, and bipartite entanglement entropy."""

import math
import numpy as np
import torch
from typing import (
    Callable,
    Dict,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)
from ..geometries import ReciprocalLattice
from ..linalg import eigh
from ..linalg._numerics import require_finite_tensor, validate_nonneg_finite
from ..linalg.tensors import Tensor
from ..precision import get_precision_config
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumSpace,
    StateSpace,
    same_rays,
)


def bandcounts(tensor: Tensor) -> Tensor:
    r"""
    Count nonzero columns in each momentum-sector matrix.

    The input tensor is expected to have dimensions
    `(MomentumSpace, HilbertSpace, StateSpace)`. For each momentum sector, the
    trailing two axes are treated as a matrix with rows labelled by the
    [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] axis and
    columns labelled by the trailing
    [`StateSpace`][qten.symbolics.state_space.StateSpace] axis. A column is
    counted if any entry in that column is nonzero.

    Parameters
    ----------
    tensor : Tensor
        Rank-3 tensor with dimensions `(MomentumSpace, HilbertSpace,
        StateSpace)`.

    Returns
    -------
    Tensor
        Integer-valued tensor with dimensions `(MomentumSpace,)` whose entries
        are the nonzero-column counts of the corresponding momentum blocks.

    Raises
    ------
    ValueError
        If `tensor` is not rank 3.
    TypeError
        If the tensor axes are not `MomentumSpace`, `HilbertSpace`, and
        `StateSpace`, respectively.
    """
    if tensor.rank() != 3:
        raise ValueError(
            f"Input tensor must be of rank 3, but has rank {tensor.rank()}"
        )
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError("The first dimension of the tensor must be a MomentumSpace.")
    if not isinstance(tensor.dims[1], HilbertSpace):
        raise TypeError("The second dimension of the tensor must be a HilbertSpace.")
    if not isinstance(tensor.dims[2], StateSpace):
        raise TypeError("The third dimension of the tensor must be a StateSpace.")

    kspace = cast(MomentumSpace, tensor.dims[0])
    nonzero_columns = torch.any(tensor.data != 0, dim=1)
    counts = nonzero_columns.sum(dim=1, dtype=torch.int64)
    return Tensor(data=counts, dims=(kspace,))


def _validate_band_matrix_tensor(
    tensor: Tensor, func_name: str
) -> tuple[MomentumSpace, HilbertSpace]:
    if tensor.rank() != 3:
        raise ValueError(
            f"{func_name} requires a rank-3 tensor with dims "
            f"(MomentumSpace, HilbertSpace, HilbertSpace), got rank {tensor.rank()}."
        )
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError(
            f"{func_name} requires the first dimension to be a MomentumSpace."
        )
    if not isinstance(tensor.dims[1], HilbertSpace):
        raise TypeError(
            f"{func_name} requires the second dimension to be a HilbertSpace."
        )
    if not isinstance(tensor.dims[2], HilbertSpace):
        raise TypeError(
            f"{func_name} requires the third dimension to be a HilbertSpace."
        )

    return cast(MomentumSpace, tensor.dims[0]), cast(HilbertSpace, tensor.dims[1])


def _binary_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    clipped = probabilities.clamp(0.0, 1.0)
    zeros = torch.zeros((), dtype=clipped.dtype, device=clipped.device)
    p_log_p = torch.where(clipped > 0, clipped * torch.log(clipped), zeros)
    q = (1 - clipped).clamp(0.0, 1.0)
    q_log_q = torch.where(q > 0, q * torch.log(q), zeros)
    return -(p_log_p + q_log_q)


def von_neumann(
    tensor: Tensor, mode: Literal["sum", "mean", "per-k"] = "mean"
) -> Union[Tensor, float]:
    r"""
    Compute the free-fermion von Neumann entropy of a momentum-resolved band tensor.

    The input is interpreted as a family of single-particle correlation
    matrices `C(k)` with dimensions `(MomentumSpace, HilbertSpace,
    HilbertSpace)`. For each momentum sector, the spectrum
    `lambda_n(k)` is used to evaluate the binary entropy

    \(S(k) = -\sum_n [\lambda_n \log(\lambda_n) + (1-\lambda_n)\log(1-\lambda_n)]\).

    This vanishes exactly when every eigenvalue is `0` or `1`, which is the
    projector criterion for a pure Slater state.

    Parameters
    ----------
    tensor : Tensor
        Rank-3 tensor with dimensions `(MomentumSpace, HilbertSpace,
        HilbertSpace)`.
    mode : Literal["sum", "mean", "per-k"], default="mean"
        Reduction mode for the momentum-resolved entropy:
        - `"sum"` returns the total entropy over all momentum sectors.
        - `"mean"` returns the mean entropy over all momentum sectors.
        - `"per-k"` returns a rank-1 tensor with dims `(MomentumSpace,)`
          containing one entropy value per momentum.

    Returns
    -------
    Tensor | float
        Momentum-resolved entropy tensor if `mode="per-k"`, else the reduced
        entropy as a Python float.

    Raises
    ------
    ValueError
        If `mode` is not one of `"sum"`, `"mean"`, or `"per-k"`.
    """
    kspace, _ = _validate_band_matrix_tensor(tensor, "von_neumann")
    eigvals, _ = eigh(tensor)
    entropy = _binary_entropy(eigvals.data).sum(dim=1)
    per_k = Tensor(data=entropy, dims=(kspace,))
    if mode == "per-k":
        return per_k
    if mode == "mean":
        return float(per_k.data.mean().item())
    if mode == "sum":
        return float(per_k.data.sum().item())
    raise ValueError("von_neumann mode must be one of 'sum', 'mean', or 'per-k'.")


def assert_pure(
    tensor: Tensor, threshold: float = 1e-10, report_limit: int = 8
) -> None:
    r"""
    Assert that a momentum-resolved correlation tensor is pure at every momentum.

    Purity is checked through [`von_neumann()`][qten.bands.von_neumann]. A
    tensor is considered pure when every momentum-sector entropy is zero up to
    floating-point tolerance.

    Parameters
    ----------
    tensor : Tensor
        Rank-3 tensor with dimensions `(MomentumSpace, HilbertSpace,
        HilbertSpace)`.
    threshold : float, default=1e-10
        Maximum allowed von Neumann entropy per momentum sector. Momentum
        sectors with entropy larger than this threshold are reported as impure.
    report_limit : int, default=8
        Maximum number of violating momentum sectors to include in the error
        message.

    Raises
    ------
    ValueError
        If `threshold` is negative or `report_limit` is not a positive integer.
    AssertionError
        If one or more momentum sectors have nonzero entropy.
    """
    kspace, _ = _validate_band_matrix_tensor(tensor, "assert_pure")
    require_finite_tensor(tensor.data, "tensor")
    try:
        tol = validate_nonneg_finite(threshold, "threshold")
    except ValueError as exc:
        raise ValueError(
            f"assert_pure requires a non-negative threshold (got {threshold!r})."
        ) from exc
    if isinstance(report_limit, bool) or not isinstance(report_limit, int):
        raise TypeError("assert_pure requires report_limit to be an integer.")
    if report_limit <= 0:
        raise ValueError("assert_pure requires a positive report_limit.")

    entropy = cast(Tensor, von_neumann(tensor, mode="per-k"))
    violations = entropy.data > tol
    if not torch.any(violations):
        return

    bad_indices = torch.nonzero(violations, as_tuple=False).flatten()
    bad_count = int(bad_indices.numel())
    entropy_values = entropy.data[bad_indices]
    order = torch.argsort(entropy_values, descending=True)
    ranked = bad_indices[order]

    lines = [
        "Band tensor is not pure:",
        f"{bad_count} / {kspace.dim} momentum sectors have von Neumann entropy > {tol:.3e}.",
    ]

    if bad_count <= report_limit:
        lines.append("Violating momentum sectors:")
        for idx in ranked.tolist():
            k = kspace[int(idx)]
            value = float(entropy.data[idx].item())
            lines.append(f"  k[{idx}] = {k}: S = {value:.6e}")
    else:
        lines.append(
            f"Largest {min(report_limit, bad_count)} violating momentum sectors:"
        )
        for idx in ranked[:report_limit].tolist():
            k = kspace[int(idx)]
            value = float(entropy.data[idx].item())
            lines.append(f"  k[{idx}] = {k}: S = {value:.6e}")

    raise AssertionError("\n".join(lines))


def bandfillings(tensor: Tensor, frac: float) -> Tensor:
    r"""
    Return eigenvectors for occupied bands up to a filling fraction.

    The input tensor is expected to have dimensions
    `(MomentumSpace, HilbertSpace, HilbertSpace)`, where the
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] axis indexes
    momentum sectors and the two
    [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] axes form the
    Hamiltonian matrix at each momentum. The tensor is diagonalized at each
    momentum, then eigenvectors with energies below the global filling
    threshold are packed into an output
    [`IndexSpace`][qten.symbolics.state_space.IndexSpace].

    Mathematical convention
    -----------------------
    Each momentum block is diagonalized as \(H(k) V(k) = V(k) E(k)\), and the eigenvectors whose energies fall below the global filling threshold
    are retained. If `frac = f`, the target number of occupied states is

    \(N_{\mathrm{occ}} = \left\lfloor f\,N_k\,N_b \right\rfloor\), where \(N_k\) is the number of momentum sectors and \(N_b\) is the number
    of bands per sector. Degenerate states at the threshold are included
    together.

    Degenerate threshold behavior
    -----------------------------
    If one state in a degenerate set is filled, all states in that set are
    filled. The output index dimension is therefore the maximum number of filled
    states over all momentum sectors, and sectors with fewer filled states are
    padded with zeros.

    Parameters
    ----------
    tensor : Tensor
        Band-resolved tensor with dimensions
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    frac : float
        Filling fraction in the inclusive range `[0, 1]`.

    Returns
    -------
    Tensor
        Eigenvector tensor with dimensions `(MomentumSpace, HilbertSpace,
        IndexSpace)`. For each momentum sector, columns along `IndexSpace`
        contain the eigenvectors selected as filled. The `IndexSpace` size is
        the largest filled count among all momentum sectors; sectors with fewer
        filled bands are padded with zero columns.

    Raises
    ------
    TypeError
        If the tensor axes are not `MomentumSpace`, `HilbertSpace`, and
        `HilbertSpace`, respectively.
    ValueError
        If `tensor` is not rank 3. Also raised if `frac` is outside the
        inclusive range `[0, 1]`.
    """
    if tensor.rank() != 3:
        raise ValueError(
            f"Input tensor must be of rank 3, but has rank {tensor.rank()}"
        )
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError("The first dimension of the tensor must be a MomentumSpace.")
    if not isinstance(tensor.dims[1], HilbertSpace):
        raise TypeError("The second dimension of the tensor must be a HilbertSpace.")
    if not isinstance(tensor.dims[2], HilbertSpace):
        raise TypeError("The third dimension of the tensor must be a HilbertSpace.")
    if (
        isinstance(frac, bool)
        or not isinstance(frac, (int, float))
        or not math.isfinite(float(frac))
    ):
        raise ValueError(
            f"Filling fraction must be a finite real number in [0, 1], got {frac!r}"
        )
    frac_f = float(frac)
    if not (0.0 <= frac_f <= 1.0):
        raise ValueError(f"Filling fraction must be between 0 and 1, got {frac}")
    if tensor.data.dtype == torch.bool:
        raise TypeError("bandfillings does not accept boolean tensors.")
    require_finite_tensor(tensor.data, "bandfillings input")

    kspace = cast(MomentumSpace, tensor.dims[0])
    band_space = cast(HilbertSpace, tensor.dims[1])
    eigvals, eigvecs = eigh(tensor)

    nk, nbands = eigvals.data.shape
    total_states = nk * nbands
    target_fill = int(np.floor(frac_f * total_states + 1e-12))

    if target_fill <= 0:
        return Tensor(
            data=eigvecs.data[..., :0],
            dims=(kspace, band_space, IndexSpace.linear(0)),
        )
    if target_fill >= total_states:
        return Tensor(
            data=eigvecs.data,
            dims=(kspace, band_space, IndexSpace.linear(nbands)),
        )

    flat_vals = eigvals.data.reshape(-1)
    threshold = torch.kthvalue(flat_vals, target_fill).values
    eps = torch.finfo(eigvals.data.dtype).eps
    span = (flat_vals.max() - flat_vals.min()).abs()
    tol = (span * (eps * max(nbands, 1) * 8.0) + threshold.abs() * (eps * 4.0)).to(
        eigvals.data.dtype
    )
    filled = eigvals.data <= (threshold + tol)

    counts = filled.sum(dim=1)
    max_fill = int(counts.max().item())
    out_dim = IndexSpace.linear(max_fill)

    order = torch.argsort(filled.to(torch.int8), dim=1, descending=True, stable=True)
    packed = torch.gather(
        eigvecs.data,
        2,
        order[:, None, :].expand(-1, eigvecs.data.shape[1], -1),
    )[..., :max_fill]

    valid = (
        torch.arange(max_fill, device=counts.device)[None, :] < counts[:, None]
    ).to(packed.dtype)
    packed = packed * valid[:, None, :]

    return Tensor(data=packed, dims=(kspace, band_space, out_dim))


def bandselect(
    tensor: Tensor,
    **kwargs: Dict[
        str, Union[slice, Tuple[int, ...], Tuple[float, float], Callable[[float], bool]]
    ],
) -> Dict[str, Tensor]:
    r"""
    Select specific bands from a band-resolved [`Tensor`][qten.linalg.tensors.Tensor] based on criteria provided in `kwargs`.

    The input [`Tensor`][qten.linalg.tensors.Tensor] is diagonalized at each
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] sector. Each
    keyword argument defines one named selection criterion, and the returned
    dictionary maps each name to a tensor containing the matching eigenvectors.
    Outputs have dimensions `(MomentumSpace, HilbertSpace, IndexSpace)`, where
    [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] labels the band
    basis and [`IndexSpace`][qten.symbolics.state_space.IndexSpace] labels the
    selected states for each criterion.

    Mathematical convention
    -----------------------
    For each momentum sector, \(H(k) v_n(k) = \epsilon_n(k) v_n(k)\), and each criterion selects a subset of band labels \(n\). The returned
    tensor packs the matching eigenvectors \(v_n(k)\) into an
    [`IndexSpace`][qten.symbolics.state_space.IndexSpace], padding sectors with
    fewer matches by zero columns.

    Supported criteria
    ------------------
    - `slice`: select bands by sorted energy index, such as `slice(0, 2)` for
      the two lowest-energy bands.
    - `Tuple[int, ...]`: select explicit sorted band indices, such as `(0, 2)`
      for the lowest and third-lowest bands.
    - `Tuple[float, float]`: select an inclusive energy range.
    - `Callable[[float], bool]`: select energies for which the callable returns
      `True`.

    If a criterion matches no bands in all momentum sectors, the corresponding
    output tensor has an `IndexSpace` of dimension zero.

    Parameters
    ----------
    tensor : Tensor
        Band-resolved tensor with dimensions
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    kwargs : Dict[str, Union[slice, Tuple[int, ...], Tuple[float, float], Callable[[float], bool]]]
        Named band-selection criteria.

    Returns
    -------
    Dict[str, Tensor]
        Mapping from criterion name to selected eigenvector tensor with
        dimensions `(MomentumSpace, HilbertSpace, IndexSpace)`.

    Raises
    ------
    TypeError
        If the tensor axes are not `(MomentumSpace, HilbertSpace,
        HilbertSpace)`, or if a criterion has an unsupported type.
    ValueError
        If `tensor` is not rank 3.
    IndexError
        If an explicit integer band index is outside the available band range.
    """
    if tensor.rank() != 3:
        raise ValueError(
            f"Input tensor must be of rank 3, but has rank {tensor.rank()}"
        )
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError("The first dimension of the tensor must be a MomentumSpace.")
    if not isinstance(tensor.dims[1], HilbertSpace):
        raise TypeError("The second dimension of the tensor must be a HilbertSpace.")
    if not isinstance(tensor.dims[2], HilbertSpace):
        raise TypeError("The third dimension of the tensor must be a HilbertSpace.")

    kspace = cast(MomentumSpace, tensor.dims[0])
    band_space = cast(HilbertSpace, tensor.dims[1])
    eigvals, eigvecs = eigh(tensor)
    values = eigvals.data
    vectors = eigvecs.data

    nk, nbands = values.shape
    band_indices = torch.arange(nbands, device=values.device)

    def pack(mask: torch.Tensor) -> Tensor:
        counts = mask.sum(dim=1)
        max_count = int(counts.max().item()) if counts.numel() else 0
        out_dim = IndexSpace.linear(max_count)
        if max_count == 0:
            return Tensor(data=vectors[..., :0], dims=(kspace, band_space, out_dim))

        order = torch.argsort(mask.to(torch.int8), dim=1, descending=True, stable=True)
        packed = torch.gather(
            vectors,
            2,
            order[:, None, :].expand(-1, vectors.shape[1], -1),
        )[..., :max_count]
        valid = (
            torch.arange(max_count, device=counts.device)[None, :] < counts[:, None]
        ).to(packed.dtype)
        packed = packed * valid[:, None, :]
        return Tensor(data=packed, dims=(kspace, band_space, out_dim))

    selected: Dict[str, Tensor] = {}
    for name, criterion in kwargs.items():
        mask: torch.Tensor
        if isinstance(criterion, slice):
            picked = band_indices[criterion]
            mask = torch.zeros((nk, nbands), dtype=torch.bool, device=values.device)
            if picked.numel():
                mask[:, picked] = True
        elif isinstance(criterion, tuple):
            if all(isinstance(x, int) and not isinstance(x, bool) for x in criterion):
                mask = torch.zeros((nk, nbands), dtype=torch.bool, device=values.device)
                if criterion:
                    raw_idx = torch.tensor(
                        criterion, dtype=torch.long, device=values.device
                    )
                    if ((raw_idx < -nbands) | (raw_idx >= nbands)).any():
                        raise IndexError(
                            f"Band index out of range in criterion {name!r}"
                        )
                    mask[:, raw_idx % nbands] = True
            elif len(criterion) == 2 and all(
                isinstance(x, (int, float, np.integer, np.floating))
                and not isinstance(x, bool)
                for x in criterion
            ):
                lo, hi = criterion
                mask = (values >= lo) & (values <= hi)
            else:
                raise TypeError(
                    f"Unsupported tuple criterion for {name!r}: {criterion!r}"
                )
        elif callable(criterion):
            mask = torch.tensor(
                [
                    [bool(criterion(v)) for v in row]
                    for row in values.detach().cpu().tolist()
                ],
                dtype=torch.bool,
                device=values.device,
            )
        else:
            raise TypeError(f"Unsupported criterion for {name!r}: {criterion!r}")

        selected[name] = pack(mask)

    return selected


def nearest_bands(
    h_k: Tensor,
    point: Union[str, Sequence[float]] = "Gamma",
    close_to: float = 0.0,
    tol: float = 1e-6,
    points: Optional[Dict[str, Sequence[float]]] = None,
) -> Tensor:
    r"""
    Project a momentum-resolved Hamiltonian onto bands selected at one k-point.

    The input `h_k` is diagonalized at a single anchor momentum \(k_0\).
    Eigenvectors whose anchor eigenvalues lie within `tol` of `close_to` are
    collected into a rectangular matrix \(V\). If the input Hilbert dimension is
    \(N\) and \(S\) bands are selected, then `V` has shape `(N, S)` and the
    returned tensor stores \(V^\dagger H(k) V\) for every momentum \(k\).

    Projection convention
    ---------------------
    At the selected anchor sector, the code computes
    `eigenvalues, eigenvectors = torch.linalg.eigh(H_anchor)`. The columns of
    `eigenvectors` with \(|\epsilon_n(k_0) - \mathrm{close\_to}| \le \mathrm{tol}\)
    form \(V\). The projected block at each momentum is
    \(H_{\mathrm{proj}}(k) = V^\dagger H(k) V\).

    In implementation terms, this projection is the einsum
    `torch.einsum("ia,kab,bj->kij", V_dag, h_k.data, V)`.

    Anchor selection
    ----------------
    - A string `point` is looked up in `points`.
    - `"Gamma"` defaults to the fractional origin when absent from `points`.
    - A coordinate sequence is interpreted directly as fractional coordinates.
    - Fractional-coordinate differences are wrapped by subtracting the nearest
      integer, so equivalent periodic coordinates select the same anchor.

    If no eigenvalue falls inside the tolerance window, the result has two
    zero-dimensional [`IndexSpace`][qten.symbolics.state_space.IndexSpace] axes
    and data shape `(len(kspace), 0, 0)`.

    Notes
    -----
    The selected subspace is fixed by the anchor momentum only. The same
    anchor eigenvector matrix \(V\) is applied to every \(H(k)\); this is a
    projection onto an anchor-defined subspace, not a separately diagonalized
    band selection at each momentum.

    Parameters
    ----------
    h_k : Tensor
        Hamiltonian tensor with dims
        ([`MomentumSpace`][qten.symbolics.state_space.MomentumSpace],
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace],
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace]).
    point : str or Sequence[float], default="Gamma"
        Anchor k-point. String labels are resolved through `points`, except
        `"Gamma"` which defaults to the fractional origin.
    close_to : float, default=0.0
        Target eigenvalue for the subspace selection.
    tol : float, default=1e-6
        Half-width of the eigenvalue window around `close_to`.
    points : dict[str, Sequence[float]], optional
        Mapping from labels to fractional coordinates.

    Returns
    -------
    Tensor
        Projected Hamiltonian with dims
        ([`MomentumSpace`][qten.symbolics.state_space.MomentumSpace],
        [`IndexSpace`][qten.symbolics.state_space.IndexSpace],
        [`IndexSpace`][qten.symbolics.state_space.IndexSpace]). The last two
        axes span the selected subspace.

    Raises
    ------
    ValueError
        If `h_k` is not rank 3, if the momentum space is empty, or if the
        anchor coordinate dimension does not match the momentum-space
        dimension.
    TypeError
        If the input dimensions are not
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    KeyError
        If `point` is a string other than `"Gamma"` and is not present in
        `points`.
    """
    if h_k.rank() != 3:
        raise ValueError(f"Input tensor must be of rank 3, but has rank {h_k.rank()}")
    if not isinstance(h_k.dims[0], MomentumSpace):
        raise TypeError("The first dimension of the tensor must be a MomentumSpace.")
    if not isinstance(h_k.dims[1], HilbertSpace):
        raise TypeError("The second dimension of the tensor must be a HilbertSpace.")
    if not isinstance(h_k.dims[2], HilbertSpace):
        raise TypeError("The third dimension of the tensor must be a HilbertSpace.")
    if (
        isinstance(close_to, bool)
        or not isinstance(close_to, (int, float))
        or not math.isfinite(float(close_to))
    ):
        raise ValueError(f"close_to must be a finite real number, got {close_to!r}.")
    close_to_f = float(close_to)
    tol_f = validate_nonneg_finite(tol, "tol")
    if h_k.data.dtype == torch.bool:
        raise TypeError("nearest_bands does not accept boolean tensors.")
    require_finite_tensor(h_k.data, "nearest_bands h_k")
    if not same_rays(h_k.dims[1], h_k.dims[2]):
        raise ValueError(
            "nearest_bands requires row and column HilbertSpaces to span the same rays."
        )
    if h_k.dims[2] is not h_k.dims[1] and h_k.dims[2] != h_k.dims[1]:
        h_k = h_k.align(2, h_k.dims[1])

    kspace = cast(MomentumSpace, h_k.dims[0])
    if kspace.dim == 0:
        raise ValueError("MomentumSpace is empty")

    dim = int(kspace.fractional_coords().shape[1])
    if isinstance(point, str):
        if points is not None and point in points:
            target_frac = tuple(float(x) for x in points[point])
        elif point == "Gamma":
            target_frac = tuple(0.0 for _ in range(dim))
        else:
            raise KeyError(
                f"Point {point!r} not found in `points`; "
                "provide a `points` mapping or pass explicit fractional coordinates."
            )
    else:
        target_frac = tuple(float(x) for x in point)
    if len(target_frac) != dim:
        raise ValueError(
            f"Anchor point has {len(target_frac)} coordinates but momentum "
            f"space has dimension {dim}."
        )

    precision = get_precision_config()
    k_frac = np.asarray(kspace.fractional_coords(), dtype=precision.np_float)
    k_indices = np.arange(kspace.dim, dtype=np.int64)
    target_arr = np.asarray(target_frac, dtype=precision.np_float)
    diff = k_frac - target_arr
    diff = diff - np.round(diff)
    try:
        recip = kspace.extract(ReciprocalLattice)
        recip_basis = np.array(recip.basis.evalf(), dtype=np.float64)
        from ..geometries.decay import minimum_image_vectors

        min_diff = minimum_image_vectors(
            recip_basis, diff.T, tuple(1 for _ in range(dim))
        )
        cart_diff = recip_basis @ min_diff
        dist = np.linalg.norm(cart_diff, axis=0)
    except Exception:
        dist = np.linalg.norm(diff, axis=1)
    best_row = int(np.argmin(dist))
    anchor_idx = int(k_indices[best_row])

    H_anchor = h_k.data[anchor_idx]
    if not (H_anchor.is_floating_point() or H_anchor.is_complex()):
        H_anchor = H_anchor.to(dtype=torch.float64)
        h_data = h_k.data.to(dtype=torch.float64)
    else:
        h_data = h_k.data
    eigenvalues, eigenvectors = torch.linalg.eigh(H_anchor)

    mask = (eigenvalues - close_to_f).abs() <= tol_f
    selected = torch.nonzero(mask, as_tuple=False).flatten()
    n_selected = int(selected.numel())

    V = eigenvectors.index_select(-1, selected)  # (N, H)
    V_dag = V.conj().transpose(-2, -1)  # (H, N)

    projected = torch.einsum("ia,kab,bj->kij", V_dag, h_data, V)

    out_space = IndexSpace.linear(n_selected)
    return Tensor(data=projected, dims=(kspace, out_space, out_space))
