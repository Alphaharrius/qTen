from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Union, overload
import numpy as np
import torch

from ..utils.devices import Device as Device
from ..linalg.tensors import Tensor as Tensor
from ..symbolics.hilbert_space import HilbertSpace as HilbertSpace, U1Basis as U1Basis
from ..symbolics.state_space import MomentumSpace as MomentumSpace
from .spatials import Momentum as Momentum, Offset as Offset

def _bloch_key(state: U1Basis) -> tuple[Offset, tuple[object, ...]]: ...
def fourier_kernel(
    K: Union[MomentumSpace, Sequence[Momentum]],
    R: tuple[Offset, ...],
    *,
    device: Optional[Device] = None,
) -> torch.Tensor: ...
def fourier_transform(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    region_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> Tensor: ...
@dataclass(frozen=True)
class FourierApplyPlan:
    k_space: MomentumSpace
    bloch_space: HilbertSpace
    region_space: HilbertSpace
    w_phase: torch.Tensor
    b_idx: torch.Tensor
    r_idx: torch.Tensor
    groups: tuple[tuple[int, int, int], ...]
    def apply_matrix(
        self,
        mat: torch.Tensor,
        *,
        indices: torch.Tensor | slice | None = None,
        dtype: torch.dtype | None = None,
        chunk_k: int = 1024,
    ) -> torch.Tensor: ...
    def apply(
        self,
        seeds: Tensor,
        *,
        indices: torch.Tensor | slice | None = None,
        dtype: torch.dtype | None = None,
        chunk_k: int = 1024,
    ) -> Tensor: ...

def prepare_fourier_apply(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    region_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> FourierApplyPlan: ...
def fourier_apply(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    seeds: Tensor,
    *,
    device: Optional[Device] = None,
    indices: torch.Tensor | slice | None = None,
    dtype: torch.dtype | None = None,
    chunk_k: int = 1024,
) -> Tensor: ...
@overload
def region_restrict(
    tensor: Tensor,
    R: HilbertSpace,
    *,
    side: Literal["left", "right"] = "left",
    device: Optional[Device] = None,
) -> Tensor: ...
@overload
def region_restrict(
    tensor: Tensor,
    region: tuple[Offset, ...],
    *,
    side: Literal["left", "right"] = "left",
    device: Optional[Device] = None,
) -> Tensor: ...
def _diagonal_mesh_shape(k_space: MomentumSpace) -> tuple[int, ...] | None: ...
def _k_grid_slots(
    k_space: MomentumSpace, shape: tuple[int, ...]
) -> np.ndarray | None: ...
def region_bloch_map(
    bloch_space: HilbertSpace,
    region_space: HilbertSpace,
) -> tuple[np.ndarray, np.ndarray]: ...
def real_space_operator(
    operator: Tensor,
) -> tuple[torch.Tensor, tuple[int, ...]] | None: ...
def fourier_sandwich(
    operator: Tensor,
    region_space: HilbertSpace,
    *,
    real_cache: tuple[torch.Tensor, tuple[int, ...]] | None = None,
) -> Tensor: ...
def fourier_restrict_columns(
    columns: Tensor,
    region_space: HilbertSpace,
) -> Tensor: ...
def region_transfer(
    src_region: HilbertSpace,
    dst_region: HilbertSpace,
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> Tensor: ...
