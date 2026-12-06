from typing import Literal, Optional, Sequence, Union, overload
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
def fourier_apply(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    seeds: Tensor,
    *,
    device: Optional[Device] = None,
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
