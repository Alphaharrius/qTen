"""Numeric helpers used by the Wannier solver, kept on symbolic axes."""

import numpy as np
import pytest
import torch

from qten.linalg import (
    einsum,
    fftn,
    from_numpy,
    ifftn,
    inference_mode,
    matrix_exp,
    reshape,
    stack,
)
from qten.linalg.decompose import eigh
from qten.linalg.tensors import Tensor, align, eye
from qten.symbolics import IndexSpace


def _field() -> Tensor:
    space = IndexSpace.linear(3)
    band = IndexSpace.linear(2)
    data = torch.tensor(
        [
            [[0.2, 0.1], [0.0, -0.3]],
            [[0.0, 0.4], [-0.4, 0.1]],
            [[0.3, 0.0], [0.0, -0.2]],
        ],
        dtype=torch.float64,
    )
    return Tensor(data=data, dims=(space, band, band))


def test_align_is_identity_when_the_axis_object_matches() -> None:
    field = _field()
    assert align(field, 0, field.dims[0]) is field
    contracted = einsum("kij,kji->k", field, field)
    assert contracted.dims == (field.dims[0],)


def test_matrix_exp_keeps_the_matrix_axes() -> None:
    field = _field()
    stepped = 0.3 * (field - field.transpose(1, 2))
    image = matrix_exp(stepped)
    assert image.dims == field.dims
    expected = torch.linalg.matrix_exp(stepped.data)
    assert torch.allclose(image.data, expected, atol=1e-12)


def test_fft_round_trip_preserves_dims() -> None:
    field = _field().astype("complex128")
    restored = ifftn(fftn(field, dim=0), dim=0)
    assert restored.dims == field.dims
    assert torch.allclose(restored.data, field.data, atol=1e-12)


def test_elementwise_sum_and_stack_keep_named_axes() -> None:
    field = _field()
    total = field.square().sum()
    assert total.dims == ()
    assert total.item() == pytest.approx(float(field.data.square().sum()))
    rooted = field.abs().sqrt()
    assert rooted.dims == field.dims
    assert torch.allclose(rooted.data, field.data.abs().sqrt())
    reciprocal = field.abs().clamp(min=1e-3).rsqrt()
    assert reciprocal.dims == field.dims
    from qten.linalg import atan2

    angle = atan2(field, field.abs() + 1.0)
    assert angle.dims == field.dims
    group = IndexSpace.linear(2)
    piled = stack((field, field * 2), group)
    assert piled.dims[0] is group
    assert piled.data.shape == (2, 3, 2, 2)
    grid = reshape(
        field, (IndexSpace.linear(3), IndexSpace.linear(2), IndexSpace.linear(2))
    )
    assert _shape(grid) == (3, 2, 2)
    built = from_numpy(
        np.arange(4, dtype=np.float64), (IndexSpace.linear(4),), dtype="float64"
    )
    assert built.data.dtype == torch.float64
    blank = eye((field.dims[0], field.dims[1], field.dims[1])).astype("complex128")
    assert blank.data.dtype == torch.complex128
    factors = eigh(blank)
    assert factors.eigenvectors.dims[-2] is blank.dims[-2]


def _shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(tensor.data.shape)


def test_inference_mode_blocks_gradients_without_a_caller_torch_import() -> None:
    space = IndexSpace.linear(2)
    source = torch.ones(2, 2, dtype=torch.float64, requires_grad=True)
    field = Tensor(data=source, dims=(space, space))
    with inference_mode():
        image = field.square().sum()
        assert image.data.requires_grad is False
