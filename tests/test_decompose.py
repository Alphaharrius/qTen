import pytest
import torch
import sympy as sy

from threadpoolctl import ThreadpoolController

from qten.linalg._parallel import batched_cpu_linalg
from qten.linalg.decompose import eig, eigh, eigvals, qr, svd, svdvals
from qten.symbolics.state_space import IndexSpace
from qten.symbolics.hilbert_space import U1Basis, HilbertSpace
from qten.linalg.tensors import Tensor


def _space(name: str, n: int):
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def test_eigh_reconstructs_hermitian_matrix():
    torch.manual_seed(0)

    space = _space("m", 3)

    data = torch.randn(3, 3, dtype=torch.complex64)
    hermitian = data + data.conj().transpose(-2, -1)
    tensor = Tensor(data=hermitian, dims=(space, space))

    eigvals, eigvecs = eigh(tensor)

    assert isinstance(eigvals.dims[-1], IndexSpace)
    assert eigvecs.dims[-2] == space
    assert eigvecs.dims[-1] is eigvals.dims[-1]

    diag = torch.diag(eigvals.data).to(eigvecs.data.dtype)
    recon = eigvecs.data @ diag @ eigvecs.data.conj().transpose(-2, -1)
    assert torch.allclose(recon, hermitian, atol=1e-5, rtol=1e-5)


def test_eig_reconstructs_general_matrix():
    torch.manual_seed(0)

    space = _space("m", 3)

    data = torch.randn(3, 3, dtype=torch.complex64)
    tensor = Tensor(data=data, dims=(space, space))

    eigvals, eigvecs = eig(tensor)

    assert isinstance(eigvals.dims[-1], IndexSpace)
    assert eigvecs.dims[-2] == space
    assert eigvecs.dims[-1] is eigvals.dims[-1]

    diag = torch.diag(eigvals.data)
    recon = eigvecs.data @ diag @ torch.linalg.inv(eigvecs.data)
    assert torch.allclose(recon, data, atol=1e-5, rtol=1e-5)


def test_eigvals_returns_index_space_without_band_grouping():
    space = _space("m", 4)

    values = torch.tensor(
        [1.0 + 1.0e-4j, 1.0 + 2.0e-4j, 2.0 + 0.0j, 2.0 + 1.0e-6j],
        dtype=torch.complex64,
    )
    data = torch.diag(values)
    tensor = Tensor(data=data, dims=(space, space))

    vals = eigvals(tensor)

    assert isinstance(vals.dims[-1], IndexSpace)
    assert vals.dims[-1].dim == 4
    assert torch.allclose(vals.data, values)


def test_qr_reconstructs_tall_matrix():
    torch.manual_seed(0)

    row_space = _space("row", 4)
    col_space = _space("col", 3)

    data = torch.randn(4, 3, dtype=torch.float64)
    tensor = Tensor(data=data, dims=(row_space, col_space))

    q, r = qr(tensor)

    assert q.dims[-2] == row_space
    assert isinstance(q.dims[-1], IndexSpace)
    assert r.dims[-1] == col_space
    assert r.dims[-2] is q.dims[-1]

    recon = q.data @ r.data
    assert torch.allclose(recon, data, atol=1e-6, rtol=1e-6)


def test_qr_reconstructs_wide_matrix():
    torch.manual_seed(0)

    row_space = _space("row", 3)
    col_space = _space("col", 5)

    data = torch.randn(3, 5, dtype=torch.float64)
    tensor = Tensor(data=data, dims=(row_space, col_space))

    q, r = qr(tensor)

    assert q.dims[-2] == row_space
    assert isinstance(q.dims[-1], IndexSpace)
    assert r.dims[-1] == col_space
    assert r.dims[-2] is q.dims[-1]

    recon = (q @ r).data
    assert torch.allclose(recon, data, atol=1e-6, rtol=1e-6)


def test_svd_reconstructs_tall_matrix():
    torch.manual_seed(0)

    row_space = _space("row", 4)
    col_space = _space("col", 3)

    data = torch.randn(4, 3, dtype=torch.float64)
    tensor = Tensor(data=data, dims=(row_space, col_space))

    u, s, vh = svd(tensor)

    assert u.dims[-2] == row_space
    assert isinstance(u.dims[-1], IndexSpace)
    assert s.dims[-1] is u.dims[-1]
    assert vh.dims[-1] == col_space
    assert vh.dims[-2] is u.dims[-1]

    diag = torch.diag_embed(s.data).to(u.data.dtype)
    recon = u.data @ diag @ vh.data
    assert torch.allclose(recon, data, atol=1e-6, rtol=1e-6)


def test_svd_matrix_values_no_band_grouping():
    row_space = _space("row", 3)
    col_space = _space("col", 3)

    singular_values = torch.tensor([3.0, 3.0, 1.0], dtype=torch.float64)
    data = torch.diag(singular_values)
    tensor = Tensor(data=data, dims=(row_space, col_space))

    u, s, vh = svd(tensor, values_as_matrix=True)

    assert isinstance(s.dims[-1], IndexSpace)
    assert s.dims[-2] is s.dims[-1]
    assert s.dims[-1].dim == 3

    recon = u.data @ s.data.to(u.data.dtype) @ vh.data
    assert torch.allclose(recon, data, atol=1e-6, rtol=1e-6)


def test_svd_full_matrices_reconstructs():
    torch.manual_seed(0)

    row_space = _space("row", 4)
    col_space = _space("col", 3)

    data = torch.randn(4, 3, dtype=torch.float64)
    tensor = Tensor(data=data, dims=(row_space, col_space))

    u, s, vh = svd(tensor, full_matrices=True, values_as_matrix=True)

    assert u.dims[-2] == row_space
    assert isinstance(u.dims[-1], IndexSpace)
    assert isinstance(s.dims[-2], IndexSpace)
    assert isinstance(s.dims[-1], IndexSpace)
    assert isinstance(vh.dims[-2], IndexSpace)
    assert vh.dims[-1] == col_space

    recon = u.data @ s.data.to(u.data.dtype) @ vh.data
    assert torch.allclose(recon, data, atol=1e-6, rtol=1e-6)


def _close(actual, expected) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert left.shape == right.shape
            assert torch.allclose(left, right, atol=1e-12, rtol=1e-12)
        return
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)


def _single_thread(fn, data):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return fn(data)
    finally:
        torch.set_num_threads(previous)


def test_svdvals_matches_svd_spectrum_and_dims():
    torch.manual_seed(0)
    rows = _space("row", 5)
    cols = _space("col", 3)
    batch = IndexSpace.linear(4)
    data = torch.randn(4, 5, 3, dtype=torch.complex128)
    tensor = Tensor(data=data, dims=(batch, rows, cols))

    values = svdvals(tensor)
    spectrum = svd(tensor).S

    assert values.dims[:-1] == tensor.dims[:-2]
    assert isinstance(values.dims[-1], IndexSpace)
    assert values.dims[-1].dim == 3
    assert spectrum.dims[-1].dim == 3
    assert torch.allclose(values.data, spectrum.data, atol=1e-12, rtol=1e-12)


def testbatched_cpu_linalg_matches_single_thread_native():
    """Multi-dimensional batch above the workload gate, against one intra-op thread.

    ``(4, 32, 16, 12)`` is 24576 entries and stays on the native kernel.
    ``(4, 128, 16, 12)`` and the square ``(4, 128, 12, 12)`` cross the gate.
    """
    torch.manual_seed(0)
    rectangular = torch.randn(4, 128, 16, 12, dtype=torch.complex128)
    raw = torch.randn(4, 128, 12, 12, dtype=torch.complex128)
    square = 0.5 * (raw + raw.transpose(-1, -2).conj())
    ops = {
        "svd": (
            lambda matrix: torch.linalg.svd(matrix, full_matrices=False),
            rectangular,
        ),
        "svdvals": (torch.linalg.svdvals, rectangular),
        "qr": (lambda matrix: torch.linalg.qr(matrix, mode="reduced"), rectangular),
        "eigh": (torch.linalg.eigh, square),
        "eigvalsh": (torch.linalg.eigvalsh, square),
    }
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for name, (fn, data) in ops.items():
            reference = _single_thread(fn, data)
            calls = 0

            def wrapped(matrix, fn=fn):
                nonlocal calls
                calls += 1
                assert torch.get_num_threads() == 1
                return fn(matrix)

            actual = batched_cpu_linalg(wrapped, data)
            assert calls > 1, name
            _close(actual, reference)
            assert torch.get_num_threads() == 4, name
    finally:
        torch.set_num_threads(previous)


def testbatched_cpu_linalg_restores_threads_when_fn_raises():
    data = torch.randn(4, 128, 16, 12, dtype=torch.complex128)
    previous = torch.get_num_threads()
    torch.set_num_threads(4)

    def boom(_matrix):
        raise RuntimeError("split failed")

    try:
        with pytest.raises(RuntimeError, match="split failed"):
            batched_cpu_linalg(boom, data)
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("flag", ["0", "false", "off"])
def testbatched_cpu_linalg_can_be_disabled(monkeypatch, flag):
    monkeypatch.setenv("QTEN_BATCHED_LINALG", flag)
    data = torch.randn(4, 128, 16, 12, dtype=torch.complex128)
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    seen: list[tuple[int, ...]] = []

    def record(matrix):
        seen.append(tuple(matrix.shape))
        return matrix

    try:
        out = batched_cpu_linalg(record, data)
        assert seen == [tuple(data.shape)]
        assert out.shape == data.shape
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(previous)


def _runtime_threads() -> tuple[tuple[str, str, int], ...]:
    rows = []
    for info in ThreadpoolController().info():
        user = str(info.get("user_api", ""))
        internal = str(info.get("internal_api", ""))
        count = info.get("num_threads")
        rows.append((user, internal, -1 if count is None else int(count)))
    return tuple(sorted(rows))


def test_batched_cpu_linalg_restores_main_thread_pools():
    data = torch.randn(4, 128, 16, 12, dtype=torch.complex128)
    previous = torch.get_num_threads()
    torch.set_num_threads(4)

    def boom(_matrix: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("split failed")

    try:
        before = _runtime_threads()
        out = batched_cpu_linalg(lambda matrix: matrix, data)
        assert out.shape == data.shape
        assert torch.get_num_threads() == 4
        assert _runtime_threads() == before
        with pytest.raises(RuntimeError, match="split failed"):
            batched_cpu_linalg(boom, data)
        assert torch.get_num_threads() == 4
        assert _runtime_threads() == before
    finally:
        torch.set_num_threads(previous)


def testbatched_cpu_linalg_skips_gradients_and_non_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        graded = torch.randn(4, 128, 16, 12, dtype=torch.float64, requires_grad=True)
        meta = torch.empty(4, 128, 16, 12, device="meta")
        for data in (graded, meta):
            seen: list[tuple[int, ...]] = []

            def record(matrix, seen=seen):
                seen.append(tuple(matrix.shape))
                return matrix

            out = batched_cpu_linalg(record, data)
            assert seen == [tuple(data.shape)]
            assert out is data
    finally:
        torch.set_num_threads(previous)
