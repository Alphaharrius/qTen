"""Regression tests for CPU batched linear algebra threadpool management."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
import torch

from qten.linalg import _parallel
from qten.linalg.orthogonalize import lowdin_join, lowdin_orthonormalize
from qten.linalg.tensors import Tensor
from qten.symbolics import IndexSpace


class _FakeThreadLocalLib:
    """Simulated per-thread native pool (libgomp / libiomp / MKL / OpenMP-OpenBLAS)."""

    def __init__(
        self,
        *,
        user_api: str,
        internal_api: str,
        prefix: str,
        threading_layer: str | None = None,
        initial: int = 8,
    ) -> None:
        self.user_api = user_api
        self.internal_api = internal_api
        self.prefix = prefix
        self.filepath = f"/fake/{prefix}.so"
        self.threading_layer = threading_layer
        self._initial = initial
        self._per_thread: dict[int, int] = {}
        self._lock = threading.Lock()
        self.set_calls: list[tuple[int, int]] = []

    def get_num_threads(self) -> int:
        tid = threading.get_ident()
        with self._lock:
            return self._per_thread.get(tid, self._initial)

    def set_num_threads(self, num_threads: int) -> None:
        tid = threading.get_ident()
        with self._lock:
            self._per_thread[tid] = int(num_threads)
            self.set_calls.append((tid, int(num_threads)))


class _FakeProcessWideLib:
    """Simulated process-wide native pool (pthreads-OpenBLAS / BLIS / vcomp)."""

    def __init__(
        self,
        *,
        user_api: str,
        internal_api: str,
        prefix: str,
        threading_layer: str | None = None,
        initial: int = 8,
    ) -> None:
        self.user_api = user_api
        self.internal_api = internal_api
        self.prefix = prefix
        self.filepath = f"/fake/{prefix}.so"
        self.threading_layer = threading_layer
        self._lock = threading.Lock()
        self._num_threads = initial
        self.history: list[tuple[int, int]] = []

    def get_num_threads(self) -> int:
        with self._lock:
            return self._num_threads

    def set_num_threads(self, num_threads: int) -> None:
        tid = threading.get_ident()
        with self._lock:
            self._num_threads = int(num_threads)
            self.history.append((tid, int(num_threads)))


def _reset_parallel_state() -> None:
    _parallel._shutdown_executors()
    with _parallel._CONTROLLER_LOCK:
        _parallel._CONTROLLER = None
        _parallel._THREAD_LOCAL_LIBS = ()
        _parallel._PROCESS_WIDE_LIBS = ()
        _parallel._CONTROLLER_LIB_KEYS = ()
        _parallel._CONTROLLER_GEN = 0
        _parallel._CONTROLLER_MODULE_COUNT = -1


def _hermitian_batch(batch: int, size: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    re = torch.randn((batch, size, size), generator=gen, dtype=torch.float64)
    im = torch.randn((batch, size, size), generator=gen, dtype=torch.float64)
    mat = torch.complex(re, im)
    return 0.5 * (mat + mat.mH)


def test_controller_scope_classification() -> None:
    """Classify per-thread vs process-wide native threadpool controllers."""
    assert _parallel._is_thread_local_controller(
        _FakeThreadLocalLib(user_api="openmp", internal_api="openmp", prefix="libgomp")
    )
    assert _parallel._is_thread_local_controller(
        _FakeThreadLocalLib(user_api="openmp", internal_api="openmp", prefix="libiomp")
    )
    assert _parallel._is_thread_local_controller(
        _FakeThreadLocalLib(user_api="openmp", internal_api="openmp", prefix="libomp")
    )
    assert not _parallel._is_thread_local_controller(
        _FakeProcessWideLib(user_api="openmp", internal_api="openmp", prefix="vcomp")
    )
    assert _parallel._is_thread_local_controller(
        _FakeThreadLocalLib(
            user_api="blas",
            internal_api="mkl",
            prefix="libmkl_rt",
            threading_layer="gnu",
        )
    )
    assert _parallel._is_thread_local_controller(
        _FakeThreadLocalLib(
            user_api="blas",
            internal_api="openblas",
            prefix="libopenblas",
            threading_layer="openmp",
        )
    )
    assert not _parallel._is_thread_local_controller(
        _FakeProcessWideLib(
            user_api="blas",
            internal_api="openblas",
            prefix="libscipy_openblas",
            threading_layer="pthreads",
        )
    )
    assert not _parallel._is_thread_local_controller(
        _FakeProcessWideLib(user_api="blas", internal_api="blis", prefix="libblis")
    )


def test_single_shared_executor_and_bounded_threads_across_variable_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Variable batch sizes reuse one executor and keep live worker threads bounded."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")
    try:
        target_threads = 4
        torch.set_num_threads(target_threads)
        # 128x128 per matrix guarantees batch * rows * cols >= 65536 for batch >= 4.
        baseline_threads = threading.active_count()
        pool_ids: set[int] = set()
        worker_tids: set[int] = set()
        tid_lock = threading.Lock()

        def _probe_eigh(chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            with tid_lock:
                worker_tids.add(threading.get_ident())
            return torch.linalg.eigh(chunk)

        for batch in (4, 5, 6, 7, 8, 9, 11, 15, 20, 4, 13, 6):
            data = _hermitian_batch(batch, 128, seed=batch)
            _parallel.batched_cpu_linalg(_probe_eigh, data)
            assert _parallel._POOL is not None
            pool_ids.add(id(_parallel._POOL))
            assert _parallel._POOL_CAPACITY == target_threads

        assert len(pool_ids) == 1
        assert len(worker_tids) <= target_threads
        assert threading.active_count() - baseline_threads <= target_threads
        assert torch.get_num_threads() == target_threads
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_worker_local_mkl_openmp_pinning_process_wide_restoration_and_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers pin thread-local MKL/OpenMP without disturbing main thread; refresh applies to existing workers."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")

    fake_gomp = _FakeThreadLocalLib(
        user_api="openmp", internal_api="openmp", prefix="libgomp", initial=8
    )
    fake_mkl = _FakeThreadLocalLib(
        user_api="blas",
        internal_api="mkl",
        prefix="libmkl_rt",
        threading_layer="gnu",
        initial=8,
    )
    fake_openblas_omp = _FakeThreadLocalLib(
        user_api="blas",
        internal_api="openblas",
        prefix="libopenblas_omp",
        threading_layer="openmp",
        initial=8,
    )
    fake_openblas_pthreads = _FakeProcessWideLib(
        user_api="blas",
        internal_api="openblas",
        prefix="libscipy_openblas",
        threading_layer="pthreads",
        initial=8,
    )
    fake_late_gomp = _FakeThreadLocalLib(
        user_api="openmp", internal_api="openmp", prefix="libgomp_late", initial=8
    )
    active_libs: list[Any] = [
        fake_gomp,
        fake_mkl,
        fake_openblas_omp,
        fake_openblas_pthreads,
    ]
    scan_count = 0

    class _FakeController:
        def __init__(self) -> None:
            nonlocal scan_count
            scan_count += 1
            self.lib_controllers = list(active_libs)

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)
    main_tid = threading.get_ident()

    try:
        torch.set_num_threads(4)
        assert fake_gomp.get_num_threads() == 8
        assert fake_mkl.get_num_threads() == 8
        assert fake_openblas_omp.get_num_threads() == 8
        assert fake_openblas_pthreads.get_num_threads() == 8

        observed: list[tuple[int, int, int, int, int]] = []
        obs_lock = threading.Lock()

        def _probe_eigh(chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            state = (
                torch.get_num_threads(),
                fake_gomp.get_num_threads(),
                fake_mkl.get_num_threads(),
                fake_openblas_omp.get_num_threads(),
                fake_openblas_pthreads.get_num_threads(),
            )
            with obs_lock:
                observed.append(state)
            return torch.linalg.eigh(chunk)

        def _probe_svd(
            chunk: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            state = (
                torch.get_num_threads(),
                fake_gomp.get_num_threads(),
                fake_mkl.get_num_threads(),
                fake_openblas_omp.get_num_threads(),
                fake_openblas_pthreads.get_num_threads(),
            )
            with obs_lock:
                observed.append(state)
            return torch.linalg.svd(chunk, full_matrices=False)

        data = _hermitian_batch(8, 128, seed=1)
        _parallel.batched_cpu_linalg(_probe_eigh, data)
        _parallel.batched_cpu_linalg(_probe_svd, data)

        assert observed
        assert all(row == (1, 1, 1, 1, 1) for row in observed)

        # Main thread limits and process-wide OpenBLAS must be fully restored after exit.
        assert torch.get_num_threads() == 4
        assert fake_gomp.get_num_threads() == 8
        assert fake_mkl.get_num_threads() == 8
        assert fake_openblas_omp.get_num_threads() == 8
        assert fake_openblas_pthreads.get_num_threads() == 8

        # Process-wide OpenBLAS must only be touched by the main thread, never by workers.
        assert all(tid == main_tid for tid, _ in fake_openblas_pthreads.history)
        # Steady-state calls must not rescan libraries on every batch.
        assert scan_count == 1

        # Simulate a late-loaded OpenMP library and refresh explicitly: existing workers pick it up.
        active_libs.append(fake_late_gomp)
        pool_before = _parallel._POOL
        _parallel.refresh_threadpool_controller()
        assert scan_count == 2

        late_seen: list[int] = []

        def _probe_late(chunk: torch.Tensor) -> torch.Tensor:
            with obs_lock:
                late_seen.append(fake_late_gomp.get_num_threads())
            return torch.linalg.eigvalsh(chunk)

        _parallel.batched_cpu_linalg(_probe_late, data)
        assert _parallel._POOL is pool_before
        assert late_seen and all(val == 1 for val in late_seen)
        assert fake_late_gomp.get_num_threads() == 8
        assert fake_openblas_pthreads.get_num_threads() == 8
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_exception_waits_for_inflight_workers_and_restores_external_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker exceptions wait for sibling chunks before restoring torch/BLAS thread limits."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")

    fake_pthreads = _FakeProcessWideLib(
        user_api="blas",
        internal_api="openblas",
        prefix="libscipy_openblas",
        threading_layer="pthreads",
        initial=6,
    )

    class _FakeController:
        def __init__(self) -> None:
            self.lib_controllers = [fake_pthreads]

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)

    try:
        torch.set_num_threads(4)
        sibling_finished = threading.Event()
        sibling_saw_restored = False
        first_chunk_raised = threading.Event()

        def _failing_fn(chunk: torch.Tensor) -> torch.Tensor:
            nonlocal sibling_saw_restored
            marker = float(chunk[0, 0, 0].real.item())
            if marker < 0.0:
                first_chunk_raised.set()
                raise RuntimeError("boom in worker")
            first_chunk_raised.wait(timeout=1.0)
            time.sleep(0.05)
            # Limits must still be 1 while this sibling worker is running.
            if torch.get_num_threads() != 1 or fake_pthreads.get_num_threads() != 1:
                sibling_saw_restored = True
            sibling_finished.set()
            return torch.linalg.eigvalsh(chunk)

        data = _hermitian_batch(8, 128, seed=2)
        data[0, 0, 0] = -999.0 + 0.0j
        data[1:, 0, 0] = 1.0 + 0.0j

        with pytest.raises(RuntimeError, match="boom in worker"):
            _parallel.batched_cpu_linalg(_failing_fn, data)

        assert sibling_finished.is_set()
        assert not sibling_saw_restored
        assert torch.get_num_threads() == 4
        assert fake_pthreads.get_num_threads() == 6
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_batched_numerical_equivalence_for_eigh_svd_and_lowdin_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batched execution matches unbatched execution on eigh, svd, and mixed-fallback lowdin_join."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    try:
        torch.set_num_threads(4)
        h_data = _hermitian_batch(24, 64, seed=7)

        monkeypatch.setenv("QTEN_BATCHED_LINALG", "0")
        ev_ref, vec_ref = _parallel.batched_cpu_linalg(torch.linalg.eigh, h_data)
        u_ref, s_ref, vh_ref = _parallel.batched_cpu_linalg(
            lambda m: torch.linalg.svd(m, full_matrices=False), h_data
        )

        monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")
        ev_bat, vec_bat = _parallel.batched_cpu_linalg(torch.linalg.eigh, h_data)
        u_bat, s_bat, vh_bat = _parallel.batched_cpu_linalg(
            lambda m: torch.linalg.svd(m, full_matrices=False), h_data
        )

        assert torch.allclose(ev_bat, ev_ref, rtol=1e-12, atol=1e-12)
        assert torch.allclose(s_bat, s_ref, rtol=1e-12, atol=1e-12)
        assert torch.allclose(
            vec_bat @ torch.diag_embed(ev_bat.to(vec_bat.dtype)) @ vec_bat.mH,
            h_data,
            rtol=1e-11,
            atol=1e-11,
        )
        assert torch.allclose(
            u_bat @ torch.diag_embed(s_bat.to(u_bat.dtype)) @ vh_bat,
            h_data,
            rtol=1e-11,
            atol=1e-11,
        )

        # Exercise lowdin_join with variable fallback counts across chunks.
        gen = torch.Generator().manual_seed(11)
        n_batch, n_row, n_half = 30, 80, 32
        raw_l = torch.complex(
            torch.randn((n_batch, n_row, n_half), generator=gen, dtype=torch.float64),
            torch.randn((n_batch, n_row, n_half), generator=gen, dtype=torch.float64),
        )
        raw_r = torch.complex(
            torch.randn((n_batch, n_row, n_half), generator=gen, dtype=torch.float64),
            torch.randn((n_batch, n_row, n_half), generator=gen, dtype=torch.float64),
        )
        dims = (
            IndexSpace.linear(n_batch),
            IndexSpace.linear(n_row),
            IndexSpace.linear(n_half),
        )
        left = lowdin_orthonormalize(Tensor(data=raw_l, dims=dims), method="eigh")
        right = lowdin_orthonormalize(Tensor(data=raw_r, dims=dims), method="eigh")

        monkeypatch.setenv("QTEN_BATCHED_LINALG", "0")
        joined_ref = lowdin_join(left, right, chunk_size=10)
        monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")
        joined_bat = lowdin_join(left, right, chunk_size=10)

        assert torch.allclose(joined_bat.data, joined_ref.data, rtol=1e-11, atol=1e-11)
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_real_runtime_external_multithread_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With real threadpoolctl controllers, main-thread torch and BLAS pools restore after batched calls."""
    import numpy as np
    from threadpoolctl import ThreadpoolController

    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")
    try:
        _ = np.zeros((2, 2)) @ np.zeros((2, 2))
        torch.set_num_threads(4)
        ctrl = ThreadpoolController()
        blas_before = [
            (c.filepath, c.get_num_threads())
            for c in ctrl.lib_controllers
            if c.user_api == "blas"
        ]
        omp_before = [
            (c.filepath, c.get_num_threads())
            for c in ctrl.lib_controllers
            if c.user_api == "openmp"
        ]

        data = _hermitian_batch(16, 96, seed=21)
        _parallel.batched_cpu_linalg(torch.linalg.eigh, data)

        assert torch.get_num_threads() == 4
        blas_after = [
            (c.filepath, c.get_num_threads())
            for c in ctrl.lib_controllers
            if c.user_api == "blas"
        ]
        omp_after = [
            (c.filepath, c.get_num_threads())
            for c in ctrl.lib_controllers
            if c.user_api == "openmp"
        ]
        assert blas_after == blas_before
        assert omp_after == omp_before
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_pool_growth_nested_reentry_and_auto_module_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pool scales cleanly on thread increase, handles nested calls, and refreshes on late module load."""
    import sys

    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")

    fake_mkl = _FakeThreadLocalLib(
        user_api="blas",
        internal_api="mkl",
        prefix="libmkl_rt",
        threading_layer="gnu",
        initial=8,
    )
    fake_late = _FakeThreadLocalLib(
        user_api="openmp", internal_api="openmp", prefix="libgomp_added", initial=8
    )
    active_libs: list[Any] = [fake_mkl]
    scan_count = 0

    class _FakeController:
        def __init__(self) -> None:
            nonlocal scan_count
            scan_count += 1
            self.lib_controllers = list(active_libs)

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)

    try:
        data = _hermitian_batch(12, 128, seed=31)

        # Start with 2 threads, grow to 4, then shrink back to 2.
        torch.set_num_threads(2)
        _parallel.batched_cpu_linalg(torch.linalg.eigvalsh, data)
        pool_2 = _parallel._POOL
        assert _parallel._POOL_CAPACITY == 2

        torch.set_num_threads(4)
        _parallel.batched_cpu_linalg(torch.linalg.eigvalsh, data)
        pool_4 = _parallel._POOL
        assert pool_4 is not pool_2
        assert _parallel._POOL_CAPACITY == 4

        torch.set_num_threads(2)
        _parallel.batched_cpu_linalg(torch.linalg.eigvalsh, data)
        assert _parallel._POOL is pool_4
        assert _parallel._POOL_CAPACITY == 4
        assert scan_count == 1

        # Nested batched_cpu_linalg inside a worker must run inline without deadlocking.
        def _nested_op(chunk: torch.Tensor) -> torch.Tensor:
            return _parallel.batched_cpu_linalg(torch.linalg.eigvalsh, chunk)

        torch.set_num_threads(4)
        nested_out = _parallel.batched_cpu_linalg(_nested_op, data)
        ref_out = torch.linalg.eigvalsh(data)
        assert torch.allclose(nested_out, ref_out, rtol=1e-12, atol=1e-12)

        # Simulate a lazy module import adding a new native OpenMP runtime.
        active_libs.append(fake_late)
        dummy_mod_name = "_qten_test_lazy_native_marker"
        monkeypatch.setitem(sys.modules, dummy_mod_name, object())
        seen_late: list[int] = []
        seen_lock = threading.Lock()

        def _check_late(chunk: torch.Tensor) -> torch.Tensor:
            with seen_lock:
                seen_late.append(fake_late.get_num_threads())
            return torch.linalg.eigvalsh(chunk)

        _parallel.batched_cpu_linalg(_check_late, data)
        assert scan_count == 2
        assert _parallel._POOL is pool_4
        assert seen_late and all(v == 1 for v in seen_late)
        assert fake_late.get_num_threads() == 8
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_submission_thread_creation_failure_drains_pool_before_restoring_and_rebuilds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When spawning the 2nd worker fails in submit(), in-flight/queued work finishes before limits/lock release."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")

    fake_pthreads = _FakeProcessWideLib(
        user_api="blas",
        internal_api="openblas",
        prefix="libscipy_openblas",
        threading_layer="pthreads",
        initial=6,
    )

    class _FakeController:
        def __init__(self) -> None:
            self.lib_controllers = [fake_pthreads]

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)

    orig_start = threading.Thread.start
    worker_starts = 0

    def _flaky_start(self: threading.Thread) -> None:
        nonlocal worker_starts
        if self.name.startswith("qten-linalg"):
            worker_starts += 1
            if worker_starts == 2:
                raise RuntimeError("simulated thread creation failure")
        return orig_start(self)

    try:
        torch.set_num_threads(4)
        # Pre-populate controller snapshot so the flaky Thread.start only hits worker creation.
        _parallel.refresh_threadpool_controller()
        monkeypatch.setattr(threading.Thread, "start", _flaky_start)

        saw_violation = False
        work_count = 0
        state_lock = threading.Lock()
        first_entered = threading.Event()
        caller_returned = threading.Event()

        def _slow_chunk(chunk: torch.Tensor) -> torch.Tensor:
            nonlocal saw_violation, work_count
            first_entered.set()
            time.sleep(0.08)
            # While any submitted/queued work executes, lock and single-thread limits must hold.
            violated = (
                caller_returned.is_set()
                or not _parallel._BATCH_LOCK.locked()
                or torch.get_num_threads() != 1
                or fake_pthreads.get_num_threads() != 1
            )
            with state_lock:
                work_count += 1
                if violated:
                    saw_violation = True
            return torch.linalg.eigvalsh(chunk)

        data = _hermitian_batch(12, 128, seed=41)
        with pytest.raises(RuntimeError, match="simulated thread creation failure"):
            _parallel.batched_cpu_linalg(_slow_chunk, data)
        caller_returned.set()

        assert first_entered.is_set()
        assert work_count >= 1
        assert not saw_violation
        # Broken shared pool must be detached, lock released, and limits restored.
        assert _parallel._POOL is None
        assert _parallel._POOL_CAPACITY == 0
        assert not _parallel._BATCH_LOCK.locked()
        assert torch.get_num_threads() == 4
        assert fake_pthreads.get_num_threads() == 6

        # Restoring Thread.start must allow the next call to rebuild a healthy pool seamlessly.
        monkeypatch.setattr(threading.Thread, "start", orig_start)
        actual = _parallel.batched_cpu_linalg(torch.linalg.eigvalsh, data)
        expected = torch.linalg.eigvalsh(data)
        assert torch.allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert _parallel._POOL is not None
        assert _parallel._POOL_CAPACITY == 4
        assert torch.get_num_threads() == 4
        assert fake_pthreads.get_num_threads() == 6
    finally:
        monkeypatch.setattr(threading.Thread, "start", orig_start)
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_legacy_global_mkl_and_unknown_backends_stay_process_wide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime scope detection keeps legacy global MKL and unknown backends under main-thread control."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")

    # Simulates threadpoolctl < 3.6 where MKLController called process-wide MKL_Set_Num_Threads.
    legacy_global_mkl = _FakeProcessWideLib(
        user_api="blas",
        internal_api="mkl",
        prefix="libmkl_rt",
        threading_layer="gnu",
        initial=8,
    )
    # Simulates an OpenMP-layer OpenBLAS controller with process-wide setter semantics.
    legacy_global_openblas = _FakeProcessWideLib(
        user_api="blas",
        internal_api="openblas",
        prefix="libopenblas",
        threading_layer="openmp",
        initial=8,
    )
    # Unknown BLAS and OpenMP backends must never be mutated permanently in workers.
    unknown_blas = _FakeProcessWideLib(
        user_api="blas",
        internal_api="custom_blas",
        prefix="libcustomblas",
        initial=8,
    )
    unknown_omp = _FakeProcessWideLib(
        user_api="openmp",
        internal_api="openmp",
        prefix="libunknown_omp",
        initial=8,
    )
    # Also test static fallback (initial=1 prevents empirical decrement probe).
    mkl_initial_1_legacy = _FakeProcessWideLib(
        user_api="blas",
        internal_api="mkl",
        prefix="libmkl_rt_old",
        threading_layer="gnu",
        initial=1,
    )

    class _LocalMKLInitial1(_FakeThreadLocalLib):
        check_symbols = ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads_Local")

    mkl_initial_1_modern = _LocalMKLInitial1(
        user_api="blas",
        internal_api="mkl",
        prefix="libmkl_rt_new",
        threading_layer="gnu",
        initial=1,
    )

    assert not _parallel._is_thread_local_controller(legacy_global_mkl)
    assert legacy_global_mkl.get_num_threads() == 8
    assert not _parallel._is_thread_local_controller(legacy_global_openblas)
    assert legacy_global_openblas.get_num_threads() == 8
    assert not _parallel._is_thread_local_controller(unknown_blas)
    assert not _parallel._is_thread_local_controller(unknown_omp)
    assert not _parallel._is_thread_local_controller(mkl_initial_1_legacy)
    assert _parallel._is_thread_local_controller(mkl_initial_1_modern)

    # End-to-end check: legacy global MKL is limited to 1 during batch by main thread and restored.
    class _FakeController:
        def __init__(self) -> None:
            self.lib_controllers = [legacy_global_mkl, unknown_blas]

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)
    main_tid = threading.get_ident()
    try:
        torch.set_num_threads(4)
        legacy_global_mkl.history.clear()
        unknown_blas.history.clear()
        seen: list[tuple[int, int]] = []
        seen_lock = threading.Lock()

        def _probe(chunk: torch.Tensor) -> torch.Tensor:
            with seen_lock:
                seen.append(
                    (
                        legacy_global_mkl.get_num_threads(),
                        unknown_blas.get_num_threads(),
                    )
                )
            return torch.linalg.eigvalsh(chunk)

        data = _hermitian_batch(8, 128, seed=43)
        _parallel.batched_cpu_linalg(_probe, data)

        assert seen and all(pair == (1, 1) for pair in seen)
        assert legacy_global_mkl.get_num_threads() == 8
        assert unknown_blas.get_num_threads() == 8
        # After the one-time scan probe, all runtime limit changes occur on main thread.
        assert all(tid == main_tid for tid, _ in unknown_blas.history)
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()


def test_scan_probes_each_controller_once_and_restores_on_probe_getter_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each controller is probed once per scan and restores limits if probe getter raises."""
    _reset_parallel_state()

    class _FlakyGetterProcessWideLib(_FakeProcessWideLib):
        def __init__(self) -> None:
            super().__init__(
                user_api="blas",
                internal_api="mkl",
                prefix="libmkl_rt_flaky",
                threading_layer="gnu",
                initial=24,
            )
            self.worker_set_count = 0
            self._main_tid = threading.get_ident()

        def set_num_threads(self, num_threads: int) -> None:
            if threading.get_ident() != self._main_tid:
                self.worker_set_count += 1
            super().set_num_threads(num_threads)

        def get_num_threads(self) -> int:
            if threading.get_ident() != self._main_tid:
                raise RuntimeError("simulated probe getter failure")
            return super().get_num_threads()

    class _CountingThreadLocalLib(_FakeThreadLocalLib):
        def __init__(self) -> None:
            super().__init__(
                user_api="openmp",
                internal_api="openmp",
                prefix="libgomp_count",
                initial=24,
            )
            self.worker_set_count = 0
            self._main_tid = threading.get_ident()

        def set_num_threads(self, num_threads: int) -> None:
            if threading.get_ident() != self._main_tid:
                self.worker_set_count += 1
            super().set_num_threads(num_threads)

    flaky_lib = _FlakyGetterProcessWideLib()
    counting_lib = _CountingThreadLocalLib()

    class _FakeController:
        def __init__(self) -> None:
            self.lib_controllers = [flaky_lib, counting_lib]

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)
    try:
        # Direct probe check: getter raises in probe worker after setter sets 1 -> must restore 24.
        assert _parallel._probe_controller_thread_local(flaky_lib) is None
        assert flaky_lib.get_num_threads() == 24
        assert flaky_lib.worker_set_count == 1

        # Full scan must probe each controller exactly once and partition without overlap.
        flaky_lib.worker_set_count = 0
        counting_lib.worker_set_count = 0
        tl, pw, _gen = _parallel._controller_snapshot()
        assert flaky_lib.worker_set_count == 1
        assert counting_lib.worker_set_count == 1
        assert flaky_lib.get_num_threads() == 24
        assert counting_lib.get_num_threads() == 24
        assert counting_lib in tl and counting_lib not in pw
        assert flaky_lib in pw and flaky_lib not in tl
    finally:
        _reset_parallel_state()


def test_torch_static_mkl_controller_pins_workers_without_disturbing_main_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Statically linked MKL inside libtorch_cpu is detected, classified thread-local, and pinned on workers."""
    prev_threads = torch.get_num_threads()
    _reset_parallel_state()
    monkeypatch.setenv("QTEN_BATCHED_LINALG", "1")

    class _FakeStaticMKLCDLL:
        def __init__(self, initial: int = 24) -> None:
            self._initial = initial
            self._per_thread: dict[int, int] = {}
            self._lock = threading.Lock()

            def _set_local(n: int) -> int:
                tid = threading.get_ident()
                with self._lock:
                    prev = self._per_thread.get(tid, 0)
                    self._per_thread[tid] = int(n)
                    return prev

            def _get_max() -> int:
                tid = threading.get_ident()
                with self._lock:
                    val = self._per_thread.get(tid, 0)
                    return self._initial if val == 0 else val

            self.MKL_Set_Num_Threads_Local = _set_local
            self.MKL_Get_Max_Threads = _get_max

    fake_cdll = _FakeStaticMKLCDLL(initial=24)
    static_ctrl = _parallel._TorchStaticMKLController(
        "/fake/libtorch_cpu.so", fake_cdll
    )  # type: ignore[arg-type]

    class _FakeController:
        def __init__(self) -> None:
            self.lib_controllers: list[Any] = []

    monkeypatch.setattr(_parallel, "ThreadpoolController", _FakeController)
    monkeypatch.setattr(
        _parallel,
        "_discover_torch_static_mkl_controllers",
        lambda existing: (static_ctrl,),
    )
    try:
        torch.set_num_threads(4)
        tl, pw, _gen = _parallel._controller_snapshot()
        assert static_ctrl in tl
        assert static_ctrl not in pw
        assert static_ctrl.get_num_threads() == 24

        worker_mkl_seen: list[int | None] = []
        seen_lock = threading.Lock()

        def _probe(chunk: torch.Tensor) -> torch.Tensor:
            with seen_lock:
                worker_mkl_seen.append(static_ctrl.get_num_threads())
            return torch.linalg.eigvalsh(chunk)

        data = _hermitian_batch(8, 128, seed=53)
        _parallel.batched_cpu_linalg(_probe, data)

        assert worker_mkl_seen and all(val == 1 for val in worker_mkl_seen)
        # Main thread's MKL must remain at 24 untouched.
        assert static_ctrl.get_num_threads() == 24
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(prev_threads)
        _reset_parallel_state()
