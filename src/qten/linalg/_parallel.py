"""Split a large CPU batch of small matrices across single-thread workers.

One MKL/OpenMP region over thousands of tiny matrices oversubscribes a
dual-socket machine: each worker can otherwise spawn its own OpenMP or BLAS
team. A single process-wide worker pool is shared across all batch sizes so
varying chunk counts never accumulate extra executors. Each worker pins every
thread-local OpenMP and BLAS runtime (such as ``libgomp``, ``libiomp``,
``libomp``, MKL, and OpenMP-backed OpenBLAS) to one thread on that worker
without altering the main thread. Process-wide pools (such as pthreads-backed
OpenBLAS, BLIS, or MSVC OpenMP) are limited to one thread on the calling
thread only while the batch executes and restored on exit, including on worker
exceptions.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from contextlib import contextmanager
import ctypes
import math
import os
from pathlib import Path
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

import torch
from threadpoolctl import ThreadpoolController  # type: ignore[import-untyped]

_BATCH_LOCK = threading.Lock()
_POOL_LOCK = threading.Lock()
_CONTROLLER_LOCK = threading.Lock()

_POOL: ThreadPoolExecutor | None = None
_POOL_CAPACITY: int = 0

_CONTROLLER: ThreadpoolController | None = None
_THREAD_LOCAL_LIBS: tuple[Any, ...] = ()
_PROCESS_WIDE_LIBS: tuple[Any, ...] = ()
_CONTROLLER_LIB_KEYS: tuple[tuple[Any, ...], ...] = ()
_CONTROLLER_GEN: int = 0
_CONTROLLER_MODULE_COUNT: int = -1

_WORKER_STATE = threading.local()


_THREAD_LOCAL_OMP_PREFIXES = ("libgomp", "libiomp", "libomp")


class _TorchStaticMKLController:
    """Thread-local MKL controller for PyTorch builds that link MKL into ``libtorch_cpu``.

    ``threadpoolctl`` matches standalone ``libmkl_rt`` filenames and does not
    discover MKL statically linked inside ``libtorch_cpu.so``. When
    ``MKL_Set_Num_Threads_Local`` is exported by ``libtorch_cpu``, workers must
    pin it to 1 or MKL spawns a full OpenMP team per worker when
    ``MKL_NUM_THREADS > 1`` is set in the environment.
    """

    user_api = "blas"
    internal_api = "mkl"
    prefix = "libtorch_cpu"
    threading_layer = None
    check_symbols = ("MKL_Set_Num_Threads_Local",)

    def __init__(self, filepath: str, dynlib: ctypes.CDLL) -> None:
        self.filepath = filepath
        self.dynlib = dynlib
        # Only bind the C API symbol (by-value int); lowercase mkl_* symbols use Fortran pointer ABI.
        set_fn = getattr(dynlib, "MKL_Set_Num_Threads_Local", None)
        if set_fn is None:
            raise AttributeError("MKL_Set_Num_Threads_Local not found")
        set_fn.argtypes = [ctypes.c_int]
        set_fn.restype = ctypes.c_int
        self._set_local = set_fn

        get_fn = getattr(dynlib, "MKL_Get_Max_Threads", None)
        if get_fn is not None:
            get_fn.argtypes = []
            get_fn.restype = ctypes.c_int
        self._get_max = get_fn

    def get_num_threads(self) -> int | None:
        if self._get_max is None:
            return None
        return int(self._get_max())

    def set_num_threads(self, num_threads: int) -> None:
        self._set_local(int(num_threads))


def _discover_torch_static_mkl_controllers(
    existing_libs: tuple[Any, ...],
) -> tuple[Any, ...]:
    """Return a controller for static MKL inside ``libtorch_cpu`` if present and uncovered."""
    torch_file = getattr(torch, "__file__", None)
    if not torch_file:
        return ()
    lib_dir = Path(torch_file).resolve().parent / "lib"
    if not lib_dir.is_dir():
        return ()
    existing_paths: set[str] = set()
    for lib in existing_libs:
        fp = getattr(lib, "filepath", None)
        if fp:
            try:
                existing_paths.add(os.path.realpath(str(fp)))
            except OSError:
                existing_paths.add(str(fp))

    candidates = (
        lib_dir / "libtorch_cpu.so",
        lib_dir / "libtorch_cpu.dylib",
        lib_dir / "torch_cpu.dll",
    )
    found: list[Any] = []
    for cand in candidates:
        if not cand.is_file():
            continue
        real = os.path.realpath(str(cand))
        if real in existing_paths:
            continue
        try:
            dynlib = ctypes.CDLL(real)
        except OSError:
            continue
        if hasattr(dynlib, "MKL_Set_Num_Threads_Local"):
            try:
                found.append(_TorchStaticMKLController(real, dynlib))
                existing_paths.add(real)
            except AttributeError:
                continue
    return tuple(found)


def _method_uses_symbol(obj: Any, method_name: str, symbol: str) -> bool:
    """Inspect a controller method's bytecode constants for a native symbol name."""
    method = getattr(obj, method_name, None)
    code = getattr(method, "__code__", None)
    if code is None:
        return False
    return symbol in getattr(code, "co_consts", ())


def _static_thread_local_hint(lib: Any) -> bool:
    """Conservative feature check used when runtime probing is inconclusive."""
    user_api = getattr(lib, "user_api", None)
    internal_api = getattr(lib, "internal_api", None)
    prefix = str(getattr(lib, "prefix", "") or "").lower()
    if user_api == "openmp":
        # libgomp/libiomp/libomp use per-thread nthreads-var ICVs; vcomp and unknown runtimes do not.
        return any(prefix.startswith(p) for p in _THREAD_LOCAL_OMP_PREFIXES)
    if internal_api == "mkl":
        # threadpoolctl >= 3.6 uses MKL_Set_Num_Threads_Local; older releases used global MKL_Set_Num_Threads.
        symbols = getattr(lib, "check_symbols", ()) or ()
        if "MKL_Set_Num_Threads_Local" in symbols or _method_uses_symbol(
            lib, "set_num_threads", "MKL_Set_Num_Threads_Local"
        ):
            dynlib = getattr(lib, "dynlib", None)
            return dynlib is None or hasattr(dynlib, "MKL_Set_Num_Threads_Local")
        return False
    if internal_api == "openblas":
        if getattr(lib, "threading_layer", None) != "openmp":
            return False
        # Newer threadpoolctl routes OpenMP-backed OpenBLAS through per-thread omp_set_num_threads.
        return _method_uses_symbol(
            lib, "_real_set_num_threads", "omp_set_num_threads"
        ) or _method_uses_symbol(lib, "set_num_threads", "omp_set_num_threads")
    return False


def _is_candidate_thread_local(lib: Any) -> bool:
    """Return True for backend families that may provide per-thread limits."""
    user_api = getattr(lib, "user_api", None)
    internal_api = getattr(lib, "internal_api", None)
    prefix = str(getattr(lib, "prefix", "") or "").lower()
    if user_api == "openmp":
        return any(prefix.startswith(p) for p in _THREAD_LOCAL_OMP_PREFIXES)
    if internal_api == "mkl":
        return True
    if internal_api == "openblas":
        return getattr(lib, "threading_layer", None) == "openmp"
    return False


def _probe_controller_thread_local(lib: Any) -> bool | None:
    """Empirically verify whether ``lib.set_num_threads(1)`` affects only the calling thread.

    Runs at most once per controller scan on candidate backends when the current
    limit is ``>= 2`` (strictly shrinking to ``1`` on a short-lived probe thread
    and restoring the caller's setting on exit). Returns ``None`` if probing is
    inconclusive or thread creation fails.
    """
    get_fn = getattr(lib, "get_num_threads", None)
    set_fn = getattr(lib, "set_num_threads", None)
    if not callable(get_fn) or not callable(set_fn):
        return None
    prev = get_fn()
    if prev is None or int(prev) < 2:
        return None
    prev_i = int(prev)
    observed: list[int | None] = []
    probe_error: list[BaseException] = []

    def _probe() -> None:
        try:
            set_fn(1)
            val = get_fn()
            observed.append(None if val is None else int(val))
        except BaseException as exc:  # pragma: no cover - defensive
            probe_error.append(exc)

    thread = threading.Thread(target=_probe, name="qten-linalg-probe", daemon=True)
    started = False
    try:
        try:
            thread.start()
            started = True
        except RuntimeError:
            return None
        thread.join()
        if probe_error or not observed:
            return None
        worker_val = observed[0]
        main_val = get_fn()
        main_i = None if main_val is None else int(main_val)
    finally:
        if started:
            try:
                cur_val = get_fn()
            except BaseException:
                cur_val = None
            if cur_val != prev_i:
                set_fn(prev_i)
    if worker_val != 1:
        return False
    if main_i == prev_i:
        return True
    if main_i == 1:
        return False
    return None


def _is_thread_local_controller(lib: Any) -> bool:
    """Return True only when ``lib.set_num_threads`` is confirmed thread-local.

    Backends whose per-thread semantics cannot be confirmed (including legacy
    process-wide MKL setters, pthreads OpenBLAS, BLIS, MSVC OpenMP, or unknown
    controllers) are conservatively treated as process-wide so workers never
    permanently mutate process-global thread counts.
    """
    if not _is_candidate_thread_local(lib):
        return False
    probed = _probe_controller_thread_local(lib)
    if probed is not None:
        return probed
    return _static_thread_local_hint(lib)


def _controller_key(lib: Any) -> tuple[Any, ...]:
    return (
        getattr(lib, "filepath", None),
        getattr(lib, "prefix", None),
        getattr(lib, "user_api", None),
        getattr(lib, "internal_api", None),
        getattr(lib, "threading_layer", None),
    )


def _scan_controllers_locked() -> tuple[tuple[Any, ...], tuple[Any, ...], int]:
    """Scan loaded native threadpools; caller must hold ``_CONTROLLER_LOCK``."""
    global _CONTROLLER, _THREAD_LOCAL_LIBS, _PROCESS_WIDE_LIBS
    global _CONTROLLER_LIB_KEYS, _CONTROLLER_GEN, _CONTROLLER_MODULE_COUNT

    controller = ThreadpoolController()
    base_libs = tuple(getattr(controller, "lib_controllers", ()))
    libs = base_libs + _discover_torch_static_mkl_controllers(base_libs)
    local_libs: list[Any] = []
    global_libs: list[Any] = []
    for lib in libs:
        if _is_thread_local_controller(lib):
            local_libs.append(lib)
        else:
            global_libs.append(lib)
    thread_local = tuple(local_libs)
    process_wide = tuple(global_libs)
    keys = tuple(_controller_key(lib) for lib in libs)

    _CONTROLLER = controller
    _THREAD_LOCAL_LIBS = thread_local
    _PROCESS_WIDE_LIBS = process_wide
    _CONTROLLER_MODULE_COUNT = len(sys.modules)
    if keys != _CONTROLLER_LIB_KEYS or _CONTROLLER_GEN == 0:
        _CONTROLLER_LIB_KEYS = keys
        _CONTROLLER_GEN += 1
    return _THREAD_LOCAL_LIBS, _PROCESS_WIDE_LIBS, _CONTROLLER_GEN


def refresh_threadpool_controller() -> int:
    """Rescan loaded BLAS/OpenMP libraries and return the controller generation.

    Existing worker threads apply updated thread-local limits lazily on their
    next task without recreating the executor.
    """
    with _CONTROLLER_LOCK:
        _tl, _pw, gen = _scan_controllers_locked()
        return gen


def _controller_snapshot() -> tuple[tuple[Any, ...], tuple[Any, ...], int]:
    """Return ``(thread_local_libs, process_wide_libs, gen)`` without holding any lock after return."""
    mod_count = len(sys.modules)
    if _CONTROLLER is not None and mod_count == _CONTROLLER_MODULE_COUNT:
        return _THREAD_LOCAL_LIBS, _PROCESS_WIDE_LIBS, _CONTROLLER_GEN
    with _CONTROLLER_LOCK:
        if _CONTROLLER is not None and len(sys.modules) == _CONTROLLER_MODULE_COUNT:
            return _THREAD_LOCAL_LIBS, _PROCESS_WIDE_LIBS, _CONTROLLER_GEN
        return _scan_controllers_locked()


def _pin_worker_thread_local(thread_local_libs: tuple[Any, ...], gen: int) -> None:
    """Pin all thread-local OpenMP/BLAS runtimes on the current worker thread to 1."""
    if getattr(_WORKER_STATE, "applied_gen", -1) == gen:
        return
    for lib in thread_local_libs:
        lib.set_num_threads(1)
    _WORKER_STATE.applied_gen = gen


@contextmanager
def _limit_process_wide_libs(process_wide_libs: tuple[Any, ...]) -> Iterator[None]:
    """Temporarily limit process-wide BLAS/OpenMP pools to 1 thread and restore on exit."""
    if not process_wide_libs:
        yield
        return
    saved: list[tuple[Any, int]] = []
    try:
        for lib in process_wide_libs:
            prev = lib.get_num_threads()
            lib.set_num_threads(1)
            if prev is not None and int(prev) > 0:
                saved.append((lib, int(prev)))
        yield
    finally:
        for lib, prev in saved:
            lib.set_num_threads(prev)


def _executor(capacity: int) -> ThreadPoolExecutor:
    """Return the single shared executor with at least ``capacity`` worker slots.

    Caller must hold ``_BATCH_LOCK`` so any grown replacement shuts down an
    idle pool cleanly without racing active tasks.
    """
    global _POOL, _POOL_CAPACITY
    pool = _POOL
    if pool is not None and _POOL_CAPACITY >= capacity:
        return pool
    old_pool: ThreadPoolExecutor | None = None
    with _POOL_LOCK:
        if _POOL is not None and _POOL_CAPACITY >= capacity:
            return _POOL
        old_pool = _POOL
        _POOL = ThreadPoolExecutor(
            max_workers=capacity,
            thread_name_prefix="qten-linalg",
        )
        _POOL_CAPACITY = capacity
        new_pool = _POOL
    if old_pool is not None:
        old_pool.shutdown(wait=True)
    return new_pool


def _discard_executor(pool: ThreadPoolExecutor) -> None:
    """Detach a broken shared executor so subsequent calls recreate a fresh pool."""
    global _POOL, _POOL_CAPACITY
    with _POOL_LOCK:
        if _POOL is pool:
            _POOL = None
            _POOL_CAPACITY = 0


def _shutdown_executors() -> None:
    global _POOL, _POOL_CAPACITY
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
        _POOL_CAPACITY = 0
    if pool is not None:
        pool.shutdown(wait=False)


atexit.register(_shutdown_executors)


def _batching_enabled() -> bool:
    flag = os.environ.get("QTEN_BATCHED_LINALG", "1").strip().lower()
    return flag not in {"0", "false", "off"}


def _cat_batch(parts: list[torch.Tensor], batch_shape: torch.Size) -> torch.Tensor:
    merged = torch.cat(parts, dim=0)
    return merged.reshape(*batch_shape, *merged.shape[1:])


def _restore_batch(parts: list[Any], batch_shape: torch.Size) -> Any:
    first = parts[0]
    if isinstance(first, tuple):
        return tuple(
            _cat_batch([part[index] for part in parts], batch_shape)
            for index in range(len(first))
        )
    return _cat_batch(parts, batch_shape)


def batched_cpu_linalg(fn: Callable[[torch.Tensor], Any], data: torch.Tensor) -> Any:
    """Run ``fn`` on a CPU batch, one intra-op thread per chunk.

    GPU tensors, gradients, small workloads, and ``QTEN_BATCHED_LINALG=0``
    call ``fn(data)`` directly. A nested call while a split is already running
    does the same, so the pool cannot wait on itself.
    """
    if not _batching_enabled():
        return fn(data)
    if data.device.type != "cpu" or data.ndim < 3 or data.requires_grad:
        return fn(data)
    n_threads = torch.get_num_threads()
    if n_threads <= 1:
        return fn(data)
    batch_shape = data.shape[:-2]
    batch = math.prod(batch_shape)
    rows, cols = data.shape[-2], data.shape[-1]
    if batch < 4 or batch * rows * cols < 65536:
        return fn(data)
    workers = min(n_threads, batch)
    if workers <= 1:
        return fn(data)
    if not _BATCH_LOCK.acquire(blocking=False):
        return fn(data)
    try:
        # Obtain controller snapshot before submitting work; never hold
        # _CONTROLLER_LOCK across worker execution.
        thread_local_libs, process_wide_libs, gen = _controller_snapshot()
        pool = _executor(n_threads)
        flat = data.reshape(batch, rows, cols)
        chunks = flat.tensor_split(workers, dim=0)

        def _run_chunk(chunk: torch.Tensor) -> Any:
            _pin_worker_thread_local(thread_local_libs, gen)
            return fn(chunk)

        torch.set_num_threads(1)
        try:
            with _limit_process_wide_libs(process_wide_libs):
                futures = []
                try:
                    for chunk in chunks:
                        futures.append(pool.submit(_run_chunk, chunk))
                except BaseException:
                    # CPython ThreadPoolExecutor.submit enqueues work before spawning
                    # threads, so a failed submit can leave queued work with no Future
                    # returned. Detach the broken pool and drain/cancel all work while
                    # still holding _BATCH_LOCK and single-thread native limits.
                    _discard_executor(pool)
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                try:
                    parts = [fut.result() for fut in futures]
                except BaseException:
                    for fut in futures:
                        fut.cancel()
                    wait_futures(futures)
                    raise
            return _restore_batch(parts, batch_shape)
        finally:
            torch.set_num_threads(n_threads)
    finally:
        _BATCH_LOCK.release()
