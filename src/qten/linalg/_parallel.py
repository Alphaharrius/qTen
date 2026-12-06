"""Split a large CPU batch of small matrices across single-thread workers.

One MKL/OpenMP region over thousands of tiny matrices oversubscribes a
dual-socket machine: each worker inherits the full OpenMP team. Workers pin
their own OpenMP team to one thread. The main thread's BLAS pool is limited
only while the chunks run, then restored, so matmul outside this split keeps
its original team.
"""

from __future__ import annotations

import atexit
import math
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from threadpoolctl import ThreadpoolController  # type: ignore[import-untyped]

_BATCH_LOCK = threading.Lock()
_POOL_LOCK = threading.Lock()
_CONTROLLER_LOCK = threading.Lock()
_POOLS: dict[int, ThreadPoolExecutor] = {}
_CONTROLLER: ThreadpoolController | None = None
# Limiters returned by ``ThreadpoolController.limit`` restore the previous
# team when they are exited. Keeping them alive leaves each worker pinned.
_WORKER_LIMITS: list[Any] = []


def _controller() -> ThreadpoolController:
    """Return the process-wide controller, scanning libraries at most once."""
    global _CONTROLLER
    if _CONTROLLER is not None:
        return _CONTROLLER
    with _CONTROLLER_LOCK:
        if _CONTROLLER is None:
            _CONTROLLER = ThreadpoolController()
        return _CONTROLLER


def _init_worker() -> None:
    """Pin this worker's OpenMP team to one thread for the life of the pool.

    The main thread has its own OpenMP ICV and is not modified. ``limit``
    applies immediately; retaining the object skips the restore that a
    ``with`` block would run on the way out.
    """
    controller = _controller()
    with _CONTROLLER_LOCK:
        limiter = controller.limit(limits=1, user_api="openmp")
    _WORKER_LIMITS.append(limiter)


def _executor(workers: int) -> ThreadPoolExecutor:
    pool = _POOLS.get(workers)
    if pool is not None:
        return pool
    with _POOL_LOCK:
        pool = _POOLS.get(workers)
        if pool is None:
            pool = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="qten-linalg",
                initializer=_init_worker,
            )
            _POOLS[workers] = pool
        return pool


def _shutdown_executors() -> None:
    with _POOL_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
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
        torch.set_num_threads(1)
        try:
            flat = data.reshape(batch, rows, cols)
            chunks = flat.tensor_split(workers, dim=0)
            with _controller().limit(limits=1, user_api="blas"):
                parts = list(_executor(workers).map(fn, chunks))
            return _restore_batch(parts, batch_shape)
        finally:
            torch.set_num_threads(n_threads)
    finally:
        _BATCH_LOCK.release()
