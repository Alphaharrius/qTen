"""Process-level runtime configuration helpers for QTen."""

from __future__ import annotations

import torch

__all__ = ["get_num_threads", "set_num_threads"]


def get_num_threads() -> int:
    """Return the current number of intra-op CPU threads."""
    return int(torch.get_num_threads())


def set_num_threads(threads: int) -> None:
    """Set the number of intra-op CPU threads.

    Parameters
    ----------
    threads : int
        Positive integer thread count.
    """
    if isinstance(threads, bool) or not isinstance(threads, int):
        raise TypeError(f"threads must be an int, got {type(threads).__name__}.")
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}.")
    torch.set_num_threads(threads)
