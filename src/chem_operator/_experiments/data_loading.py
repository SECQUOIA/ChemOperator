"""Resolve machine-dependent data-loading choices for experiments."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import numpy as np
import psutil
import torch

DATA_CACHE_MODES = ("auto", "on", "off")
DEFAULT_RAM_FRACTION = 0.25


def _megabytes(value: int) -> str:
    return f"{value / 1024**2:.0f} MB"


@contextmanager
def _opened(value: Any):
    """Enter a split factory's context manager, or close a plain dataset on exit."""
    if isinstance(value, AbstractContextManager):
        with value as dataset:
            yield dataset
        return
    try:
        yield value
    finally:
        close = getattr(value, "close", None)
        if callable(close):
            close()


def _buffers(value: Any, found: dict[Any, int]) -> dict[Any, int]:
    """Collect the memory buffers a sample holds, each counted once.

    A tensor counts its whole storage, so views and broadcast expansions of one
    tensor are not counted twice.
    """
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        found[("tensor", storage.data_ptr())] = storage.nbytes()
    elif isinstance(value, np.ndarray):
        base = value if value.base is None else value.base
        found[("array", id(base))] = getattr(base, "nbytes", value.nbytes)
    elif isinstance(value, Mapping):
        for item in value.values():
            _buffers(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _buffers(item, found)
    return found


def sample_cache_nbytes(dataset: Any) -> int:
    """Estimate the memory that keeping every sample of ``dataset`` takes.

    Reads samples 0 and 1 only. Buffers the two samples share (a common grid,
    for example) are counted once; every other buffer is counted once per
    sample, so samples are assumed to be the same size.
    """
    count = len(dataset)
    if count == 0:
        return 0
    # Hold both samples: a freed sample's memory could be reused and look shared.
    samples = [dataset[index] for index in range(min(count, 2))]
    first = _buffers(samples[0], {})
    shared = first.keys() & _buffers(samples[1], {}).keys() if count > 1 else set()
    own = sum(size for key, size in first.items() if key not in shared)
    return own * count + sum(first[key] for key in shared)


def estimate_cache_nbytes(
    factory: Callable[[str], Any],
    splits: Sequence[str],
) -> int:
    """Estimate the memory that caching ``splits`` takes, without caching them.

    ``factory(split)`` opens one split without caching. It returns either a
    context manager that yields the dataset (a split factory, such as one built
    with ``reader_split``) or the dataset itself, which is closed after its
    estimate. A dataset with ``estimated_cache_nbytes()`` reports its own
    estimate. Any other is estimated from its samples with
    :func:`sample_cache_nbytes`.
    """
    total = 0
    for split in splits:
        with _opened(factory(split)) as dataset:
            own = getattr(dataset, "estimated_cache_nbytes", None)
            total += int(own()) if callable(own) else sample_cache_nbytes(dataset)
    return total


def resolve_data_cache(
    args: argparse.Namespace,
    factory: Callable[[str], Any],
    splits: Sequence[str] = ("train", "valid", "test"),
    *,
    ram_fraction: float = DEFAULT_RAM_FRACTION,
) -> bool:
    """Decide whether datasets keep their arrays in memory for this run.

    ``--data-cache on`` and ``off`` are used as given. ``auto`` caches when the
    estimated bytes of every split opened together, multiplied by
    ``max(1, --num-workers)`` because each DataLoader worker fills its own
    cache and by ``--concurrent-trials`` because each running tuning trial opens
    its own datasets, fit within ``ram_fraction`` of the RAM available now.

    ``factory(split)`` opens one split without caching (see
    :func:`estimate_cache_nbytes`). Pass the run's own split factory with the
    cache off, so the estimate counts what the run will keep in memory.

    The result is stored on ``args`` as ``cache_data`` (with the estimate as
    ``data_cache_estimate_bytes``) so dataset factories and the run manifest
    can read it.
    """
    mode = getattr(args, "data_cache", "auto")
    if mode not in DATA_CACHE_MODES:
        raise ValueError(f"--data-cache must be one of {DATA_CACHE_MODES}.")
    if not 0 < ram_fraction <= 1:
        raise ValueError("ram_fraction must be in (0, 1].")

    estimate: int | None = None
    if mode == "auto":
        copies = max(1, int(getattr(args, "num_workers", 0)))
        copies *= max(1, int(getattr(args, "concurrent_trials", 1)))
        try:
            estimate = estimate_cache_nbytes(factory, splits) * copies
        except (AttributeError, TypeError, OSError, KeyError) as error:
            print(f"data cache: auto -> off (could not estimate size: {error})")
            enabled = False
        else:
            budget = int(psutil.virtual_memory().available * ram_fraction)
            enabled = estimate <= budget
            print(
                f"data cache: auto -> {'on' if enabled else 'off'} "
                f"(est. {_megabytes(estimate)}; budget {_megabytes(budget)})"
            )
    else:
        enabled = mode == "on"
        print(f"data cache: {mode}")

    args.cache_data = enabled
    args.data_cache_estimate_bytes = estimate
    return enabled


def data_loading_provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Return the data-loading facts to record in a run manifest."""
    return {
        "num_workers": int(getattr(args, "num_workers", 0)),
        "data_cache": getattr(args, "data_cache", None),
        "cache_data": getattr(args, "cache_data", None),
        "cache_estimate_bytes": getattr(args, "data_cache_estimate_bytes", None),
    }
