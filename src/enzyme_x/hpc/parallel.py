"""Controlled CPU parallelism (Sprint 4D, §12).

Two nested levels of parallelism are the classic HPC footgun (outer joblib
workers × inner BLAS threads). Enzyme-X budgets explicitly:

- :func:`thread_budget` computes per-worker native thread caps from the
  affinity count and the *declared* outer parallelism.
- :func:`native_thread_env` is a context manager that sets
  OMP/MKL/OPENBLAS thread env vars for the block (effective for libraries
  that read them at call time; already-initialised thread pools are
  handled via threadpoolctl when available).
- :func:`parallel_map` runs a joblib-backed map with ``n_jobs`` bounded by
  the same budget — never unbounded by default.

Budgets are advisory at the Python level and hard at the scheduler level:
the resource planner allocates cpus-per-worker and schedulers pass them
through, so total threads <= affinity count by construction.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

from enzyme_x.hpc.hardware import discover_hardware

T = TypeVar("T")
R = TypeVar("R")

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def affinity_count(hardware: dict[str, Any] | None = None) -> int:
    hw = hardware or discover_hardware()
    cpu = hw.get("cpu") or {}
    if cpu.get("affinity_count"):
        return int(cpu["affinity_count"])
    return int(hw.get("cpu_count") or 1)


def thread_budget(outer_workers: int = 1, hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    """Native-thread cap per outer worker so the product fits affinity."""
    total = affinity_count(hardware)
    outer = max(1, int(outer_workers))
    per_worker = max(1, total // outer)
    return {
        "affinity_cpus": total,
        "outer_workers": outer,
        "native_threads_per_worker": per_worker,
        "total_threads": per_worker * outer,
        "oversubscribed": per_worker * outer > total,
    }


@contextmanager
def native_thread_env(threads: int) -> Iterator[dict[str, str]]:
    """Temporarily cap native BLAS/OpenMP threads (restores prior values)."""
    saved = {name: os.environ.get(name) for name in _THREAD_ENV_VARS}
    value = str(max(1, int(threads)))
    for name in _THREAD_ENV_VARS:
        os.environ[name] = value
    pool_cm = None
    try:
        try:
            from threadpoolctl import threadpool_limits

            pool_cm = threadpool_limits(limits=max(1, int(threads)))
            pool_cm.__enter__()
        except Exception:  # noqa: BLE001 - env vars still apply to new pools
            pool_cm = None
        yield dict.fromkeys(_THREAD_ENV_VARS, value)
    finally:
        if pool_cm is not None:
            try:
                pool_cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        for name, previous in saved.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


def parallel_map(
    func: Callable[[T], R],
    items: Sequence[T],
    *,
    n_jobs: int = 1,
    hardware: dict[str, Any] | None = None,
) -> list[R]:
    """Joblib-backed map with the outer budget enforced (order preserved)."""
    budget = thread_budget(n_jobs, hardware)
    effective = min(int(n_jobs), budget["affinity_cpus"]) if n_jobs > 0 else budget["affinity_cpus"]
    if effective <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    from joblib import Parallel, delayed

    with native_thread_env(budget["native_threads_per_worker"]):
        return Parallel(n_jobs=effective)(delayed(func)(item) for item in items)
