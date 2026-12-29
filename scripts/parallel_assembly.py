"""Assemble independent local parts in a fixed order using bounded CPU workers."""

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor


def assemble[Item, Part, Result](
    inputs: Sequence[Item],
    build: Callable[[Item], Part],
    combine: Callable[[list[Part]], Result],
    *,
    workers: int = 4,
) -> Result:
    """Validate each part in build, then combine once in input order in the parent.

    A build must be independently reproducible and picklable. Run inside a
    guarded main, with no shared outputs and one library thread per process.
    The serial path allows comparisons on the exact same inputs.
    """
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer from 1 through 8")
    if len(inputs) == 0:
        raise ValueError("assembly needs at least one input")
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    count = min(workers, len(inputs), available)
    if count == 1:
        return combine([build(item) for item in inputs])
    # Spawn keeps native runtime initialization out of a forked process.
    with ProcessPoolExecutor(
        max_workers=count, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        parts = list(pool.map(build, inputs, chunksize=1))
    return combine(parts)
