"""Optional study-side utilities for deterministic, frozen verification.

Copy into a study only after validating that the keys contain all state influences.
No connection to scheduling or to any particular tensor library.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Groups:
    """Stable first occurrences and the inverse of a single batch of reads or writes."""

    first: tuple[int, ...]
    inverse: tuple[int, ...]

    def restore(self, results: Sequence[T]) -> list[T]:
        """Restore aliases without changing the number of scored observations."""
        if len(results) != len(self.first):
            raise ValueError("incomplete unique results")
        return [results[i] for i in self.inverse]


def group(parent: Sequence[int], identities: Sequence[tuple[bytes, ...]]) -> Groups:
    """Group exact identities under equal parents. Start a fresh root at every reset."""
    seen: dict[tuple[int, tuple[bytes, ...]], int] = {}
    first = []
    inverse = []
    for i, (node, key) in enumerate(zip(parent, identities, strict=True)):
        if (
            type(node) is not int
            or node < 0
            or not isinstance(key, tuple)
            or not key
            or any(not isinstance(x, bytes) or not x for x in key)
        ):
            raise ValueError("require complete immutable identity fields")
        token = (node, key)
        if token not in seen:
            seen[token] = len(first)
            first.append(i)
        inverse.append(seen[token])
    return Groups(tuple(first), tuple(inverse))


@dataclass(frozen=True)
class Limits:
    """Capacity after reserving the shared read-only bank and OS headroom."""

    workers: int
    cores: int
    threads_per_worker: int
    available_bytes: int
    worker_bytes: int

    def concurrency(self) -> int:
        """Fail if even the reference worker cannot safely fit."""
        if any(type(v) is not int or v <= 0 for v in vars(self).values()):
            raise ValueError("invalid resource bound")
        count = min(
            self.workers,
            self.cores // self.threads_per_worker,
            self.available_bytes // self.worker_bytes,
        )
        if not count:
            raise ValueError("insufficient capacity for one worker")
        return count


def ordered[ID: Hashable, T, U](
    work: Iterable[tuple[ID, T]],
    run: Callable[[ID, T], tuple[ID, U]],
    limits: Limits,
) -> list[tuple[ID, U]]:
    """Bound outstanding tasks and validate every returned ID before accepting the set."""
    workers = limits.concurrency()
    units = list(work)
    expected = set()
    for key, _ in units:
        if key is None or key == "" or key in expected:
            raise ValueError("missing or duplicate ID")
        expected.add(key)
    done: dict[ID, U] = {}

    def take(key: ID, result: tuple[ID, U]) -> None:
        returned, value = result
        if key != returned or returned in done:
            raise ValueError("wrong result ID")
        done[key] = value

    if workers == 1:
        for key, data in units:
            take(key, run(key, data))
    else:
        remaining = iter(units)
        pool = ThreadPoolExecutor(max_workers=workers)
        pending = {}
        try:
            while True:
                while len(pending) < workers:
                    unit = next(remaining, None)
                    if unit is None:
                        break
                    key, data = unit
                    pending[pool.submit(run, key, data)] = key
                if not pending:
                    break
                complete, _ = wait(pending, return_when=FIRST_COMPLETED)
                for f in complete:
                    take(pending.pop(f), f.result())
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    if done.keys() != expected:
        raise ValueError("missing units")
    return [(key, done[key]) for key, _ in units]
