"""Derive verification points from actual execution order, independent of the generator."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass


def _positions(steps: Iterable[int], length: int) -> set[int]:
    found: set[int] = set()
    for step in steps:
        if type(step) is not int or not 0 <= step < length or step in found:
            raise ValueError(f"invalid or repeated step {step!r} for length {length}")
        found.add(step)
    return found


@dataclass(frozen=True)
class ScheduleCoverage:
    """Zero-based checks required to cover each observed signature and explicit extras."""

    length: int
    boundaries: tuple[tuple[Hashable, int, int], ...]
    steps: tuple[int, ...]

    def verify(self, observed: Iterable[int]) -> None:
        """Fail on missing coverage or invalid steps. Allow additional unique checks."""
        actual = _positions(observed, self.length)
        missing = set(self.steps) - actual
        if missing:
            raise ValueError(f"missing verification steps {sorted(missing)}")


def schedule_coverage(
    signatures: Iterable[Hashable],
    *,
    expected: Iterable[Hashable] | None = None,
    extra: Iterable[int] = (),
) -> ScheduleCoverage:
    """Collect first and last occurrences in one pass over an ordered schedule.

    Supply an independent expected set to catch schedules that omit a whole case.
    A singleton is checked once. Different signatures must compare unequal.
    """
    first: dict[Hashable, int] = {}
    last: dict[Hashable, int] = {}
    length = 0
    for key in signatures:
        if key is None:
            raise ValueError("missing execution signature")
        first.setdefault(key, length)
        last[key] = length
        length += 1
    if not length:
        raise ValueError("empty schedule")
    if expected is not None:
        required = set(expected)
        if first.keys() != required:
            raise ValueError(
                f"signature mismatch: missing {required - first.keys()!r}, "
                f"unexpected {first.keys() - required!r}"
            )
    steps = _positions(extra, length) | set(first.values()) | set(last.values())
    return ScheduleCoverage(
        length,
        tuple((key, i, last[key]) for key, i in first.items()),
        tuple(sorted(steps)),
    )
