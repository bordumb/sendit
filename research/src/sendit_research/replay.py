"""Replay an ordered stream under caller-defined prediction and equality."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from operator import eq


class FrozenModelChanged(RuntimeError):
    """A snapshot changed during an evaluation that requires a frozen model."""


@dataclass(frozen=True)
class ReplayResult:
    """Number of predictions checked and zero-based positions that differ."""

    checked: int
    mismatch_indices: tuple[int, ...]

    @property
    def matched(self) -> bool:
        """Whether every replayed prediction matched."""
        return not self.mismatch_indices


def replay[Input, Output, Expected](
    predict: Callable[[Input], Output],
    inputs: Iterable[Input],
    expected: Iterable[Expected],
    *,
    snapshot: Callable[[], bytes],
    equal: Callable[[Output, Expected], bool] = eq,
) -> ReplayResult:
    """Replay every prediction and check frozen bytes at each comparison boundary.

    Snapshot only the frozen model. A predictor may update separate per-stream
    state. Supply a custom comparator for structured outputs or a declared tolerance.
    """
    frozen = snapshot()
    if not isinstance(frozen, bytes):
        raise TypeError("snapshot must return immutable bytes")

    checked = 0
    mismatches: list[int] = []
    # Separate sentinels from valid observations, including None.
    end = object()
    input_stream = iter(inputs)
    expected_stream = iter(expected)
    while True:
        try:
            item = next(input_stream)
        except StopIteration:
            if next(expected_stream, end) is not end:
                raise ValueError(f"extra expected output at index {checked}") from None
            break
        try:
            wanted = next(expected_stream)
        except StopIteration:
            raise ValueError(f"missing expected output at index {checked}") from None
        try:
            if not equal(predict(item), wanted):
                mismatches.append(checked)
        finally:
            if snapshot() != frozen:
                raise FrozenModelChanged(f"frozen model changed at index {checked}")
        checked += 1

    if snapshot() != frozen:
        raise FrozenModelChanged("frozen model changed at end of replay")
    return ReplayResult(checked, tuple(mismatches))
