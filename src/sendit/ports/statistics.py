"""Turning paired differences into a range."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..domain.evidence import Estimate


class StatisticsPort(Protocol):
    """A test and the range that goes with it."""

    @property
    def name(self) -> str:
        """How the report names the method."""
        ...

    @property
    def custom(self) -> bool:
        """Whether this is somebody's own method."""
        ...

    def estimate(
        self, differences: Sequence[float], level: float, sizes: Sequence[int] | None = None
    ) -> Estimate:
        """Test whether differences center on zero, and give the matching range.

        `sizes` says how many results each difference sums over, when they come in groups.
        """
        ...

    def odds(self, pairs: int, effect: float, noise: float, level: float) -> float:
        """Return the approximate odds of detecting a real difference."""
        ...
