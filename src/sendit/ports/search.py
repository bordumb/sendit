"""Looking at finished trials and proposing new ones."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..domain.study import Range

type Space = Mapping[str, tuple[Any, ...] | Range]


@dataclass(frozen=True)
class Trial:
    """One group of settings that was tried. A higher value is always better."""

    params: Mapping[str, Any]
    status: Literal["running", "done", "failed", "stopped"]
    value: float | None = None
    curve: tuple[tuple[int, float], ...] = ()


class SearchPort(Protocol):
    """Chooses what to try next. It never sees anything but settings and scores."""

    def propose(
        self, space: Space, trials: Sequence[Trial], count: int, seed: int
    ) -> list[dict[str, Any]]:
        """Return up to `count` new settings. An empty list ends the search.

        The same arguments must always give the same answer.
        """
        ...

    def stop(self, trials: Sequence[Trial]) -> list[int]:
        """Return the positions of running trials that are not worth finishing."""
        ...
