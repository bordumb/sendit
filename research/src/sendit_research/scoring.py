"""Score requirements at the granularity chosen by the caller."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite


def require_name(value: object, what: str) -> None:
    """Require a nonempty textual identifier without normalizing it."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a nonempty string")


def finite_score(value: object, what: str) -> None:
    """Reject nonfinite and nonnumeric values without losing integer precision."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a finite number")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{what} must be a finite number")


@dataclass(frozen=True)
class Score:
    """Failed requirements in the order declared by the caller."""

    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether all requirements passed for this observation."""
        return not self.failures

    @property
    def first_failure(self) -> str | None:
        """The earliest failed requirement in the declared order."""
        return self.failures[0] if self.failures else None


def score_observation(scores: Mapping[str, float], floors: Mapping[str, float]) -> Score:
    """Compare finite scores to inclusive floors on the same observation."""
    if not floors:
        raise ValueError("at least one requirement is required")
    if scores.keys() != floors.keys():
        raise ValueError("scores must cover exactly the declared requirements")
    failed: list[str] = []
    for name, floor in floors.items():
        require_name(name, "requirement")
        finite_score(floor, f"floor for {name!r}")
        value = scores[name]
        finite_score(value, f"score for {name!r}")
        if value < floor:
            failed.append(name)
    return Score(tuple(failed))
