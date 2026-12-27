"""What paired results say about a claim. Plain values and rules, no number crunching."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import Field

from .primitives import DomainModel, FiniteFloat

ERROR_RATE = 0.05


class Verdict(StrEnum):
    """What one comparison shows, in the words the report uses."""

    ENOUGH = "Better, by enough to matter"
    UNCERTAIN = "Better, size uncertain"
    SMALL = "Better, but too small to matter"
    NONE = "No meaningful improvement"
    OPEN = "Inconclusive"
    WORSE = "Worse"
    INCOMPLETE = "Incomplete"

    @property
    def better(self) -> bool:
        """Whether the treatment beat the baseline."""
        return self in (Verdict.ENOUGH, Verdict.UNCERTAIN, Verdict.SMALL)


class Estimate(DomainModel):
    """A mean paired difference, its p-value and the range that matches the test.

    A missing end means the data are too few to limit the range on that side.
    """

    pairs: int
    mean: FiniteFloat
    p: FiniteFloat
    level: FiniteFloat
    low: FiniteFloat | None
    high: FiniteFloat | None


def verdict(low: float | None, high: float | None, min_effect: float) -> Verdict:
    """Name the verdict for a range of differences, where higher is better."""
    if low is not None and low > 0:
        if low > min_effect:
            return Verdict.ENOUGH
        return Verdict.SMALL if high is not None and high < min_effect else Verdict.UNCERTAIN
    if high is not None and high < 0:
        return Verdict.WORSE
    return Verdict.NONE if high is not None and high < min_effect else Verdict.OPEN


class Correction(StrEnum):
    """How a claim against several baselines keeps false wins at 5%."""

    PRIMARY = "primary"
    HOLM = "holm"
    BONFERRONI = "bonferroni"


class Share(DomainModel):
    """The error rate one comparison may use, and whether it decides the claim."""

    baseline: str
    level: float
    decides: bool = True


def shares(
    baselines: Sequence[str], correction: Correction, primary: str | None, rate: float
) -> tuple[Share, ...]:
    """Split the error rate between baselines.

    With a primary baseline, that one comparison decides and uses the whole rate. The others
    support it, and share a separate rate among themselves.
    """
    if correction is not Correction.PRIMARY or len(baselines) == 1:
        return tuple(Share(baseline=name, level=rate / len(baselines)) for name in baselines)
    others = len(baselines) - 1
    return tuple(
        Share(baseline=name, level=rate)
        if name == primary
        else Share(baseline=name, level=rate / others, decides=False)
        for name in baselines
    )


def holm(p_values: Mapping[str, float], rate: float) -> frozenset[str]:
    """Return which comparisons Holm's step-down method accepts as real differences."""
    passed: list[str] = []
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    for index, (name, p) in enumerate(ordered):
        if p > rate / (len(ordered) - index) + 1e-12:
            break
        passed.append(name)
    return frozenset(passed)


def holm_range(
    estimate: Estimate, *, passed: bool, all_passed: bool
) -> tuple[float | None, float | None]:
    """Return the range that agrees with Holm's decision.

    Holm spends the error rate on finding which differences are real. Only when all of them
    are does any remain for saying how large they are, so until then a real difference is
    known to be above zero and no more.
    """
    low, high = estimate.low, estimate.high
    if not passed:
        # The strict range can never exclude zero here, because Holm accepts at least as much.
        return low, high
    if estimate.mean > 0:
        return (max(low or 0.0, 0.0) if all_passed else 0.0), high
    return low, (min(high or 0.0, 0.0) if all_passed else 0.0)


class Comparison(DomainModel):
    """One treatment against one baseline."""

    baseline: str
    decides: bool = True
    estimate: Estimate | None = None
    low: FiniteFloat | None = None
    high: FiniteFloat | None = None
    verdict: Verdict = Field(strict=False)
    missing_pairs: int = 0
    failed_pairs: int = 0
    treatment_mean: FiniteFloat | None = None
    baseline_mean: FiniteFloat | None = None


__all__ = [
    "ERROR_RATE",
    "Comparison",
    "Correction",
    "Estimate",
    "Share",
    "Verdict",
    "holm",
    "holm_range",
    "shares",
    "verdict",
]
