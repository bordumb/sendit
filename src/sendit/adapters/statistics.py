"""The exact sign-flip test, with the standard library only.

If a treatment does nothing, each paired difference is as likely to be negative as positive.
Flipping the signs in every possible way shows how unusual the observed mean is. Flipping a
set of signs lowers the total by twice the sum of that set, so the test only needs to count
sets of differences whose sum is not positive. The range is every shift the test accepts.
"""

from __future__ import annotations

import importlib
import math
import random
from bisect import bisect_right
from collections.abc import Callable, Sequence
from functools import lru_cache
from statistics import NormalDist, fmean

from ..domain.evidence import Estimate

EXACT_PAIRS = 20
RANDOM_FLIPS = 100_000
_SEED = 20270203
_SIMULATIONS = 2000
_CHUNK = 12


def _sums(values: Sequence[float]) -> list[float]:
    found = [0.0]
    for value in values:
        found += [item + value for item in found]
    return found


class _Exact:
    """Counts every set of differences by combining two sorted halves."""

    def __init__(self, totals: Sequence[float], sizes: Sequence[int]) -> None:
        self._totals, self._sizes = totals, sizes
        self.all = 2 ** len(totals)

    def not_positive(self, shift: float, slack: float) -> int:
        """Count sets, including the empty one, whose shifted sum is at most zero."""
        moved = [t - shift * n for t, n in zip(self._totals, self._sizes, strict=True)]
        half = len(moved) // 2
        left, right = sorted(_sums(moved[:half])), sorted(_sums(moved[half:]))
        count, at = 0, len(right)
        for item in left:
            while at and right[at - 1] + item > slack:
                at -= 1
            if not at:
                break
            count += at
        return count


class _Sampled:
    """Draws random sets with a fixed seed, so the same data always give the same answer."""

    def __init__(self, totals: Sequence[float], sizes: Sequence[int]) -> None:
        flips = random.Random(_SEED)
        self.all = RANDOM_FLIPS + 1
        sums, counts = [0.0] * RANDOM_FLIPS, [0] * RANDOM_FLIPS
        for start in range(0, len(totals), _CHUNK):
            part, held = totals[start : start + _CHUNK], sizes[start : start + _CHUNK]
            table, numbers = _sums(part), [int(x) for x in _sums(held)]
            picks = flips.choices(range(len(table)), k=RANDOM_FLIPS)
            sums = [total + table[pick] for total, pick in zip(sums, picks, strict=True)]
            counts = [total + numbers[pick] for total, pick in zip(counts, picks, strict=True)]
        # A set's shifted sum is at most zero exactly when its mean is at most the shift.
        self._means = sorted(s / n for s, n in zip(sums, counts, strict=True) if n)
        self._empty = RANDOM_FLIPS - len(self._means) + 1

    def not_positive(self, shift: float, slack: float) -> int:
        """Count sampled sets, plus the data as they are."""
        return self._empty + bisect_right(self._means, shift + slack)


class SignFlip:
    """Exact up to 20 pairs, 100,000 random flips above that."""

    name = "exact sign-flip"
    custom = False

    def estimate(
        self, differences: Sequence[float], level: float, sizes: Sequence[int] | None = None
    ) -> Estimate:
        """Return the mean difference, its p-value and the matching range."""
        if not differences:
            raise ValueError("there are no pairs to compare")
        held = [1] * len(differences) if sizes is None else list(sizes)
        if len(held) != len(differences) or any(size < 1 for size in held):
            raise ValueError("group sizes must be positive and match the number of pairs")
        totals = [float(item) for item in differences]
        if not all(math.isfinite(item) for item in totals):
            raise ValueError("paired differences must be finite numbers")
        if not math.isfinite(level) or not (0.0 < level <= 1.0):
            raise ValueError("significance level must be finite and in (0, 1]")
        kind = _Exact if len(totals) <= EXACT_PAIRS else _Sampled
        upper, lower = kind(totals, held), kind([-t for t in totals], held)
        mean = math.fsum(totals) / sum(held)
        scale = max(max(abs(t) for t in totals), 1e-300)
        slack = 1e-9 * scale
        side = upper if mean >= 0 else lower
        p = 1.0 if mean == 0 else min(1.0, 2 * side.not_positive(0.0, slack) / side.all)
        reach = max(abs(t / n - mean) for t, n in zip(totals, held, strict=True))
        low = _edge(upper, mean, reach, level, slack)
        high = _edge(lower, -mean, reach, level, slack)
        return Estimate(
            pairs=len(totals),
            mean=mean,
            p=p,
            level=level,
            low=low,
            high=None if high is None else -high,
        )

    def odds(self, pairs: int, effect: float, noise: float, level: float) -> float:
        """Simulate how often a real difference would be found."""
        if noise <= 0:
            return 1.0 if 2 / 2**pairs <= level else 0.0
        return _odds(pairs, round(effect / noise, 3), level)


def _edge(
    sets: _Exact | _Sampled, mean: float, reach: float, level: float, slack: float
) -> float | None:
    """Find the smallest shift the test still accepts."""
    needed = level * sets.all / 2

    def accepted(shift: float) -> bool:
        return sets.not_positive(shift, slack) > needed + 1e-9

    bad, good = mean - reach - 1.0 - abs(mean), mean
    if accepted(bad):
        return None
    if reach == 0:
        return mean
    bad = mean - reach * (1 + 1e-6) - slack
    for _ in range(60):
        middle = (bad + good) / 2
        if middle in (bad, good) or good - bad < 1e-12 * max(1.0, abs(mean)):
            break
        bad, good = (bad, middle) if accepted(middle) else (middle, good)
    return good


@lru_cache(maxsize=512)
def _odds(pairs: int, ratio: float, level: float) -> float:
    if 2 / 2**pairs > level:
        return 0.0
    if pairs > EXACT_PAIRS:
        # The test behaves like a t-test here, and this is its usual large-sample formula.
        z = NormalDist().inv_cdf(1 - level / 2)
        critical = z + (z**3 + z) / (4 * (pairs - 1))
        return NormalDist().cdf(ratio * math.sqrt(pairs) - critical)
    draw, wins = random.Random(_SEED + pairs), 0
    needed = level * 2**pairs / 2
    for _ in range(_SIMULATIONS):
        sample = [draw.gauss(ratio, 1.0) for _ in range(pairs)]
        if fmean(sample) > 0:
            wins += _Exact(sample, [1] * pairs).not_positive(0.0, 0.0) <= needed
    return wins / _SIMULATIONS


class CustomStatistics:
    """Somebody's own test, named as `module:function` in the frozen plan.

    The function takes the differences and the level, and returns `(p, low, high)`.
    """

    custom = True

    def __init__(self, name: str, function: Callable[..., tuple[float, float, float]]) -> None:
        """Remember the function."""
        self.name = name
        self._function = function

    def estimate(
        self, differences: Sequence[float], level: float, sizes: Sequence[int] | None = None
    ) -> Estimate:
        """Call the function."""
        if not differences:
            raise ValueError("there are no pairs to compare")
        totals = [float(item) for item in differences]
        if not all(math.isfinite(item) for item in totals):
            raise ValueError("paired differences must be finite numbers")
        if sizes is not None and any(size != 1 for size in sizes):
            raise ValueError("a custom test cannot be used with grouped items")
        p, low, high = self._function(totals, level)
        return Estimate(
            pairs=len(totals),
            mean=fmean(totals),
            p=float(p),
            level=level,
            low=None if low is None else float(low),
            high=None if high is None else float(high),
        )

    def odds(self, pairs: int, effect: float, noise: float, level: float) -> float:
        """Use the default test's odds, as the closest known answer."""
        return SignFlip().odds(pairs, effect, noise, level)


def find(name: str) -> SignFlip | CustomStatistics:
    """Return a test by its name in the plan.

    Raises:
        ValueError: If there is none.
    """
    if name == "sign-flip":
        return SignFlip()
    module, _, function = name.partition(":")
    if not function:
        raise ValueError(f"there is no test called {name!r}. Use sign-flip, or module:function")
    return CustomStatistics(name, getattr(importlib.import_module(module), function))
