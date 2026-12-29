"""Align and summarize caller-defined units under paired interventions."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import mean

from .scoring import finite_score, require_name


@dataclass(frozen=True)
class Pair[Baseline, Candidate]:
    """The two observations for one stable identifier."""

    id: str
    baseline: Baseline
    candidate: Candidate


def _index[Value](observations: Iterable[tuple[str, Value]], side: str) -> dict[str, Value]:
    values: dict[str, Value] = {}
    for observation_id, value in observations:
        require_name(observation_id, "observation ID")
        if observation_id in values:
            raise ValueError(f"duplicate {side} observation ID {observation_id!r}")
        values[observation_id] = value
    return values


def align_pairs[Baseline, Candidate](
    baseline: Iterable[tuple[str, Baseline]],
    candidate: Iterable[tuple[str, Candidate]],
) -> tuple[Pair[Baseline, Candidate], ...]:
    """Match equal sets of unique IDs, preserving baseline order."""
    left = _index(baseline, "baseline")
    right = _index(candidate, "candidate")
    if left.keys() != right.keys():
        missing = sorted(left.keys() - right.keys())
        extra = sorted(right.keys() - left.keys())
        raise ValueError(f"unmatched observations: missing {missing!r}, extra {extra!r}")
    return tuple(Pair(key, value, right[key]) for key, value in left.items())


@dataclass(frozen=True)
class BinaryChanges:
    """Counts of paired successes gained, lost, and preserved."""

    gained: int
    lost: int
    unchanged: int

    @property
    def net(self) -> int:
        """The number of gains less the number of losses."""
        return self.gained - self.lost


def binary_changes(
    baseline: Iterable[tuple[str, bool]],
    candidate: Iterable[tuple[str, bool]],
) -> BinaryChanges:
    """Count changes in binary outcomes at the same IDs."""
    gained = lost = unchanged = 0
    for pair in align_pairs(baseline, candidate):
        if not isinstance(pair.baseline, bool) or not isinstance(pair.candidate, bool):
            raise ValueError(f"observation {pair.id!r} requires two boolean outcomes")
        if pair.baseline == pair.candidate:
            unchanged += 1
        elif pair.candidate:
            gained += 1
        else:
            lost += 1
    return BinaryChanges(gained, lost, unchanged)


@dataclass(frozen=True)
class UnitEffect:
    """The signed candidate-minus-baseline effect on one declared unit."""

    id: str
    difference: float
    group: str | None


@dataclass(frozen=True)
class GroupEffect:
    """The mean effect among units bearing a caller-supplied group label."""

    group: str
    count: int
    mean: float


@dataclass(frozen=True)
class MatchedEffects:
    """Descriptive effects in baseline order and means by declared group."""

    units: tuple[UnitEffect, ...]
    mean: float
    groups: tuple[GroupEffect, ...]


def matched_effects(
    baseline: Iterable[tuple[str, float]],
    candidate: Iterable[tuple[str, float]],
    *,
    groups: Mapping[str, str] | None = None,
) -> MatchedEffects:
    """Compute signed effects and equally weighted means over caller-defined units.

    Use one score per correlated unit for a unit-level mean. Group labels are for
    descriptive breakdowns and do not imply statistical independence.
    """
    pairs = align_pairs(baseline, candidate)
    if not pairs:
        raise ValueError("at least one paired unit is required to calculate effects")
    if groups is not None and groups.keys() != {pair.id for pair in pairs}:
        raise ValueError("group membership must cover exactly the paired unit IDs")

    units: list[UnitEffect] = []
    by_group: dict[str, list[float]] = {}
    for pair in pairs:
        finite_score(pair.baseline, f"baseline score for {pair.id!r}")
        finite_score(pair.candidate, f"candidate score for {pair.id!r}")
        difference = pair.candidate - pair.baseline
        finite_score(difference, f"effect for {pair.id!r}")
        group = None
        if groups is not None:
            group = groups[pair.id]
            require_name(group, "group label")
            by_group.setdefault(group, []).append(difference)
        units.append(UnitEffect(pair.id, difference, group))
    summaries = tuple(
        GroupEffect(group, len(effects), mean(effects)) for group, effects in by_group.items()
    )
    return MatchedEffects(tuple(units), mean(unit.difference for unit in units), summaries)


def joint_passes(
    conditions: Mapping[str, Iterable[tuple[str, bool]]],
) -> tuple[str, ...]:
    """Return IDs passing every named condition, ordered by the first panel.

    Include a binary outcome for every unit, even those failing earlier conditions.
    Unit definitions, decision thresholds and any minimum count belong to the caller.
    """
    if not conditions:
        raise ValueError("at least one condition is required")
    passed: dict[str, bool] | None = None
    for name, rows in conditions.items():
        require_name(name, "condition")
        panel = _index(rows, name)
        if not panel or any(type(value) is not bool for value in panel.values()):
            raise ValueError("each condition must contain explicit boolean outcomes")
        if passed is None:
            passed = panel
        elif panel.keys() != passed.keys():
            raise ValueError(f"unmatched observations in {name!r}")
        else:
            for key in passed:
                passed[key] &= panel[key]
    assert passed is not None
    return tuple(key for key, ok in passed.items() if ok)
