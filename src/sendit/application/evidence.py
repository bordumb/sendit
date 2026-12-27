"""From finished jobs to paired differences and verdicts."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any, Literal

from ..domain.evidence import (
    Comparison,
    Correction,
    Estimate,
    Verdict,
    holm,
    holm_range,
    shares,
    verdict,
)
from ..domain.jobs import Job, JobKind
from ..domain.primitives import DomainModel, canonical_digest, plain
from ..domain.study import Claim, StudyDocument
from ..ports.statistics import StatisticsPort
from .history import experiment_failed
from .state import JobState, JobStatus

type Records = Callable[[str], Mapping[str, Any]]


@dataclass(frozen=True)
class Reading:
    """One value of a metric, or the reason there is none."""

    arm: str
    seed: int
    part: str
    job: Job
    config: Mapping[str, Any]
    status: Literal["ok", "failed", "missing"]
    value: float | None = None
    state: JobState | None = None


def readings(document: StudyDocument, states: Mapping[str, JobState], metric: str) -> list[Reading]:
    """Find the metric in every job that reports it, or should have.

    With an evaluator only its scores count, so a number the experiment logs about itself
    can never decide a claim.
    """
    jobs = [s.job for s in states.values() if s.job.arm is not None]
    if document.evaluator is not None and any(is_score(document, job) for job in jobs):
        wanted = {(job.stage, job.task) for job in jobs if is_score(document, job)}
    else:
        wanted = {
            (s.job.stage, s.job.task)
            for s in states.values()
            if metric in _values(s) or metric in _non_finite(s)
        } or _last_steps(jobs)
    found = []
    for job in jobs:
        if (job.stage, job.task) not in wanted:
            continue
        state = states[job.id]
        value = _values(state).get(metric)
        status: Literal["ok", "failed", "missing"] = "missing"
        if state.status is JobStatus.DONE and value is not None:
            status = "ok"
        elif (
            state.status is JobStatus.DONE and metric in _non_finite(state)
        ) or _broken(job, states):
            status = "failed"
        found.append(
            Reading(
                arm=job.arm or "",
                seed=job.seed,
                part=_part(job),
                job=job,
                config=config_of(job, states),
                status=status,
                value=value if status == "ok" else None,
                state=state,
            )
        )
    return found


def is_score(document: StudyDocument, job: Job) -> bool:
    """Whether a job is the evaluator's, including a repeated one."""
    return document.evaluator is not None and job.stage == "score"


def _values(state: JobState) -> dict[str, float]:
    if state.status is not JobStatus.DONE:
        return {}
    raw = (state.result or {}).get("values", {})
    return {
        name: float(value)
        for name, value in raw.items()
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    }


def _non_finite(state: JobState) -> dict[str, str]:
    if state.status is not JobStatus.DONE:
        return {}
    result = state.result or {}
    found = {str(name): str(label) for name, label in result.get("non_finite", {}).items()}
    for name, value in result.get("values", {}).items():
        if isinstance(value, float) and not math.isfinite(value):
            found.setdefault(str(name), str(value))
    return found


def _last_steps(jobs: Sequence[Job]) -> set[tuple[str, str]]:
    needed = {parent.job_id for job in jobs for parent in job.parents}
    return {(job.stage, job.task) for job in jobs if job.id not in needed}


def _broken(job: Job, states: Mapping[str, JobState]) -> bool:
    state = states.get(job.id)
    if state is not None and experiment_failed(state):
        return True
    return any(
        _broken(states[parent.job_id].job, states)
        for parent in job.parents
        if parent.job_id in states
    )


def _part(job: Job) -> str:
    axes = [f"{name}={value}" for name, value in job.axes.items() if name != "arm"]
    return " ".join([job.task, *axes])


def config_of(job: Job, states: Mapping[str, JobState]) -> Mapping[str, Any]:
    """Return the settings behind a job. A scoring job has those of the job it scores."""
    if job.params or not job.parents:
        return job.params
    first = states.get(job.parents[0].job_id)
    return config_of(first.job, states) if first else job.params


def config_key(config: Mapping[str, Any]) -> str:
    """Name a set of settings, whatever order they are in."""
    return canonical_digest(plain(config))


@dataclass(frozen=True)
class Cell:
    """One arm on one seed, averaged over tasks."""

    status: Literal["ok", "failed", "missing"]
    value: float | None
    parts: tuple[Reading, ...]


def cells(found: Sequence[Reading]) -> dict[tuple[str, int], Cell]:
    """Combine readings into one value for each arm and seed. Repeats are left out."""
    groups: dict[tuple[str, int], list[Reading]] = {}
    for item in found:
        if item.job.kind is not JobKind.REPEAT:
            groups.setdefault((item.arm, item.seed), []).append(item)
    result = {}
    for key, parts in groups.items():
        kinds = {part.status for part in parts}
        status: Literal["ok", "failed", "missing"] = (
            "failed" if "failed" in kinds else "missing" if "missing" in kinds else "ok"
        )
        value = fmean(p.value for p in parts if p.value is not None) if status == "ok" else None
        result[key] = Cell(status, value, tuple(parts))
    return result


class ClaimResult(DomainModel):
    """The answer to one claim."""

    claim: Claim
    comparisons: tuple[Comparison, ...]
    pairs: int
    tasks: dict[str, dict[str, float]] = {}

    @property
    def deciding(self) -> tuple[Comparison, ...]:
        """The comparisons the claim stands on."""
        return tuple(item for item in self.comparisons if item.decides)

    @property
    def answer(self) -> str:
        """Whether the claim holds, in a word or two."""
        kinds = [item.verdict for item in self.deciding]
        if Verdict.INCOMPLETE in kinds:
            return "Incomplete"
        return "Holds" if all(kind.better for kind in kinds) else "Not shown"


def judge(
    claim: Claim,
    document: StudyDocument,
    states: Mapping[str, JobState],
    statistics: StatisticsPort,
    rate: float,
    records: Records | None = None,
) -> ClaimResult:
    """Compare the treatment with each baseline and name a verdict for each."""
    found = readings(document, states, claim.metric)
    table = cells(found)
    failure = document.confirm.failure_value if document.confirm else None
    if claim.unit == "item":
        paired = _by_item(claim, table, failure, records)
    else:
        paired = _by_seed(claim, table, failure)
    split = shares(claim.baselines, claim.correction, claim.main_rival, rate)
    estimates: dict[str, Estimate] = {}
    for share in split:
        pairs = paired[share.baseline]
        if pairs.differences and not pairs.missing:
            sizes = pairs.sizes if any(size != 1 for size in pairs.sizes) else None
            estimates[share.baseline] = statistics.estimate(pairs.differences, share.level, sizes)
    passed = (
        holm({name: item.p for name, item in estimates.items()}, rate)
        if claim.correction is Correction.HOLM and len(estimates) == len(split)
        else frozenset()
    )
    comparisons = []
    for share in split:
        pairs, estimate = paired[share.baseline], estimates.get(share.baseline)
        low = estimate.low if estimate else None
        high = estimate.high if estimate else None
        kind = verdict(low, high, claim.min_effect) if estimate else Verdict.INCOMPLETE
        if estimate and share.baseline in passed:
            everything = len(passed) == len(split)
            low, high = holm_range(estimate, passed=True, all_passed=everything)
            if estimate.mean < 0:
                kind = Verdict.WORSE
            elif low == 0.0:
                small = high is not None and high < claim.min_effect
                kind = Verdict.SMALL if small else Verdict.UNCERTAIN
            else:
                kind = verdict(low, high, claim.min_effect)
        comparisons.append(
            Comparison(
                baseline=share.baseline,
                decides=share.decides,
                estimate=estimate,
                low=low,
                high=high,
                verdict=kind,
                missing_pairs=pairs.missing,
                failed_pairs=pairs.failed,
                treatment_mean=_mean(claim.treatment, table, failure),
                baseline_mean=_mean(share.baseline, table, failure),
            )
        )
    count = max((len(pairs.differences) for pairs in paired.values()), default=0)
    return ClaimResult(
        claim=claim, comparisons=tuple(comparisons), pairs=count, tasks=_tasks(claim, table)
    )


@dataclass
class _Pairs:
    differences: list[float]
    sizes: list[int]
    missing: int = 0
    failed: int = 0


def _seeds(table: Mapping[tuple[str, int], Cell], arms: Sequence[str]) -> list[int]:
    return sorted({seed for arm, seed in table if arm in arms})


def _by_seed(
    claim: Claim, table: Mapping[tuple[str, int], Cell], failure: float | None
) -> dict[str, _Pairs]:
    found = {}
    sign = 1 if claim.better == "higher" else -1
    for baseline in claim.baselines:
        pairs = _Pairs([], [])
        for seed in _seeds(table, (claim.treatment, baseline)):
            pair = [table.get((arm, seed)) for arm in (claim.treatment, baseline)]
            pairs.failed += any(cell is not None and cell.status == "failed" for cell in pair)
            known = [
                value
                for cell in pair
                if cell is not None
                and (value := failure if cell.status == "failed" else cell.value) is not None
            ]
            if len(known) < 2:
                pairs.missing += 1
            else:
                pairs.differences.append(sign * (known[0] - known[1]))
                pairs.sizes.append(1)
        found[baseline] = pairs
    return found


def _by_item(
    claim: Claim,
    table: Mapping[tuple[str, int], Cell],
    failure: float | None,
    records: Records | None,
) -> dict[str, _Pairs]:
    """Pair results by test item, averaged over seeds, and keep grouped items together."""
    if records is None:
        raise ValueError("claims about items need the saved results")
    sign = 1 if claim.better == "higher" else -1
    scores: dict[str, list[list[float]]] = {}
    groups: list[Any] | None = None
    broken = dict.fromkeys((claim.treatment, *claim.baselines), 0)
    failed = dict.fromkeys((claim.treatment, *claim.baselines), 0)
    for (arm, _), cell in sorted(table.items()):
        if arm not in broken:
            continue
        failed[arm] += cell.status == "failed"
        broken[arm] += cell.status != "ok" and (cell.status != "failed" or failure is None)
        for part in cell.parts:
            if part.status != "ok" or part.state is None or part.state.result is None:
                continue
            record = records(part.state.result["record"]["sha256"])
            values = (record.get("items") or {}).get(claim.metric)
            if not isinstance(values, list) or not values:
                raise ValueError(
                    f"{part.job.key} has no per-item scores. For unit = 'item', return "
                    f'{{"items": {{"{claim.metric}": [...]}}}} from the scoring function'
                )
            finite_items: list[float] = []
            diverged = False
            for value in values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float)
                    or not math.isfinite(value)
                ):
                    diverged = True
                    break
                finite_items.append(float(value))
            if diverged:
                failed[arm] += 1
                broken[arm] += failure is None
                continue
            scores.setdefault(arm, []).append(finite_items)
            groups = groups or record.get("groups")
    found = {}
    lengths = {len(row) for rows in scores.values() for row in rows}
    if len(lengths) > 1:
        raise ValueError("the arms were scored on different numbers of items")
    length = lengths.pop() if lengths else 0
    if groups is not None and len(groups) != length:
        raise ValueError("'groups' must name one group for each item")

    def average(arm: str) -> list[float]:
        rows = scores.get(arm, []) + [[failure or 0.0] * length] * (failed[arm] - broken[arm])
        return [fmean(column) for column in zip(*rows, strict=True)]

    for baseline in claim.baselines:
        lost = broken[claim.treatment] + broken[baseline]
        count = failed[claim.treatment] + failed[baseline]
        if lost or not length or baseline not in scores or claim.treatment not in scores:
            found[baseline] = _Pairs([], [], missing=max(1, lost), failed=count)
            continue
        a, b = average(claim.treatment), average(baseline)
        sums: dict[Any, tuple[float, int]] = {}
        for index in range(length):
            key = index if groups is None else str(groups[index])
            total, size = sums.get(key, (0.0, 0))
            sums[key] = (total + sign * (a[index] - b[index]), size + 1)
        found[baseline] = _Pairs(
            [total for total, _ in sums.values()], [n for _, n in sums.values()], failed=count
        )
    return found


def _mean(arm: str, table: Mapping[tuple[str, int], Cell], failure: float | None) -> float | None:
    values = [
        failure if cell.status == "failed" else cell.value
        for (name, _), cell in table.items()
        if name == arm
    ]
    known = [value for value in values if value is not None]
    return fmean(known) if known and len(known) == len(values) else None


def _tasks(claim: Claim, table: Mapping[tuple[str, int], Cell]) -> dict[str, dict[str, float]]:
    """Show each task apart, because an average can hide a loss on one of them."""
    values: dict[str, dict[str, list[float]]] = {}
    for (arm, _), cell in table.items():
        if arm in (claim.treatment, *claim.baselines):
            for part in cell.parts:
                if part.value is not None:
                    values.setdefault(part.part, {}).setdefault(arm, []).append(part.value)
    if len(values) < 2:
        return {}
    return {
        part: {arm: fmean(found) for arm, found in sorted(arms.items())}
        for part, arms in sorted(values.items())
    }


def repeat_noise(found: Sequence[Reading]) -> tuple[float, int] | None:
    """Return the mean difference between a job and its repeat, and how many there were."""
    originals = {
        (item.arm, item.seed, item.part): item.value
        for item in found
        if item.job.kind is not JobKind.REPEAT and item.value is not None
    }
    gaps = [
        abs(item.value - originals[key])
        for item in found
        if item.job.kind is JobKind.REPEAT
        and item.value is not None
        and (key := (item.arm, item.seed, item.part)) in originals
    ]
    return (fmean(gaps), len(gaps)) if gaps else None
