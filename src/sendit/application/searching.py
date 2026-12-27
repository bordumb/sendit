"""Growing a run from its own results. Every addition names the jobs that led to it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, Literal

from ..domain.jobs import Job
from ..domain.primitives import plain
from ..domain.study import Search, StudyDocument
from ..ports.search import SearchPort, Trial
from .compiler import Compiler, Facts, Selection
from .evidence import config_key, config_of, is_score
from .state import JobState, JobStatus, RunState
from .tuning import numbered


@dataclass
class TrialGroup:
    """All jobs of one trial: every seed and stage of one group of settings."""

    arm: str | None
    params: dict[str, Any]
    states: list[JobState] = field(default_factory=list)


def search_metric(document: StudyDocument) -> tuple[str, str]:
    """Return what the search improves, and in which direction.

    Raises:
        ValueError: If the study does not say.
    """
    search, claim = document.search, document.claims[0] if document.claims else None
    metric = (search.metric if search else None) or (claim.metric if claim else None)
    better = (search.better if search else None) or (claim.better if claim else None)
    if metric is None or better is None:
        raise ValueError("[search] needs metric and better, or a claim to take them from")
    return metric, better


def groups(search: Search, jobs: Mapping[str, JobState]) -> dict[str, TrialGroup]:
    """Sort a run's jobs into trials, in the order they were proposed."""
    found: dict[str, TrialGroup] = {}
    for state in jobs.values():
        config = plain(config_of(state.job, jobs))
        params = {name: config[name] for name in search.space if name in config}
        if len(params) < len(search.space):
            continue
        key = config_key({"arm": state.job.arm, "params": params})
        group = found.setdefault(key, TrialGroup(state.job.arm, params))
        group.states.append(state)
    return found


def judge_trial(
    document: StudyDocument, group: TrialGroup, curves: Mapping[str, Sequence[tuple[int, float]]]
) -> Trial:
    """Turn a trial's jobs into one score, where higher is better."""
    metric, better = search_metric(document)
    sign = 1.0 if better == "higher" else -1.0
    jobs = [state.job for state in group.states]
    # With an evaluator only its score counts, as in the final report.
    scored = any(is_score(document, job) for job in jobs)
    values = [
        state.result["values"][metric]
        for state in group.states
        if state.status is JobStatus.DONE
        and state.result
        and metric in state.result["values"]
        and (is_score(document, state.job) or not scored)
    ]
    statuses = {state.status for state in group.states}
    status: Literal["running", "done", "failed", "stopped"] = "running"
    if all(item.final for item in statuses):
        status = "done"
        if statuses & {JobStatus.CANCELLED, JobStatus.MISSING}:
            status = "stopped"
        if JobStatus.FAILED in statuses or (status == "done" and not values):
            status = "failed"
    search = document.search
    watch = search.watch if search is not None else None
    lines = [curves[state.job.id] for state in group.states if curves.get(state.job.id)]
    curve = _average(lines) if watch else ()
    turn = sign if search is None or search.watch_better is None else 1.0
    if search is not None and search.watch_better == "lower":
        turn = -1.0
    return Trial(
        params=group.params,
        status=status,
        value=sign * fmean(values) if status == "done" else None,
        curve=tuple((step, turn * value) for step, value in curve),
    )


def _average(lines: Sequence[Sequence[tuple[int, float]]]) -> tuple[tuple[int, float], ...]:
    """Average the curves of several seeds, as far as all of them have come."""
    shared = set.intersection(*(set(dict(line)) for line in lines)) if lines else set()
    tables = [dict(line) for line in lines]
    return tuple((step, fmean(table[step] for table in tables)) for step in sorted(shared))


@dataclass(frozen=True)
class NextStep:
    """What the search wants now."""

    jobs: tuple[Job, ...] = ()
    because: tuple[str, ...] = ()
    stop: tuple[str, ...] = ()


class SearchDriver:
    """Runs one search. All it knows is in the run, so a restart changes nothing."""

    def __init__(self, document: StudyDocument, facts: Facts, method: SearchPort) -> None:
        """Remember the study and the way to search.

        Raises:
            ValueError: If the study has no usable [search] table.
        """
        if document.search is None:
            raise ValueError("the study has no [search] table")
        if document.study.fixed:
            raise ValueError("a search adds jobs, so it cannot be used with study.fixed = true")
        search_metric(document)
        self._document = document
        self._search = document.search
        self._compiler = Compiler(document, facts)
        self._method = method

    def next(
        self,
        jobs: Mapping[str, JobState],
        curves: Mapping[str, Sequence[tuple[int, float]]] | None = None,
    ) -> NextStep:
        """Look at every trial so far, and decide what to add and what to stop."""
        search, found = self._search, groups(self._search, jobs)
        arms: list[str | None] = [arm.name for arm in self._document.arms] or [None]
        fresh: list[Job] = []
        because: list[str] = []
        stop: list[str] = []
        for arm in arms:
            mine = [group for group in found.values() if group.arm == arm or arm is None]
            trials = [judge_trial(self._document, group, curves or {}) for group in mine]
            if search.stop_early:
                for index in self._method.stop(trials):
                    states = mine[index].states
                    stop += [state.job.id for state in states if not state.status.final]
            running = sum(trial.status == "running" for trial in trials)
            count = min(search.at_once - running, search.trials - len(trials))
            if count <= 0 or self._given_up(mine, trials):
                continue
            proposed = self._method.propose(search.space, trials, count, search.seed)
            number = len(trials)
            known = {config_key(group.params) for group in mine}
            for params in proposed[:count]:
                if config_key(params) in known:
                    continue
                known.add(config_key(params))
                number += 1
                fresh += numbered(self._jobs(arm, params), number)
            if proposed:
                because += [
                    state.job.id
                    for group, trial in zip(mine, trials, strict=True)
                    if trial.status != "running"
                    for state in group.states
                ]
        return NextStep(tuple(fresh), tuple(because), tuple(stop))

    def _jobs(self, arm: str | None, params: Mapping[str, Any]) -> list[Job]:
        extra = {} if arm is None else {arm: params}
        selection = Selection(
            seeds=self._search.seeds,
            arms=None if arm is None else (arm,),
            arm_params=extra,
            params=params if arm is None else {},
        )
        return self._compiler.jobs(selection)

    def _given_up(self, mine: Sequence[TrialGroup], trials: Sequence[Trial]) -> bool:
        """Whether the last trials brought nothing better."""
        if self._search.patience is None:
            return False
        ended = [
            (max(state.ended_at or 0.0 for state in group.states), trial.value)
            for group, trial in zip(mine, trials, strict=True)
            if trial.status != "running"
        ]
        values = [value for _, value in sorted(ended, key=lambda item: item[0])]
        scores = [float("-inf") if value is None else value for value in values]
        if len(scores) <= self._search.patience:
            return False
        return max(scores[: -self._search.patience]) >= max(scores[-self._search.patience :])


def trial_table(run: RunState) -> list[dict[str, Any]]:
    """List a search's trials, best first, with values as the experiment reported them."""
    document = run.document
    if document.search is None:
        return []
    _, better = search_metric(document)
    sign = 1.0 if better == "higher" else -1.0
    rows = []
    for group in groups(document.search, run.jobs).values():
        trial = judge_trial(document, group, run.curves)
        value = None if trial.value is None else sign * trial.value
        row = {"arm": group.arm, "params": group.params, "status": trial.status, "value": value}
        rows.append(({**row, "trial": len(rows) + 1}, trial.value))
    rows.sort(key=lambda item: float("-inf") if item[1] is None else item[1], reverse=True)
    return [row for row, _ in rows]
