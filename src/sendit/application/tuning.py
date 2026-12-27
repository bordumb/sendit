"""Equal tuning effort, counted from everything that was launched."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from ..domain.jobs import Job, Plan
from ..domain.primitives import plain
from ..domain.study import Mode, StudyDocument, Tuning
from .compiler import Compiler, Facts, Selection
from .evidence import Reading, config_key, readings
from .history import History, outcomes
from .plans import Pick
from .state import JobStatus, RunState

SELECT_RULE = "best mean validation score"
_ORDER_SEED = 0


def settings_to_try(tuning: Tuning) -> list[dict[str, Any]]:
    """List every setting in the order trials use them. The order is the same for all arms."""
    names = list(tuning.space)
    found = [
        dict(zip(names, values, strict=True))
        for values in itertools.product(*(tuning.space[name] for name in names))
    ]
    if tuning.method == "random":
        random.Random(_ORDER_SEED).shuffle(found)
    return found


@dataclass(frozen=True)
class Effort:
    """What was spent on one arm while exploring."""

    trials: int = 0
    gpu_seconds: float = 0.0
    seconds: float = 0.0


def effort(runs: Sequence[RunState]) -> dict[str, Effort]:
    """Count distinct settings and machine time for each arm, including failures."""
    tried: dict[str, set[str]] = {}
    gpu: dict[str, float] = {}
    time: dict[str, float] = {}
    for run in runs:
        for state in run.jobs.values():
            job = state.job
            if job.arm is None or not job.params or not (state.attempt or state.reused):
                continue
            tried.setdefault(job.arm, set()).add(config_key(job.params))
            if state.reused or state.started_at is None:
                continue
            spent = max(0.0, (state.ended_at or state.started_at) - state.started_at)
            time[job.arm] = time.get(job.arm, 0.0) + spent
            count = job.resources.gpus * job.resources.nodes
            gpu[job.arm] = gpu.get(job.arm, 0.0) + spent * count
    return {
        arm: Effort(len(keys), gpu.get(arm, 0.0), time.get(arm, 0.0)) for arm, keys in tried.items()
    }


def tuning_metric(document: StudyDocument) -> tuple[str, str]:
    """Return the metric that picks settings, and its direction.

    Raises:
        ValueError: If the study names none.
    """
    tuning, claim = document.tuning, document.claims[0] if document.claims else None
    metric = (tuning.metric if tuning else None) or (claim.metric if claim else None)
    better = (tuning.better if tuning else None) or (claim.better if claim else None)
    if metric is None or better is None:
        raise ValueError("[tuning] needs metric and better, or a claim to take them from")
    return metric, better


def explore_readings(history: History, document: StudyDocument, metric: str) -> list[Reading]:
    """Return every value of a metric seen while exploring."""
    return readings(document, outcomes(history.explored()), metric)


def base_params(document: StudyDocument, arm: str) -> dict[str, Any]:
    """Return an arm's settings as the study file has them."""
    extra = next((item.params for item in document.arms if item.name == arm), {})
    return {**document.params, **extra}


def pick(history: History, document: StudyDocument, arm: str, spent: Mapping[str, Effort]) -> Pick:
    """Choose an arm's settings by the rule in the study file, so nobody picks by hand."""
    used = spent.get(arm, Effort())
    counts: dict[str, Any] = {"trials": used.trials, "gpu_seconds": round(used.gpu_seconds, 1)}
    spec = next((item for item in document.arms if item.name == arm), None)
    tuning = document.tuning
    if spec is not None and spec.published_settings:
        return Pick(how="published settings", **counts)
    if tuning is None:
        return Pick(how="as written in the study file", **counts)
    if tuning.select != SELECT_RULE:
        raise ValueError(f"tuning.select must be {SELECT_RULE!r}")
    metric, better = tuning_metric(document)
    base = plain(base_params(document, arm))
    scores: dict[str, dict[int, list[float]]] = {}
    configs: dict[str, dict[str, Any]] = {}
    for item in explore_readings(history, document, metric):
        config = plain(item.config)
        rest = {key: value for key, value in config.items() if key not in tuning.space}
        same = rest == {key: value for key, value in base.items() if key not in tuning.space}
        if item.arm != arm or item.value is None or not same:
            continue
        key = config_key(config)
        configs[key] = {name: config[name] for name in tuning.space if name in config}
        scores.setdefault(key, {}).setdefault(item.seed, []).append(item.value)
    # A setting counts only with every tuning seed, or one lucky seed could win.
    means = {
        key: fmean(fmean(found[seed]) for seed in tuning.seeds)
        for key, found in scores.items()
        if set(tuning.seeds) <= set(found)
    }
    if not means:
        return Pick(how="as written in the study file, not tuned", **counts)
    sign = 1 if better == "higher" else -1
    best = max(means, key=lambda key: (sign * means[key], key))
    return Pick(params=configs[best], score=means[best], how=SELECT_RULE, **counts)


def tuning_jobs(
    document: StudyDocument,
    facts: Facts,
    history: History,
    arms: Sequence[str] | None = None,
    trials: int | None = None,
) -> list[Job]:
    """Build tuning jobs: the same settings, seeds and data for every arm.

    `trials` adds that many new trials to each arm. Without it, every arm is brought to the
    number in the study file.

    Raises:
        ValueError: If the study has no tuning table or too few settings to try.
    """
    tuning = document.tuning
    if tuning is None:
        raise ValueError("the study has no [tuning] table")
    known = [arm.name for arm in document.arms]
    if unknown := set(arms or ()) - set(known):
        raise ValueError(f"there are no arms called {sorted(unknown)}")
    chosen = [
        arm.name
        for arm in document.arms
        if (arms is None or arm.name in arms) and not arm.published_settings
    ]
    options = settings_to_try(tuning)
    tried: dict[str, set[str]] = {name: set() for name in chosen}
    for run in history.explored():
        for state in run.jobs.values():
            if state.job.arm in tried and state.status is not JobStatus.CANCELLED:
                tried[state.job.arm].add(config_key(state.job.params))
    compiler, found = Compiler(document, facts), {}
    for arm in chosen:
        base = base_params(document, arm)
        if trials is None:
            wanted = options[: tuning.trials_per_arm]
        else:
            fresh = [o for o in options if config_key({**base, **o}) not in tried[arm]]
            wanted = fresh[:trials]
        need = tuning.trials_per_arm if trials is None else trials
        if len(wanted) < need:
            raise ValueError(
                f"{arm} needs {need} settings to try and the space has {len(wanted)} left. "
                "Add values to [tuning.space] or lower the number of trials"
            )
        for config in wanted:
            number = options.index(config) + 1
            selection = Selection(
                mode=Mode.EXPLORE, seeds=tuning.seeds, arms=(arm,), arm_params={arm: config}
            )
            for job in _numbered(compiler.jobs(selection), number):
                found[job.id] = job
    return list(Plan(jobs=tuple(found.values())).jobs)


def _numbered(jobs: Sequence[Job], number: int) -> list[Job]:
    """Put the trial number in each key. Keys are for people and not part of an ID."""
    names = {job.id: f"t{number}-{job.key}" for job in jobs}
    return [
        job.model_copy(
            update={
                "key": names[job.id],
                "parents": tuple(
                    p.model_copy(update={"key": names.get(p.job_id, p.key)}) for p in job.parents
                ),
            }
        )
        for job in jobs
    ]
