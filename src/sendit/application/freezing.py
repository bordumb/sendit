"""Drafting a plan: settings by rule, seeds by lot, and what the study can detect."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from statistics import stdev
from typing import Any

from ..domain.evidence import ERROR_RATE, Correction, shares
from ..domain.jobs import BlobRef, Job
from ..domain.ledger import Actor
from ..domain.study import Claim, Mode, StudyDocument
from ..ports.statistics import StatisticsPort
from .compiler import Compiler, Facts, Selection
from .evidence import cells, config_key
from .history import History
from .plans import FrozenPlan, Outlook, Pick, draw_seeds, repeats
from .submission import EnvironmentBuild
from .tuning import base_params, effort, explore_readings, pick, tuning_metric

WANTED_ODDS = 0.8
_MOST_SEEDS = 60


class CannotFreezeError(ValueError):
    """The study file does not say enough to fix a plan."""


def draft(
    document: StudyDocument,
    facts: Facts,
    history: History,
    statistics: Callable[[str], StatisticsPort],
    draw: Callable[[int], int],
    actor: Actor,
    *,
    code: Mapping[str, BlobRef],
    environment: EnvironmentBuild | None,
    reason: str = "",
) -> FrozenPlan:
    """Build a plan nobody has approved yet.

    Raises:
        CannotFreezeError: If something is missing, with what to add.
    """
    earlier = history.current
    if not document.claims:
        raise CannotFreezeError("the study has no [[claims]]. Say what you are testing")
    if document.confirm is None:
        raise CannotFreezeError("the study has no [confirm]. Add: [confirm] seeds = 8")
    if earlier is not None and not reason.strip():
        raise CannotFreezeError(
            f"plan {earlier.id} is already frozen. Change it with: sendit amend --reason '...'"
        )
    arms = [arm.name for arm in document.arms] or [
        str(value) for value in document.matrix.axes.get("arm", ())
    ]
    spent = effort(history.explored())
    picks = {arm: pick(history, document, arm, spent) for arm in arms}
    settled = _settle(document, history, picks)
    wanted = document.confirm.seeds
    if document.confirm.seed_list:
        seeds = tuple(dict.fromkeys(document.confirm.seed_list))
    else:
        keep = ()
        if earlier is not None and not earlier.plan.source.confirm_by_hand:
            keep = earlier.plan.seeds
        used = history.seeds_used() | {*document.matrix.seeds, *document.practice.seeds}
        if document.tuning is not None:
            used |= set(document.tuning.seeds)
        seeds = draw_seeds(wanted, used, draw, keep)
    jobs = Compiler(settled, facts).jobs(Selection(mode=Mode.CONFIRM, seeds=seeds))
    jobs += repeats(jobs, document.confirm.repeat_jobs)
    return FrozenPlan(
        study=document.study.name,
        source=document,
        document=settled,
        seeds=seeds,
        jobs=tuple(jobs),
        code=dict(code),
        environment=environment,
        software=dict(facts.software),
        data={name: _pieces(jobs, name) for name in _datasets(jobs)},
        picks=picks,
        outlook=tuple(
            _outlook(claim, settled, history, picks, statistics(claim.test), wanted)
            for claim in settled.claims
        ),
        amends=earlier.id if earlier else None,
        reason=reason.strip(),
        drafted_by=actor,
    )


def _datasets(jobs: list[Job]) -> list[str]:
    return sorted({data.name for job in jobs for data in job.datasets})


def _pieces(jobs: list[Job], name: str) -> dict[str, tuple[str, int]]:
    return {
        data.part.value: (data.sha256, data.size)
        for job in jobs
        for data in job.datasets
        if data.name == name
    }


def _settle(document: StudyDocument, history: History, picks: Mapping[str, Pick]) -> StudyDocument:
    """Write chosen settings and the deciding rival into the plan's own copy of the study."""
    arms = tuple(
        arm.model_copy(update={"params": {**arm.params, **picks[arm.name].params}})
        for arm in document.arms
    )
    claims = tuple(_name_rival(claim, document, history, picks) for claim in document.claims)
    return document.model_copy(update={"arms": arms, "claims": claims})


def _name_rival(
    claim: Claim, document: StudyDocument, history: History, picks: Mapping[str, Pick]
) -> Claim:
    if claim.correction is not Correction.PRIMARY or claim.main_rival is not None:
        return claim
    scores = _explore_scores(claim, document, history, picks)
    if missing := [name for name in claim.baselines if name not in scores]:
        raise CannotFreezeError(
            f"claim {claim.name!r} is decided against its strongest rival, and there are no "
            f"explore scores yet for {', '.join(missing)}. Tune them first, name the rival with "
            'primary = "...", or test every baseline with correction = "holm"'
        )
    sign = 1 if claim.better == "higher" else -1
    best = max(claim.baselines, key=lambda name: (sign * scores[name], name))
    return claim.model_copy(update={"primary": best})


def _explore_scores(
    claim: Claim, document: StudyDocument, history: History, picks: Mapping[str, Pick]
) -> dict[str, float]:
    """Return each arm's mean while exploring, with the settings the plan will use."""
    metric = claim.metric
    if document.tuning is not None and claim is document.claims[0]:
        metric = tuning_metric(document)[0]
    found = _chosen_cells(metric, document, history, picks)
    scores = {}
    for name in claim.baselines:
        values = [value for (arm, _), value in found.items() if arm == name]
        if values:
            scores[name] = sum(values) / len(values)
    return scores


def _chosen_cells(
    metric: str, document: StudyDocument, history: History, picks: Mapping[str, Pick]
) -> dict[tuple[str, int], float]:
    wanted = {
        arm: config_key({**base_params(document, arm), **item.params})
        for arm, item in picks.items()
    }
    same = [
        item
        for item in explore_readings(history, document, metric)
        if config_key({k: v for k, v in item.config.items()}) == wanted.get(item.arm)
    ]
    return {key: cell.value for key, cell in cells(same).items() if cell.value is not None}


def _outlook(
    claim: Claim,
    document: StudyDocument,
    history: History,
    picks: Mapping[str, Pick],
    statistics: StatisticsPort,
    pairs: int,
) -> Outlook:
    rate = ERROR_RATE / len(document.claims)
    split = [
        share
        for share in shares(claim.baselines, claim.correction, claim.main_rival, rate)
        if share.decides
    ]
    level = min(share.level for share in split)
    fewest = 2
    while 2 / 2**fewest > level:
        fewest += 1
    found = _chosen_cells(claim.metric, document, history, picks)
    noise, seen = None, 0
    for share in split:
        both = [
            found[(claim.treatment, seed)] - found[(share.baseline, seed)]
            for arm, seed in found
            if arm == claim.treatment and (share.baseline, seed) in found
        ]
        # The noisiest comparison sets how many seeds the claim needs.
        if len(both) >= 3 and (value := stdev(both)) >= (noise or 0.0):
            noise, seen = value, len(both)
    base: dict[str, Any] = {
        "claim": claim.name,
        "pairs": pairs,
        "level": level,
        "fewest_possible": fewest,
    }
    if noise is None or claim.unit == "item":
        return Outlook(**base)

    def odds(count: int) -> float:
        return statistics.odds(count, claim.min_effect, noise or 0.0, level)

    recommended = next((n for n in range(fewest, _MOST_SEEDS + 1) if odds(n) >= WANTED_ODDS), None)
    return Outlook(**base, noise=noise, noise_pairs=seen, odds=odds(pairs), recommended=recommended)
