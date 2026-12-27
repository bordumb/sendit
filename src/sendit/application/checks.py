"""Quick tests of the experiment's own code, run on small settings before a freeze."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean
from typing import Any

from ..domain.jobs import Job, JobKind
from ..domain.study import Arm, Mode, StudyDocument
from ..ports.statistics import StatisticsPort
from .compiler import Compiler, Facts, Selection
from .evidence import Reading, cells, readings, repeat_noise
from .history import History
from .plans import repeat_all
from .state import RunState

COPY = "-copy"
SHUFFLED = "shuffle_labels"


@dataclass(frozen=True)
class CheckResult:
    """What one check found. `ok` is missing when it could not run."""

    name: str
    ok: bool | None
    detail: str

    def view(self) -> dict[str, Any]:
        """Return plain data."""
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


def _main_arm(document: StudyDocument) -> str:
    if not document.claims:
        raise ValueError("code checks need a claim, to know which metric and method matter")
    if not document.arms:
        raise ValueError("code checks need [[arms]]")
    return document.claims[0].treatment


def check_jobs(document: StudyDocument, facts: Facts) -> list[Job]:
    """Build every check the study file allows, with the small practice settings."""
    main, controls = _main_arm(document), document.controls
    spec = next(arm for arm in document.arms if arm.name == main)
    wanted = {main, main + COPY, controls.known_good, controls.trivial}
    arms = [arm for arm in document.arms if arm.name in wanted]
    arms.append(Arm(name=main + COPY, params=spec.params))
    small = document.model_copy(
        update={
            "arms": tuple(arms),
            "claims": (),
            "params": {**document.params, **document.practice.params},
        }
    )
    seeds = tuple(range(controls.seeds))
    jobs = Compiler(small, facts).jobs(Selection(mode=Mode.EXPLORE, seeds=seeds))
    if document.evaluator is not None and controls.chance is not None:
        jobs += [_shuffled(job) for job in jobs if job.arm == main and job.kind is JobKind.SCORE]
    first = [job for job in jobs if job.arm == main and job.seed == seeds[0]]
    return [*jobs, *repeat_all([job for job in first if SHUFFLED not in job.params])]


def _shuffled(job: Job) -> Job:
    fields = {name: getattr(job, name) for name in type(job).model_fields if name != "id"}
    fields.update(key=f"{job.key[:90]}-shuffled", kind=JobKind.CHECK, params={SHUFFLED: True})
    return Job.create(**fields)


def latest_check(history: History, before: int | None = None) -> RunState | None:
    """Return the newest finished check run."""
    found = [
        run
        for run in history.runs.values()
        if run.submission.purpose == "check"
        and not run.active
        and (before is None or history.run_seqs[run.id] < before)
    ]
    return found[-1] if found else None


def judge_checks(run: RunState, statistics: StatisticsPort) -> list[CheckResult]:
    """Say what each check found. A check that could not finish has failed."""
    document = run.document
    claim, controls, main = document.claims[0], document.controls, _main_arm(document)
    found = readings(document, run.jobs, claim.metric)
    plain = [item for item in found if item.job.kind is not JobKind.CHECK]
    return [
        _twins(plain, main, statistics),
        _shuffled_labels(found, document),
        _good_beats_trivial(plain, document, statistics, controls.known_good, controls.trivial),
        _repeat(plain, claim.min_effect),
    ]


def _pairs(found: list[Reading], first: str | None, second: str | None) -> list[float] | None:
    table = cells(found)
    seeds = sorted({seed for arm, seed in table if arm == first})
    values = [(table[(first or "", s)].value, table.get((second or "", s))) for s in seeds]
    pairs = [a - b.value for a, b in values if a is not None and b and b.value is not None]
    return pairs if pairs and len(pairs) == len(seeds) else None


def _twins(found: list[Reading], main: str, statistics: StatisticsPort) -> CheckResult:
    name = "same arm entered twice"
    pairs = _pairs(found, main, main + COPY)
    if pairs is None:
        return CheckResult(name, False, f"{main} and its copy did not both give a score")
    result = statistics.estimate(pairs, 0.05)
    gap = f"mean difference {result.mean:+.4g}, p = {result.p:.3g}"
    if result.p <= 0.05:
        return CheckResult(name, False, f"identical settings gave different scores: {gap}")
    return CheckResult(name, True, gap)


def _shuffled_labels(found: list[Reading], document: StudyDocument) -> CheckResult:
    name, controls = "labels shuffled", document.controls
    if document.evaluator is None:
        return CheckResult(name, None, "needs an [evaluator], so that sendit can score again")
    if controls.chance is None:
        return CheckResult(name, None, "set controls.chance to the score of a random guess")
    values = [item.value for item in found if item.job.kind is JobKind.CHECK]
    known = [value for value in values if value is not None]
    if not known or len(known) < len(values):
        return CheckResult(name, False, "scoring with shuffled labels did not finish")
    mean = fmean(known)
    ok = abs(mean - controls.chance) <= controls.chance_tolerance
    text = f"score {mean:.4g}, chance is {controls.chance:g} ± {controls.chance_tolerance:g}"
    if not ok:
        text += f". Does the scoring function shuffle when ctx['params'][{SHUFFLED!r}] is set?"
    return CheckResult(name, ok, text)


def _good_beats_trivial(
    found: list[Reading],
    document: StudyDocument,
    statistics: StatisticsPort,
    good: str | None,
    trivial: str | None,
) -> CheckResult:
    name = "known-good beats trivial"
    if good is None or trivial is None:
        return CheckResult(name, None, "set controls.known_good and controls.trivial to two arms")
    pairs = _pairs(found, good, trivial)
    if pairs is None:
        return CheckResult(name, False, f"{good} and {trivial} did not both give a score")
    sign = 1 if document.claims[0].better == "higher" else -1
    result = statistics.estimate([sign * item for item in pairs], 0.05)
    text = f"{good} is ahead of {trivial} by {result.mean:+.4g}, p = {result.p:.3g}"
    return CheckResult(name, result.mean > 0 and result.p <= 0.05, text)


def _repeat(found: list[Reading], min_effect: float) -> CheckResult:
    name = "same job run twice"
    noise = repeat_noise(found)
    if noise is None:
        return CheckResult(name, False, "the repeated job did not give a score")
    text = f"the scores differ by {noise[0]:.4g}. The smallest effect that matters is "
    return CheckResult(name, noise[0] < min_effect, f"{text}{min_effect:g}")
