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


def checkpoint_stage(document: StudyDocument) -> str | None:
    """Return the first stage that configures checkpointing, if any."""
    for stage in document.stages:
        if stage.effective_checkpoint is not None:
            return stage.name
    return None


def checkpoint_check_jobs(
    document: StudyDocument, facts: Facts, *, stop_at: int | None = None
) -> list[Job]:
    """Build a pair of practice jobs: one uninterrupted and one forced-stop-and-resume."""
    target_stage = checkpoint_stage(document)
    if target_stage is None:
        raise ValueError(
            "checkpoint check needs a stage with [stages.checkpoint] or checkpoint_every"
        )
    practice_params = {**document.params, **document.practice.params}
    seeds = (document.practice.seeds or document.matrix.seeds)[:1]
    arms = (document.arms[0],) if document.arms else ()
    small = document.model_copy(
        update={
            "arms": arms,
            "claims": (),
            "params": practice_params,
        }
    )
    base_jobs = Compiler(small, facts).jobs(Selection(mode=Mode.PRACTICE, seeds=seeds))
    chosen = next((job for job in base_jobs if job.stage == target_stage), None)
    if chosen is None:
        raise ValueError(f"could not build a practice job for stage {target_stage!r}")
    # Include upstream parents if any, plus one uninterrupted copy and one interrupted copy.
    needed_ids: set[str] = {chosen.id}
    by_id = {job.id: job for job in base_jobs}
    queue = [chosen]
    while queue:
        cur = queue.pop()
        for parent in cur.parents:
            if parent.job_id not in needed_ids and parent.job_id in by_id:
                needed_ids.add(parent.job_id)
                queue.append(by_id[parent.job_id])
    upstream = [job for job in base_jobs if job.id in needed_ids and job.id != chosen.id]
    uninterrupted = _clone_job(chosen, suffix="-uninterrupted", kind=JobKind.EXPERIMENT)
    split_step = stop_at
    if split_step is None:
        stage_spec = next(s for s in document.stages if s.name == target_stage)
        cfg = stage_spec.effective_checkpoint
        if cfg is not None and cfg.every_steps is not None:
            split_step = cfg.every_steps
        else:
            raw_steps = practice_params.get("steps")
            split_step = max(1, int(raw_steps) // 2) if isinstance(raw_steps, int) and raw_steps >= 2 else 1
    interrupted = _clone_job(
        chosen,
        suffix="-resumed",
        kind=JobKind.CHECK,
        extra_params={"__checkpoint_stop_at": split_step},
    )
    return [*upstream, uninterrupted, interrupted]


def _clone_job(
    job: Job,
    *,
    suffix: str,
    kind: JobKind,
    extra_params: dict[str, Any] | None = None,
) -> Job:
    fields = {name: getattr(job, name) for name in type(job).model_fields if name != "id"}
    params = dict(job.params)
    if extra_params:
        params.update(extra_params)
    fields.update(key=f"{job.key[:90]}{suffix}", kind=kind, params=params)
    return Job.create(**fields)


def judge_checkpoint_check(
    status: dict[str, Any], *, tolerance: float | None = None
) -> CheckResult:
    """Compare the uninterrupted job against the killed-and-resumed job."""
    name = "checkpoint resume parity"
    jobs = status.get("job_list", ())
    plain = next((j for j in jobs if str(j.get("key", "")).endswith("-uninterrupted")), None)
    resumed = next((j for j in jobs if str(j.get("key", "")).endswith("-resumed")), None)
    if plain is None or resumed is None:
        return CheckResult(name, False, "checkpoint check jobs did not run")
    if plain["status"] != "done" or resumed["status"] != "done":
        return CheckResult(
            name,
            False,
            f"uninterrupted={plain['status']}, resumed={resumed['status']}",
        )
    resumed_from = resumed.get("resumed_from")
    if not resumed_from or int(resumed_from) <= 0:
        return CheckResult(
            name,
            False,
            "the interrupted job never resumed from a saved checkpoint (check ctx['checkpoint'] / ctx['save_checkpoint'])",
        )
    used_gpu = any(m.get("gpus") for m in status.get("machines", ()))
    tol = tolerance if tolerance is not None else (1e-5 if used_gpu else 1e-12)
    a = plain.get("values") or {}
    b = resumed.get("values") or {}
    keys = sorted(set(a) | set(b))
    diffs: list[str] = []
    worst = 0.0
    for key in keys:
        va, vb = a.get(key), b.get(key)
        if not isinstance(va, int | float) or not isinstance(vb, int | float):
            if va != vb:
                diffs.append(f"{key} differed ({va!r} vs {vb!r})")
            continue
        gap = abs(float(va) - float(vb))
        worst = max(worst, gap)
        if gap > tol:
            diffs.append(f"{key} differed by {gap:.3g} after resume")
    if diffs:
        summary = "; ".join(diffs[:3])
        return CheckResult(
            name,
            False,
            f"{summary} — check RNG or optimizer state serialization (tol {tol:g})",
        )
    return CheckResult(
        name,
        True,
        f"resumed from step {resumed_from}; max diff {worst:.3g} <= {tol:g} across {len(keys)} metrics",
    )
