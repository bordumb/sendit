"""Labels: checked facts a reader should know, each with a fix.

Every label is a pure function of the ledger, so the same history gives the same labels.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import Field

from ..domain.evidence import Correction
from ..domain.jobs import DataPart, JobKind
from ..domain.primitives import DomainModel, plain
from .audits import AuditResult
from .checks import CheckResult
from .evidence import ClaimResult, Reading, repeat_noise
from .history import History, PlanState, Read
from .state import JobState, JobStatus
from .tuning import Effort
from .versions import inspect_hardware

TUNING_CUTOFF = 0.8
_SIZE_NAMES = ("model_size", "parameters", "num_parameters", "n_params")


class Level(StrEnum):
    """How prominently a label is shown."""

    SERIOUS = "serious"
    CAUTION = "caution"
    NOTE = "note"


class Label(DomainModel):
    """One fact, in plain words."""

    id: str
    level: Level = Field(strict=False)
    title: str
    detail: str
    fix: str
    claims: tuple[str, ...] = ()
    replies: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class Case:
    """Everything the labels look at."""

    history: History
    plan: PlanState
    states: Mapping[str, JobState]
    results: tuple[ClaimResult, ...]
    found: Mapping[str, Sequence[Reading]]
    effort: Mapping[str, Effort]
    checks: Sequence[CheckResult] | None = None
    audit: AuditResult | None = None
    custom_tests: tuple[str, ...] = ()
    started: bool = True

    @property
    def file(self) -> str:
        """What to call the study in a suggested command."""
        return "study.toml"


type Rule = Callable[[Case], Iterator[Label]]
RULES: list[Rule] = []


def rule(function: Rule) -> Rule:
    """Add a rule. Order here is the order in the report."""
    RULES.append(function)
    return function


def labels(case: Case) -> list[Label]:
    """Return every label that applies, serious ones first."""
    order = list(Level)
    found = []
    for make in RULES:
        for label in make(case):
            replies = [
                reply
                for version in case.history.chain(case.plan)
                for reply in case.history.replies.get(f"{version.id}/{label.id}", [])
            ]
            found.append(label.model_copy(update={"replies": tuple(replies)}))
    return sorted(found, key=lambda label: order.index(label.level))


def _all(case: Case) -> tuple[str, ...]:
    return tuple(claim.name for claim in case.plan.plan.document.claims)


def _listed(names: Sequence[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def opened_before(history: History, plan: PlanState, seq: int) -> bool:
    """Whether a version of this plan had shown results before a ledger position."""
    ids = {version.id for version in history.chain(plan)}
    if any(read.plan in ids and read.seq < seq for read in history.reads):
        return True
    return any(
        run.submission.frozen in ids
        and history.run_seqs[run.id] < seq
        and (run.peeked or any(s.status is JobStatus.DONE for s in run.jobs.values()))
        for run in history.runs.values()
        if run.submission.purpose == "run"
    )


@rule
def _changed(case: Case) -> Iterator[Label]:
    versions = case.history.chain(case.plan)
    late = [
        version
        for before, version in zip(versions, versions[1:], strict=False)
        if not version.plan.same_test(before.plan)
        and opened_before(case.history, before, version.frozen_seq or 1 << 62)
    ]
    if late:
        reasons = "; ".join(version.plan.reason for version in late)
        yield Label(
            id="plan-changed",
            level=Level.SERIOUS,
            title="Plan changed after results",
            detail=f"Amended after the confirm run had begun. Reason given: {reasons}",
            fix="Test the new plan on data that no earlier plan has opened",
            claims=_all(case),
        )


@rule
def _audit(case: Case) -> Iterator[Label]:
    if not case.started:
        return
    audit = case.audit
    if audit is not None and audit.failures:
        yield Label(
            id="audit-failed",
            level=Level.SERIOUS,
            title="Audit failed",
            detail=_listed(audit.failures),
            fix="Find out which of the two is wrong, the experiment or the auditor",
            claims=_all(case),
        )
    elif audit is None or audit.covered < audit.total:
        part = "" if audit is None else f". {audit.covered} of {audit.total} results were checked"
        yield Label(
            id="not-audited",
            level=Level.CAUTION,
            title="Not audited",
            detail=f"No independent code has recomputed the main metric{part}",
            fix=f"sendit audit {case.file}",
            claims=_all(case),
        )


@rule
def _checks(case: Case) -> Iterator[Label]:
    if case.checks is None:
        yield Label(
            id="checks-not-run",
            level=Level.NOTE,
            title="Code checks not run",
            detail="The experiment's code was not tested for leaks and hidden randomness",
            fix=f"sendit check {case.file}",
            claims=_all(case),
        )
        return
    if bad := [f"{item.name}: {item.detail}" for item in case.checks if item.ok is False]:
        yield Label(
            id="check-failed",
            level=Level.SERIOUS,
            title="Code check failed",
            detail="; ".join(bad),
            fix=f"Correct the code, then: sendit check {case.file}",
            claims=_all(case),
        )


@rule
def _tuning(case: Case) -> Iterator[Label]:
    published = {arm.name for arm in case.plan.plan.document.arms if arm.published_settings}
    for claim in case.plan.plan.document.claims:
        arms = [claim.treatment, *claim.baselines]
        tuned = [arm for arm in arms if arm not in published]
        trials = {arm: case.effort.get(arm, Effort()).trials for arm in tuned}
        most = max(trials.values(), default=0)
        behind = [arm for arm in tuned if trials[arm] < TUNING_CUTOFF * most]
        if behind and most > 1:
            text = " · ".join(f"{arm} {trials[arm]}" for arm in tuned)
            need = most - min(trials[arm] for arm in behind)
            # Only arms that share a count can be fixed by one command.
            same = [arm for arm in behind if most - trials[arm] == need]
            command = f"sendit run {case.file} --tune --arm {','.join(same)} --trials {need}"
            yield Label(
                id=f"unequal-tuning-{claim.name}",
                level=Level.SERIOUS,
                title="Unequal tuning",
                detail=f"Trials: {text}",
                fix=command if len(same) == len(behind) else f"{command}, and so on for the rest",
                claims=(claim.name,),
            )
        elif (hours := _uneven_hours(case, tuned)) is not None:
            yield Label(
                id=f"tuning-time-{claim.name}",
                level=Level.NOTE,
                title="Tuning time differed",
                detail=f"Same number of trials, different GPU hours: {hours}",
                fix="None needed if some methods are simply slower",
                claims=(claim.name,),
            )
        untuned = [arm for arm in claim.baselines if arm in published]
        if untuned and claim.treatment not in published:
            yield Label(
                id=f"baseline-not-tuned-{claim.name}",
                level=Level.CAUTION,
                title="Baseline not tuned here",
                detail=f"{_listed(untuned)} used published settings",
                fix="Remove published_settings and tune every arm: sendit run --tune",
                claims=(claim.name,),
            )


def _uneven_hours(case: Case, arms: Sequence[str]) -> str | None:
    hours = {arm: case.effort.get(arm, Effort()).gpu_seconds / 3600 for arm in arms}
    most = max(hours.values(), default=0.0)
    if most <= 0 or min(hours.values()) >= TUNING_CUTOFF * most:
        return None
    return " · ".join(f"{arm} {value:.2f}" for arm, value in hours.items())


@rule
def _repeat_noise(case: Case) -> Iterator[Label]:
    for result in case.results:
        noise = repeat_noise(case.found.get(result.claim.metric, ()))
        if noise is None:
            continue
        small = [
            item.baseline
            for item in result.comparisons
            if item.estimate and item.verdict.better and abs(item.estimate.mean) < noise[0]
        ]
        if small:
            yield Label(
                id=f"repeat-noise-{result.claim.name}",
                level=Level.SERIOUS,
                title="Smaller than repeat noise",
                detail=f"Running the same job twice changed the score by {noise[0]:.4g}, which is "
                f"more than the difference from {_listed(small)}",
                fix="Make the experiment repeatable, or claim a larger effect",
                claims=(result.claim.name,),
            )


@rule
def _reused_data(case: Case) -> Iterator[Label]:
    mine = {version.id for version in case.history.chain(case.plan)}
    used = {sha for item in case.plan.plan.data.values() for sha, _ in item.values()}
    own = [read.seq for read in case.history.reads if read.plan in mine]
    first = min(own, default=1 << 62)
    others: dict[str, set[str]] = {}
    for read in (*case.history.reads, *case.history.elsewhere):
        if read.sha256 in used and read.plan not in mine and read.seq < first:
            others.setdefault(read.dataset, set()).add(read.plan)
    if others:
        text = ", ".join(f"{name} by {len(plans)}" for name, plans in sorted(others.items()))
        yield Label(
            id="test-data-reused",
            level=Level.CAUTION,
            title="Test data reused",
            detail=f"Opened by earlier plans: {text}",
            fix="Seal new test data for the next claim",
            claims=_all(case),
        )


@rule
def _peeked(case: Case) -> Iterator[Label]:
    if any(run.peeked for run in case.history.confirm_runs(case.plan)):
        yield Label(
            id="looked-early",
            level=Level.CAUTION,
            title="Looked early",
            detail="Scores were shown before every job was done",
            fix="None for this run. Wait for the end next time",
            claims=_all(case),
        )


@rule
def _arms_differ(case: Case) -> Iterator[Label]:
    document = case.plan.plan.document
    fair, tuning = document.fairness, document.tuning
    allowed = {*fair.varies, *(tuning.space if tuning else ())}
    for claim in document.claims:
        arms = (claim.treatment, *claim.baselines)
        settings: dict[str, dict[str, Any]] = {}
        for job in case.plan.plan.jobs:
            if job.arm not in arms or job.kind is JobKind.REPEAT or not job.params:
                continue
            row = settings.setdefault(f"{job.seed}/{job.stage}/{job.task}/{_axes(job.axes)}", {})
            row[job.arm] = plain(job.params)
        different: dict[str, set[str]] = {}
        for row in settings.values():
            for name in {key for params in row.values() for key in params}:
                values = {repr(params.get(name)) for params in row.values()}
                if len(values) > 1 and name not in allowed:
                    different.setdefault(name, set()).update(values)
        sizes = _sizes(case, arms)
        if len(set(sizes.values())) > 1 and "model_size" not in allowed:
            different["model_size"] = {f"{arm} {size:g}" for arm, size in sizes.items()}
        explained = {
            name: fair.explanations[name] for name in different if name in fair.explanations
        }
        if open_ := {name: v for name, v in different.items() if name not in explained}:
            text = "; ".join(f"{name}: {', '.join(sorted(v))}" for name, v in sorted(open_.items()))
            yield Label(
                id=f"arms-differ-{claim.name}",
                level=Level.CAUTION,
                title="Arms differ in ways not declared",
                detail=text,
                fix="Make them equal, add them to fairness.varies, or explain them in "
                "[fairness.explanations]",
                claims=(claim.name,),
            )
        if explained:
            yield Label(
                id=f"arms-explained-{claim.name}",
                level=Level.NOTE,
                title="Arms differ, with a reason",
                detail="; ".join(f"{name}: {why}" for name, why in sorted(explained.items())),
                fix="None needed",
                claims=(claim.name,),
            )


def _axes(axes: Mapping[str, Any]) -> str:
    return ",".join(f"{name}={value}" for name, value in axes.items() if name != "arm")


def _sizes(case: Case, arms: Sequence[str]) -> dict[str, float]:
    found: dict[str, float] = {}
    for state in case.states.values():
        values = (state.result or {}).get("values", {})
        name, arm = next((name for name in _SIZE_NAMES if name in values), None), state.job.arm
        if name and arm is not None and arm in arms:
            found[arm] = max(values[name], found.get(arm, 0.0))
    return found


@rule
def _references(case: Case) -> Iterator[Label]:
    arms = {arm.name: arm for arm in case.plan.plan.document.arms}
    for result in case.results:
        off = []
        for item in result.comparisons:
            reference = arms[item.baseline].reference if item.baseline in arms else None
            if reference is None or item.baseline_mean is None:
                continue
            if abs(item.baseline_mean - reference.value) > reference.tolerance:
                off.append(
                    f"{item.baseline} scored {item.baseline_mean:.4g} here and "
                    f"{reference.value:g} ± {reference.tolerance:g} in: {reference.source}"
                )
        if off:
            yield Label(
                id=f"baseline-misses-{result.claim.name}",
                level=Level.CAUTION,
                title="Baseline misses its published result",
                detail="; ".join(off),
                fix="Find out why before trusting a win over it",
                claims=(result.claim.name,),
            )


@rule
def _rival(case: Case) -> Iterator[Label]:
    for result in case.results:
        claim = result.claim
        if claim.correction is not Correction.PRIMARY or len(claim.baselines) == 1:
            continue
        means = {item.baseline: item.baseline_mean for item in result.comparisons}
        named = means.get(claim.main_rival or "")
        if named is None:
            continue
        sign = 1 if claim.better == "higher" else -1
        ahead = [n for n, v in means.items() if v is not None and sign * (v - named) > 0]
        if ahead:
            yield Label(
                id=f"rival-not-strongest-{claim.name}",
                level=Level.CAUTION,
                title="Named rival was not the strongest",
                detail=f"The claim is decided against {claim.main_rival}, and {_listed(ahead)} "
                "scored better in the confirm run",
                fix='Test every baseline next time: correction = "holm"',
                claims=(claim.name,),
            )


@rule
def _mixed_gpus(case: Case) -> Iterator[Label]:
    for claim in case.plan.plan.document.claims:
        rows: dict[tuple[Any, ...], set[str]] = {}
        for state in case.states.values():
            job = state.job
            if job.arm not in (claim.treatment, *claim.baselines) or not job.resources.gpus:
                continue
            if state.result and job.kind is not JobKind.REPEAT:
                key = (job.seed, job.stage, job.task, _axes(job.axes))
                rows.setdefault(key, set()).add(state.result.get("gpu_model") or "unknown")
        mixed = {key[0] for key, models in rows.items() if len(models) > 1}
        if mixed:
            models = sorted({m for found in rows.values() if len(found) > 1 for m in found})
            yield Label(
                id=f"mixed-gpus-{claim.name}",
                level=Level.CAUTION,
                title="Mixed GPU models within a pair",
                detail=f"{len(mixed)} seeds compared arms on different GPUs: {_listed(models)}",
                fix="Name one GPU model in the target",
                claims=(claim.name,),
            )


@rule
def _mixed_hardware(case: Case) -> Iterator[Label]:
    if not case.started:
        return
    nodes = {
        name: node
        for run in case.history.confirm_runs(case.plan)
        for name, node in run.nodes.items()
    }
    hw = inspect_hardware(case.states.values(), nodes)
    if hw.mixed:
        yield Label(
            id="mixed-hardware-version",
            level=Level.CAUTION,
            title="Mixed hardware/CUDA stacks within a version",
            detail=f"Jobs ran across different hardware or CUDA stacks: {_listed(hw.labels)}",
            fix="Pin one GPU model, driver/CUDA image digest, and target for the entire version",
            claims=_all(case),
        )


@rule
def _by_hand(case: Case) -> Iterator[Label]:
    if case.plan.plan.source.confirm_by_hand:
        yield Label(
            id="seeds-by-hand",
            level=Level.CAUTION,
            title="Seeds chosen by hand",
            detail="confirm.seed_list names the seeds",
            fix="Remove confirm.seed_list and let sendit draw them",
            claims=_all(case),
        )
    if case.custom_tests:
        yield Label(
            id="custom-statistics",
            level=Level.CAUTION,
            title="Custom statistics",
            detail=f"Tested with {_listed(case.custom_tests)}",
            fix='Use test = "sign-flip", or explain why this test fits better',
            claims=tuple(
                claim.name
                for claim in case.plan.plan.document.claims
                if claim.test in case.custom_tests
            ),
        )


@rule
def _data_notes(case: Case) -> Iterator[Label]:
    document, plan = case.plan.plan.document, case.plan.plan
    if public := [d.name for d in document.datasets if d.public and d.name in plan.data]:
        yield Label(
            id="public-data",
            level=Level.NOTE,
            title="Public data a pretrained model may have seen",
            detail=_listed(public),
            fix="Add a private or freshly written test set",
            claims=_all(case),
        )
    if document.evaluator is None:
        yield Label(
            id="labels-visible",
            level=Level.NOTE,
            title="Labels were visible to the experiment",
            detail="The experiment computed its own score",
            fix="Add an [evaluator] with separate inputs and labels",
            claims=_all(case),
        )
    else:
        whole = {
            data.name
            for job in plan.jobs
            for data in job.datasets
            if job.stage == "score" and data.part is DataPart.WHOLE
        }
        if whole:
            yield Label(
                id="labels-visible",
                level=Level.NOTE,
                title="Labels were visible to the experiment",
                detail=f"{_listed(sorted(whole))} was given to the experiment whole",
                fix="Split it into inputs and labels, if the task allows it",
                claims=_all(case),
            )
    if not any(data.sealed for job in plan.jobs for data in job.datasets):
        yield Label(
            id="test-data-open",
            level=Level.NOTE,
            title="Test data was not sealed",
            detail="Nothing stopped explore runs from reading it",
            fix="Mark the test set sealed = true, then: sendit data seal",
            claims=_all(case),
        )
    if one := [claim.name for claim in document.claims if claim.unit == "item"]:
        yield Label(
            id="fixed-models",
            level=Level.NOTE,
            title="One set of trained models",
            detail="The claim covers these models only, and says nothing about retraining",
            fix='Use unit = "seed" and train every arm on every seed',
            claims=tuple(one),
        )


@rule
def _people_notes(case: Case) -> Iterator[Label]:
    by = case.plan.approved_by
    if by is not None and by.kind == "agent":
        yield Label(
            id="agent-approved",
            level=Level.NOTE,
            title="An AI agent approved the plan",
            detail=f"{by.name} was given that extra permission",
            fix="Have a person run sendit freeze",
            claims=_all(case),
        )
    if not case.plan.anchors and case.plan.frozen_at is not None:
        yield Label(
            id="no-timestamp",
            level=Level.NOTE,
            title="No outside timestamp",
            detail="Only this coordinator can say when the plan was frozen",
            fix="Add [anchor] to the study file",
            claims=_all(case),
        )


def openings(history: History, plan_ids: set[str]) -> list[Read]:
    """Return one read per job and dataset. Retries of a job are one opening."""
    seen: dict[tuple[str, str, str], Read] = {}
    for read in history.reads:
        if read.plan in plan_ids:
            seen.setdefault((read.plan, read.job_id, read.dataset), read)
    return list(seen.values())
