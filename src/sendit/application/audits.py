"""An independent second look at the main metric. It fails unless it proves otherwise."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..domain.jobs import Job, JobKind, ParentRef
from .compiler import AUDIT_STAGE
from .evidence import readings
from .history import History, PlanState, experiment_failed, outcomes
from .plans import FrozenPlan
from .state import JobState, JobStatus
from .versions import HardwareAudit, inspect_hardware


@dataclass(frozen=True)
class AuditResult:
    """How much was checked, and what did not pass."""

    covered: int
    total: int
    failures: tuple[str, ...] = field(default_factory=tuple)
    largest: float = 0.0
    items: int = 0
    hardware: HardwareAudit | None = None

    @property
    def passed(self) -> bool:
        """Whether every confirm result was checked and agreed."""
        return not self.failures and self.covered == self.total > 0

    def view(self) -> dict[str, Any]:
        """Return plain data."""
        out: dict[str, Any] = {
            "covered": self.covered,
            "total": self.total,
            "failures": list(self.failures),
            "largest_difference": self.largest,
            "items": self.items,
            "passed": self.passed,
        }
        if self.hardware is not None:
            out["hardware"] = self.hardware.view()
        return out


def scored_jobs(plan: FrozenPlan, states: Mapping[str, JobState]) -> list[Job]:
    """Return every finished job that decides a claim."""
    found = {
        item.job.id: item.job
        for claim in plan.document.claims
        for item in readings(plan.document, states, claim.metric)
        if item.status == "ok" and item.job.kind is not JobKind.REPEAT
    }
    return list(found.values())


def audit_jobs(
    plan: FrozenPlan, states: Mapping[str, JobState], stored: Callable[[str], bool]
) -> tuple[list[Job], list[str]]:
    """Build one audit job per result, and list results whose files are gone.

    Raises:
        ValueError: If the plan has no audit.
    """
    spec = plan.document.audit
    if spec is None:
        raise ValueError(
            "this plan has no [audit]. Add one to the study file, then: "
            "sendit amend --reason 'add an audit'"
        )
    needed: dict[str, Job] = {}
    audits, gone = [], []

    def closure(job: Job) -> list[Job]:
        above = [item for p in job.parents for item in closure(states[p.job_id].job)]
        return [*above, job]

    for job in scored_jobs(plan, states):
        family = closure(job)
        if not all(stored(item.id) for item in family):
            gone.append(job.key)
            continue
        needed.update({item.id: item for item in family})
        sources = [job, *(states[p.job_id].job for p in job.parents)]
        audits.append(
            Job.create(
                key=f"audit-{job.key}",
                kind=JobKind.AUDIT,
                stage=AUDIT_STAGE,
                task=f"audit-{job.task}"[:120],
                entrypoint=spec.entrypoint,
                seed=job.seed,
                axes=job.axes,
                params={
                    "metrics": sorted({claim.metric for claim in plan.document.claims}),
                    "tolerance": spec.tolerance,
                    "forbidden_modules": list(spec.forbidden_modules),
                },
                arm=job.arm,
                parents=tuple(
                    ParentRef(
                        job_id=item.id,
                        key=item.key,
                        task=item.task,
                        outputs=tuple(sorted(out.name for out in item.outputs)),
                    )
                    for item in sources
                ),
                datasets=job.datasets,
                software=plan.software[AUDIT_STAGE],
                timeout=spec.timeout,
            )
        )
    return [*needed.values(), *audits], gone


def audit_result(
    history: History, plan: PlanState, states: Mapping[str, JobState]
) -> AuditResult | None:
    """Judge the audit from the ledger. Returns nothing if none was started."""
    spec, code = plan.plan.document.audit, plan.plan.software.get(AUDIT_STAGE)
    runs = [
        run
        for version in history.same_tests(plan)
        if version.plan.software.get(AUDIT_STAGE) == code and version.plan.document.audit == spec
        for run in history.plan_runs(version.id, "audit")
    ]
    if not runs or spec is None:
        return None
    wanted = {job.id: job for job in scored_jobs(plan.plan, states)}
    covered, failures, largest, items = set(), [], 0.0, 0
    for state in outcomes(runs).values():
        if state.job.kind is not JobKind.AUDIT:
            continue
        target = state.job.parents[0].job_id
        if target not in wanted:
            continue
        if state.status is not JobStatus.DONE:
            if experiment_failed(state):
                reason = (state.failure or {}).get("message", "failed")
                failures.append(f"{state.job.key}: {reason.strip().splitlines()[0][:200]}")
            continue
        values = (state.result or {}).get("values", {})
        if problem := audit_problem(values, spec.tolerance):
            failures.append(f"{state.job.key}: {problem}")
            continue
        covered.add(target)
        largest = max(largest, abs(values["largest_difference"]))
        items += int(values["checked"])
    nodes = {
        name: node
        for run in history.confirm_runs(plan)
        for name, node in run.nodes.items()
    }
    hw = inspect_hardware(states.values(), nodes)
    return AuditResult(len(covered), len(wanted), tuple(sorted(failures)), largest, items, hw)


def audit_problem(values: Mapping[str, float], tolerance: float) -> str:
    """Return why an auditor's answer does not count as a pass, or nothing."""
    needed = ("passed", "checked", "largest_difference")
    if missing := [name for name in needed if name not in values]:
        return f"the auditor did not return {', '.join(missing)}"
    if values["passed"] != 1:
        return "the auditor says it does not match"
    if values["checked"] < 1:
        return "the auditor checked nothing"
    if abs(values["largest_difference"]) > tolerance:
        return f"differs by {values['largest_difference']:g}, and {tolerance:g} is allowed"
    return ""
