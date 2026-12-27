"""The report: every number in it comes from the ledger, and so does what went wrong."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import fmean
from typing import Any

from ..domain.evidence import ERROR_RATE
from ..domain.jobs import Job, JobKind
from ..domain.ledger import BrokenChainError, Entry, verify_chain
from ..domain.primitives import canonical_digest, plain
from ..ports.statistics import StatisticsPort
from .audits import audit_result
from .checks import judge_checks, latest_check
from .evidence import Records, cells, config_key, judge, readings
from .history import History, PlanState, outcomes
from .labels import Case, labels, openings
from .state import JobState, JobStatus, RunState
from .tuning import effort
from .versions import count_test_touches, inspect_hardware, study_versions_from_entries

type FindTest = Callable[[str], StatisticsPort]

REPORT_FORMAT = 1


class NotFinishedError(ValueError):
    """A confirm run is still going, so its scores stay hidden."""


def counts(states: Iterable[JobState]) -> dict[str, int]:
    """Count jobs so that planned is always the sum of the rest. Nothing can be left out."""
    found = {"planned": 0, "finished": 0, "failed": 0, "cancelled": 0, "missing": 0}
    names = {
        JobStatus.DONE: "finished",
        JobStatus.FAILED: "failed",
        JobStatus.CANCELLED: "cancelled",
    }
    for state in states:
        found["planned"] += 1
        found[names.get(state.status, "missing")] += 1
    return found


def _explore_counts(runs: Sequence[RunState]) -> dict[str, int]:
    launched = [state for run in runs for state in run.jobs.values() if not state.reused]
    return {**counts(launched), "runs": len(runs)}


def study_entries(entries: Iterable[Entry], study: str, upto: int | None = None) -> list[Entry]:
    """Return the ledger up to a study's last entry, or up to a given one."""
    kept = [entry for entry in entries if upto is None or entry.seq <= upto]
    last = max((entry.seq for entry in kept if entry.study == study), default=0)
    return [entry for entry in kept if entry.seq <= last]


def build(
    study: str,
    entries: Iterable[Entry],
    find_test: FindTest,
    records: Records,
    *,
    upto: int | None = None,
) -> dict[str, Any]:
    """Build a study's report as plain data. The same ledger always gives the same report.

    Raises:
        NotFinishedError: If showing it would reveal hidden scores.
        ValueError: If the ledger has nothing about this study.
    """
    kept = list(entries)
    scoped = study_entries(kept, study, upto)
    history = History.read(study, scoped)
    if not history.last_seq:
        raise ValueError(f"the ledger has nothing about a study called {study!r}")
    all_upto = [entry for entry in kept if entry.seq <= history.last_seq]
    plan = history.current
    body = _exploratory(history) if plan is None else confirmed(history, plan, find_test, records)
    versions = [item.view() for item in study_versions_from_entries(study, all_upto)]
    touches = count_test_touches(study, all_upto)
    body = plain(
        {
            "format": REPORT_FORMAT,
            "study": study,
            "upto": history.last_seq,
            **body,
            "versions": versions,
            "test_touches": touches,
        }
    )
    return {"id": f"{canonical_digest(body)[:8]}-{history.last_seq}", **body}


def verify(
    report_id: str, entries: Sequence[Entry], find_test: FindTest, records: Records
) -> dict[str, Any]:
    """Rebuild a report from the ledger and say whether it matches its ID."""
    digest, _, seq = report_id.partition("-")
    if not seq.isdigit() or len(digest) != 8:
        raise ValueError(f"{report_id!r} is not a report ID. They look like 7c1e90ab-412")
    try:
        verify_chain(entries)
    except BrokenChainError as exc:
        return {"id": report_id, "ok": False, "detail": f"the ledger was edited: {exc}"}
    study = next((entry.study for entry in entries if entry.seq == int(seq)), "")
    if not study:
        return {"id": report_id, "ok": False, "detail": "the ledger has no such report"}
    again = build(study, entries, find_test, records, upto=int(seq))
    if again["id"] != report_id:
        return {"id": report_id, "ok": False, "detail": f"the ledger gives {again['id']} instead"}
    return {"id": report_id, "ok": True, "detail": "matches the ledger", "report": again}


def make_case(
    history: History,
    plan: PlanState,
    find_test: FindTest,
    records: Records,
    *,
    started: bool = True,
) -> Case:
    """Gather everything known about a plan."""
    document = plan.plan.document
    states = outcomes(history.confirm_runs(plan), plan.plan.jobs)
    states = {job.id: states[job.id] for job in plan.plan.jobs}
    rate = ERROR_RATE / max(1, len(document.claims))
    results = tuple(
        judge(claim, document, states, find_test(claim.test), rate, records)
        for claim in (document.claims if started else ())
    )
    checked = latest_check(history)
    before = plan.frozen_seq or None
    return Case(
        history=history,
        plan=plan,
        states=states,
        results=results,
        found={c.metric: readings(document, states, c.metric) for c in document.claims},
        effort=effort(history.explored(before)),
        checks=None if checked is None else judge_checks(checked, find_test("sign-flip")),
        audit=audit_result(history, plan, states) if started else None,
        custom_tests=tuple(sorted({c.test for c in document.claims if find_test(c.test).custom})),
        started=started,
    )


def confirmed(
    history: History, plan: PlanState, find_test: FindTest, records: Records
) -> dict[str, Any]:
    """Report on a frozen plan."""
    running = [run for run in history.confirm_runs(plan) if run.active and not run.peeked]
    if running:
        raise NotFinishedError(
            f"run {running[0].id} is still going, and its scores stay hidden until every job is "
            "done. Look early with: sendit status --peek"
        )
    case = make_case(history, plan, find_test, records)
    document, states = plan.plan.document, case.states
    runs = history.confirm_runs(plan)
    metrics = {claim.metric for claim in document.claims}
    logged = {
        name
        for s in states.values()
        for name in (
            *(s.result or {}).get("values", {}),
            *(s.result or {}).get("non_finite", {}),
        )
    } - metrics
    ids = {version.id for version in history.chain(plan)}
    reads = openings(history, ids)
    explored = history.explored()
    before = [run for run in explored if history.run_seqs[run.id] < plan.frozen_seq]
    after = [run for run in explored if history.run_seqs[run.id] > plan.frozen_seq]
    arms = dict.fromkeys(
        arm for claim in document.claims for arm in (claim.treatment, *claim.baselines)
    )
    deleted = {run.id: history.deleted[run.id] for run in runs if run.id in history.deleted}
    non_finite = _non_finite_records(states.values())
    nodes = {name: node for run in runs for name, node in run.nodes.items()}
    hardware = inspect_hardware(states.values(), nodes).view()
    body: dict[str, Any] = {
        "kind": "confirm",
        "claims": [_claim(result) for result in case.results],
        "labels": [label.model_dump(mode="json") for label in labels(case)],
        "runs": {
            "confirm": {
                **counts(states.values()),
                "runs": len(runs),
                "restarted_after_losing_a_machine": sum(
                    state.infra_restarts for run in runs for state in run.jobs.values()
                ),
            },
            "explore_before_freeze": _explore_counts(before),
            "explore_after_freeze": _explore_counts(after),
        },
        "failures": _failures(states.values()),
        "tried": {
            "claims": len(document.claims),
            "comparisons": sum(len(claim.baselines) for claim in document.claims),
            "other_metrics": sorted(logged),
        },
        "tuning": {
            arm: {
                "trials": case.effort[arm].trials if arm in case.effort else 0,
                "gpu_hours": round(case.effort[arm].gpu_seconds / 3600, 4)
                if arm in case.effort
                else 0.0,
                "settings": plan.plan.picks[arm].params if arm in plan.plan.picks else {},
                "how": plan.plan.picks[arm].how if arm in plan.plan.picks else "",
            }
            for arm in arms
        },
        "sealed": _sealed(history, plan, reads, ids),
        "audit": case.audit.view() if case.audit else None,
        "checks": None if case.checks is None else [item.view() for item in case.checks],
        "plan": {
            "id": plan.id,
            "digest": plan.plan.digest(),
            "frozen_at": plan.frozen_at,
            "approved_by": plan.approved_by.model_dump(mode="json") if plan.approved_by else None,
            "seeds": list(plan.plan.seeds),
            "anchors": plan.anchors,
        },
        "changes": _changes(history, plan, find_test, records),
        "files_deleted": deleted,
        "hardware": hardware,
        "scores": _scores(case),
        "refused": history.refused,
        "spent_usd": round(sum(run.spent(history.last_time) for run in history.runs.values()), 2),
    }
    if non_finite:
        body["non_finite"] = non_finite
    return body


def _claim(result: Any) -> dict[str, Any]:
    claim = result.claim
    return {
        "name": claim.name,
        "question": claim.question,
        "metric": claim.metric,
        "better": claim.better,
        "unit": claim.unit,
        "min_effect": claim.min_effect,
        "test": claim.test,
        "correction": claim.correction.value,
        "decided_against": claim.main_rival,
        "treatment": claim.treatment,
        "answer": result.answer,
        "pairs": result.pairs,
        "comparisons": [item.model_dump(mode="json") for item in result.comparisons],
        "tasks": result.tasks,
    }


def _failures(states: Iterable[JobState]) -> list[dict[str, str]]:
    found = []
    for state in states:
        if state.status is JobStatus.DONE:
            continue
        failure = state.failure or {}
        text = failure.get("message") or failure.get("reason") or "never started"
        found.append(
            {
                "job": state.job.key,
                "status": "missing" if not state.status.final else state.status.value,
                "why": text.strip().splitlines()[0][:200],
            }
        )
    return found


def _sealed(
    history: History, plan: PlanState, reads: Sequence[Any], ids: set[str]
) -> list[dict[str, Any]]:
    names = sorted({data.name for job in plan.plan.jobs for data in job.datasets if data.sealed})
    found = []
    for name in names:
        hashes = {sha for sha, _ in plan.plan.data[name].values()}
        others = {
            read.plan
            for read in (*history.reads, *history.elsewhere)
            if read.sha256 in hashes and read.plan not in ids
        }
        item = history.sealed.get(name)
        found.append(
            {
                "name": name,
                "sealed_at": item.time if item else None,
                "overlap": item.overlap if item else {},
                "opened_by_jobs": len({read.job_id for read in reads if read.dataset == name}),
                "opened_by_other_plans": len(others),
            }
        )
    return found


def _changes(
    history: History, plan: PlanState, find_test: FindTest, records: Records
) -> list[dict[str, Any]]:
    """List amendments, each with the result the replaced plan gave, if it had one."""
    versions, found = history.chain(plan), []
    for before, after in zip(versions, versions[1:], strict=False):
        entry: dict[str, Any] = {
            "plan": after.id,
            "replaces": before.id,
            "at": after.frozen_at,
            "reason": after.plan.reason,
            "changed": after.plan.changes_since(before.plan),
        }
        if not after.plan.same_test(plan.plan) or not before.plan.same_test(plan.plan):
            old = make_case(history, before, find_test, records)
            if any(state.status is JobStatus.DONE for state in old.states.values()):
                entry["earlier_result"] = [_claim(result) for result in old.results]
        found.append(entry)
    return found


def _scores(case: Case) -> dict[str, list[dict[str, Any]]]:
    """Give every score behind the claims, so anyone can redo the statistics."""
    found = {}
    for metric, items in case.found.items():
        found[metric] = [
            {"arm": arm, "seed": seed, "status": cell.status, "value": cell.value}
            for (arm, seed), cell in cells(items).items()
        ]
    return found


def _exploratory(history: History) -> dict[str, Any]:
    """Report on a study without a frozen plan. It can suggest, and never confirm."""
    explored = history.explored()
    newest = explored[-1] if explored else next(reversed(history.runs.values()), None)
    table: list[dict[str, Any]] = []
    non_finite: list[dict[str, Any]] = []
    hardware: dict[str, Any] = {"labels": [], "fingerprints": [], "mixed": False, "warning": ""}
    if newest is not None:
        source_runs = explored or [newest]
        states = outcomes(source_runs)
        table = _summary([state for state in states.values()])
        non_finite = _non_finite_records(states.values())
        nodes = {name: node for run in source_runs for name, node in run.nodes.items()}
        hardware = inspect_hardware(states.values(), nodes).view()
    others = [run for run in history.runs.values() if run not in explored]
    body: dict[str, Any] = {
        "kind": "exploratory",
        "summary": table,
        "runs": {
            "explore": _explore_counts(explored),
            "practice_and_checks": _explore_counts(others),
        },
        "failures": _failures(s for run in explored for s in run.jobs.values()),
        "hardware": hardware,
        "tuning": {
            arm: {"trials": item.trials, "gpu_hours": round(item.gpu_seconds / 3600, 4)}
            for arm, item in sorted(effort(explored).items())
        },
        "refused": history.refused,
        "spent_usd": round(sum(run.spent(history.last_time) for run in history.runs.values()), 2),
    }
    if non_finite:
        body["non_finite"] = non_finite
    return body


def _non_finite_map(state: JobState) -> dict[str, str]:
    result = state.result or {}
    found = {str(name): str(label) for name, label in result.get("non_finite", {}).items()}
    for name, value in result.get("values", {}).items():
        if isinstance(value, float) and not math.isfinite(value):
            found.setdefault(str(name), str(value))
    return dict(sorted(found.items()))


def _non_finite_records(states: Iterable[JobState]) -> list[dict[str, Any]]:
    found = []
    for state in states:
        if bad := _non_finite_map(state):
            found.append({"job": state.job.key, "metrics": bad})
    return found


def _summary(states: Sequence[JobState]) -> list[dict[str, Any]]:
    by_id: Mapping[str, JobState] = {state.job.id: state for state in states}
    groups: dict[tuple[str, ...], dict[str, list[float]]] = {}
    bad_counts: dict[tuple[str, ...], dict[str, int]] = {}
    seeds: dict[tuple[str, ...], set[int]] = {}

    def settings(job: Job) -> str:
        if not job.params and job.parents and job.parents[0].job_id in by_id:
            return settings(by_id[job.parents[0].job_id].job)
        return config_key(job.params)[:8]

    for state in states:
        job = state.job
        if state.status is not JobStatus.DONE or job.kind is JobKind.REPEAT:
            continue
        axes = " ".join(f"{k}={v}" for k, v in job.axes.items() if k != "arm")
        key = (job.task, job.arm or "", axes, settings(job))
        seeds.setdefault(key, set()).add(job.seed)
        values = (state.result or {}).get("values", {})
        bad = _non_finite_map(state)
        if values or bad:
            groups.setdefault(key, {})
        for name, value in values.items():
            if (
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                groups[key].setdefault(name, []).append(float(value))
        for name in bad:
            counts_for_key = bad_counts.setdefault(key, {})
            counts_for_key[name] = counts_for_key.get(name, 0) + 1
    rows: list[dict[str, Any]] = []
    for key, values in sorted(groups.items()):
        row: dict[str, Any] = {
            "task": key[0],
            "arm": key[1],
            "axes": key[2],
            "settings": key[3],
            "seeds": len(seeds[key]),
            "means": {name: fmean(found) for name, found in sorted(values.items())},
        }
        if bad_counts.get(key):
            row["non_finite"] = dict(sorted(bad_counts[key].items()))
        rows.append(row)
    return rows
