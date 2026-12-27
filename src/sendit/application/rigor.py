"""Requests that keep experiments honest: freezing, sealing, auditing and reporting."""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Mapping
from typing import Any

from ..domain.access import Grant, Power
from ..domain.jobs import BlobRef, JobKind, Plan
from ..domain.ledger import EntryType
from ..domain.primitives import plain, tuples
from ..domain.study import Mode, StudyDocument
from ..domain.target import Target
from .audits import audit_jobs, audit_result
from .checks import judge_checks, latest_check
from .commits import CommitStore, read_tree
from .compiler import Facts
from .coordinator import RefusedError, commit_space
from .freezing import draft
from .history import History, PlanState, outcomes
from .labels import labels, openings
from .operations import SUBMIT_CHECKS, Service, operation
from .plans import FrozenPlan, compare, read_facts
from .report import build, make_case, verify
from .state import JobStatus, blob
from .submission import EnvironmentBuild, Submission
from .tuning import tuning_jobs
from .versions import count_test_touches, study_versions_from_entries


def history_of(service: Service, study: str) -> History:
    """Rebuild a study's history from the ledger."""
    return History.read(study, service.ledger.entries())


def _records(service: Service) -> Callable[[str], Mapping[str, Any]]:
    return lambda sha256: json.loads(service.blobs.read(sha256))


def _facts(raw: Mapping[str, Any], history: History, document: StudyDocument) -> Facts:
    """Read the client's file hashes, taking sealed data from the ledger and nowhere else."""
    found = read_facts(raw)
    data = dict(found.data)
    for dataset in document.datasets:
        if dataset.sealed:
            data.pop(dataset.name, None)
            item = history.sealed.get(dataset.name)
            if item is not None and item.unsealed_at is None:
                data[dataset.name] = item.as_pieces()
    return Facts(software=found.software, data=data)


# Sealed data


@operation("sealed", Power.READ)
def _sealed(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return the hashes of sealed data, never the data."""
    del who
    found = history_of(service, args["study"]).sealed
    return {
        name: item.pieces
        for name, item in found.items()
        if name in args["names"] and item.unsealed_at is None
    }


@operation("seal", Power.SEAL)
def _seal(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Record sealed data. The files arrive already encrypted."""
    study, name = args["study"], args["name"]
    history = history_of(service, study)
    known = history.sealed.get(name)
    pieces = {part: (item["sha256"], item["size"]) for part, item in args["pieces"].items()}
    if reopened := {sha for sha, _ in pieces.values()} & _ever_unsealed(service):
        raise RefusedError(
            f"{name} was unsealed before, so it can never count as sealed again "
            f"({', '.join(sorted(sha[:12] for sha in reopened))})"
        )
    if known is not None and known.unsealed_at is None:
        if known.pieces == pieces:
            return {"name": name, "new": False}
        raise RefusedError(f"{name} is already sealed with other content. Use a new name")
    for item in args["pieces"].values():
        ref = BlobRef.model_validate(item["blob"])
        if not service.blobs.has(ref.sha256):
            raise RefusedError("the encrypted file was not uploaded")
        service.coordinator.tools.sealed.keep(item["sha256"], item["key"], ref)
    data = {"name": name, "pieces": pieces, "overlap": args.get("overlap", {})}
    service.ledger.append(EntryType.DATA_SEALED, plain(data), study=study, actor=who.actor)
    return {"name": name, "new": True}


def _ever_unsealed(service: Service) -> set[str]:
    found: set[str] = set()
    for entry in service.ledger.entries(types=[EntryType.DATA_UNSEALED]):
        found |= set(entry.data["hashes"])
    return found


@operation("unseal", Power.SEAL)
def _unseal(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """End sealing for good and return the keys."""
    study, name, reason = args["study"], args["name"], args["reason"].strip()
    item = history_of(service, study).sealed.get(name)
    if item is None or item.unsealed_at is not None:
        raise RefusedError(f"{name} is not sealed")
    if not reason:
        raise RefusedError("say why, for the record: --reason '...'")
    hashes = sorted({sha for sha, _ in item.pieces.values()})
    data = {"name": name, "reason": reason, "hashes": hashes}
    service.ledger.append(EntryType.DATA_UNSEALED, data, study=study, actor=who.actor)
    sealed = service.coordinator.tools.sealed
    found = {}
    for part, (sha, _) in item.pieces.items():
        ref = sealed.encrypted(sha)
        if ref is not None:
            found[part] = {"key": sealed.key(sha), "blob": ref.model_dump(mode="json")}
    return found


@operation("sealed_key", Power.READ)
def _sealed_key(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Always refuse. Keys only go to the machines that run a frozen plan's jobs."""
    raise service.refuse(
        who, f"read the key of {args.get('name', 'sealed data')}", "frozen plan", args["study"]
    )


@operation("data_history", Power.READ)
def _data_history(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List when each dataset was sealed, opened and unsealed."""
    del who
    history = history_of(service, args["study"])
    found = []
    for item in history.sealed.values():
        reads = openings(history, {read.plan for read in history.reads})
        found.append(
            {
                "name": item.name,
                "sealed_at": item.time,
                "sealed_by": item.actor.name,
                "overlap": item.overlap,
                "unsealed_at": item.unsealed_at,
                "unseal_reason": item.unseal_reason,
                "openings": [
                    {
                        "plan": read.plan,
                        "run": read.run,
                        "job": history.runs[read.run].jobs[read.job_id].job.key,
                        "at": read.time,
                        "by": read.actor.name,
                    }
                    for read in reads
                    if read.dataset == item.name
                ],
            }
        )
    return found


# Plans


@operation("draft", Power.RUN)
def _draft(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Draft a frozen plan, or a change to one. Nothing is fixed until a person approves."""
    document = StudyDocument.parse(args["document"])
    history = history_of(service, document.study.name)
    environment = args.get("environment")
    plan = draft(
        document,
        _facts(args["facts"], history, document),
        history,
        service.test,
        secrets.randbelow,
        who.actor,
        code={name: BlobRef.model_validate(ref) for name, ref in args["code"].items()},
        environment=environment and EnvironmentBuild.model_validate(tuples(environment)),
        reason=args.get("reason", ""),
    )
    service.ledger.append(
        EntryType.PLAN_DRAFTED,
        {"plan": plan.model_dump(mode="json")},
        study=plan.study,
        actor=who.actor,
    )
    state = PlanState(plan, service.clock())
    return _plan_view(service, history, state)


def _plan_view(service: Service, history: History, state: PlanState) -> dict[str, Any]:
    plan = state.plan
    stages: dict[str, int] = {}
    for job in plan.jobs:
        kind = "repeat" if job.kind is JobKind.REPEAT else job.stage
        stages[kind] = stages.get(kind, 0) + 1
    history.plans.setdefault(state.id, state)
    case = make_case(history, state, service.test, _records(service), started=False)
    before = history.plans.get(plan.amends or "")
    return {
        "id": state.id,
        "digest": plan.digest(),
        "study": plan.study,
        "frozen_at": state.frozen_at,
        "amends": plan.amends,
        "reason": plan.reason,
        "changes": plan.changes_since(before.plan) if before else [],
        "claims": [claim.model_dump(mode="json") for claim in plan.document.claims],
        "seeds": list(plan.seeds),
        "jobs": stages,
        "picks": {arm: item.model_dump(mode="json") for arm, item in plan.picks.items()},
        "outlook": [item.model_dump(mode="json") for item in plan.outlook],
        "sealed": sorted({d.name for job in plan.jobs for d in job.datasets if d.sealed}),
        "labels": [label.model_dump(mode="json") for label in labels(case)],
        "anchors": state.anchors,
    }


@operation("approve", Power.APPROVE)
def _approve(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Freeze a drafted plan. From now on only an amendment can change it."""
    history = history_of(service, args["study"])
    state = history.plans.get(args["plan"])
    if state is None:
        raise RefusedError(f"there is no drafted plan {args['plan']!r}")
    current = history.current
    if state.frozen_at is None:
        if (current.id if current else None) != state.plan.amends:
            raise RefusedError("another plan was frozen after this draft. Draft it again")
        kind = EntryType.PLAN_AMENDED if state.plan.amends else EntryType.PLAN_FROZEN
        data = {"plan": state.id, "digest": state.plan.digest(), "reason": state.plan.reason}
        service.ledger.append(kind, data, study=args["study"], actor=who.actor)
    history = history_of(service, args["study"])
    return _plan_view(service, history, history.plans[state.id])


@operation("plan", Power.READ)
def _plan(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return the frozen plan in full, with a summary."""
    del who
    history = history_of(service, args["study"])
    state = history.plans.get(args["plan"]) if args.get("plan") else history.current
    if state is None:
        return None
    view = _plan_view(service, history, state)
    return {**view, "plan": state.plan.model_dump(mode="json")}


@operation("anchored", Power.RUN)
def _anchored(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Record that a plan's hash was published somewhere else."""
    state = history_of(service, args["study"]).plans.get(args["plan"])
    if state is None or state.plan.digest() != args["digest"]:
        raise RefusedError("the proof is for another plan")
    data = {name: args[name] for name in ("plan", "digest", "kind", "proof")}
    service.ledger.append(EntryType.PLAN_ANCHORED, data, study=args["study"], actor=who.actor)
    return {"plan": state.id}


@operation("differences", Power.READ)
def _differences(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Say how the working files differ from the frozen plan."""
    del who
    document = StudyDocument.parse(args["document"])
    history = history_of(service, document.study.name)
    if history.current is None:
        raise RefusedError(f"{document.study.name} has no frozen plan. Run: sendit freeze")
    plan = history.current.plan
    facts = _facts(args["facts"], history, document)
    data = {
        name: {
            part: value
            for part in plan.data.get(name, {})
            if (value := getattr(pieces, part)) is not None
        }
        for name, pieces in facts.data.items()
    }
    return compare(plan.source, plan.software, plan.data, document, facts.software, data)


def _only_the_plan(service: Service, who: Grant, submission: Submission) -> Submission:
    """Let a confirm run do exactly what the frozen plan says, with the plan's own files."""
    if submission.mode is not Mode.CONFIRM:
        return submission
    study = submission.document.study.name
    state = history_of(service, study).current
    if state is None or submission.frozen != state.id or submission.purpose != "run":
        raise service.refuse(who, "start a confirm run that is not frozen", "frozen plan", study)
    plan: FrozenPlan = state.plan
    if {job.id for job in submission.plan.jobs} != {job.id for job in plan.jobs}:
        raise service.refuse(who, "change the jobs of a frozen plan", "sendit amend", study)
    local = submission.target.backend == "local"
    jobs = submission.plan.model_copy(update={"jobs": plan.jobs, "fixed": True})
    return submission.model_copy(
        update={
            "document": plan.document,
            "plan": jobs,
            "code": plan.code,
            "environment": None if local else plan.environment,
        }
    )


SUBMIT_CHECKS.append(_only_the_plan)


@operation("peek", Power.CONFIRM)
def _peek(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Show a confirm run's scores early. The report will say so."""
    run = service.run(args.get("run", ""))
    if run.mode is Mode.CONFIRM and run.active and not run.peeked:
        service.coordinator.note_fact(run.id, EntryType.PEEKED, {}, who.actor)
    return {"run": run.id, "peeked": run.peeked}


# Checks and audits


@operation("tuning", Power.RUN)
def _tuning(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Build equal tuning jobs from everything tried so far."""
    del who
    document = StudyDocument.parse(args["document"])
    history = history_of(service, document.study.name)
    facts = _facts(args["facts"], history, document)
    jobs = tuning_jobs(document, facts, history, args.get("arms"), args.get("trials"))
    return [job.model_dump(mode="json") for job in jobs]


@operation("audit", Power.CONFIRM)
def _audit(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Recompute the main metric with the auditor that was frozen in the plan."""
    study = args["study"]
    history = history_of(service, study)
    state = history.current
    if state is None:
        raise RefusedError(f"{study} has no frozen plan. Run: sendit freeze")
    runs = history.confirm_runs(state)
    if not runs or any(run.active for run in runs):
        raise RefusedError("the confirm run has to finish before it can be audited")
    known = {run.submission.request_id: run.id for run in service.coordinator.runs.values()}
    if args["request_id"] in known:
        return {"run": known[args["request_id"]], "gone": []}
    commits = CommitStore(service.blobs, commit_space(Mode.CONFIRM))
    plan = state.plan
    states = outcomes(runs, plan.jobs)
    jobs, gone = audit_jobs(plan, states, lambda job_id: commits.reusable(job_id) is not None)
    if not any(job.kind is JobKind.AUDIT for job in jobs):
        raise RefusedError("there is nothing to audit: no finished result has its files")
    environment = args.get("environment")
    submission = Submission(
        request_id=args["request_id"],
        document=plan.document,
        target=Target.parse(args["target"]),
        mode=Mode.CONFIRM,
        plan=Plan(jobs=tuple(jobs), fixed=True),
        code=plan.code,
        python=tuple(args["python"]),
        environment=environment and EnvironmentBuild.model_validate(tuples(environment)),
        actor=who.actor,
        frozen=state.id,
        purpose="audit",
        max_usd=args.get("max_usd"),
    )
    service.need_budget(who, submission)
    return {"run": service.coordinator.submit(submission, args.get("secrets") or {}), "gone": gone}


@operation("check_results", Power.READ)
def _check_results(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return what the newest code checks found."""
    del who
    run = latest_check(history_of(service, args["study"]))
    if run is None:
        raise RefusedError("no code check has finished yet. Run: sendit check")
    return [item.view() for item in judge_checks(run, service.test("sign-flip"))]


@operation("audit_result", Power.READ)
def _audit_result(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return how much of the confirm run was audited, and what failed."""
    del who
    entries = list(service.ledger.entries())
    history = History.read(args["study"], entries)
    state = history.current
    if state is None:
        raise RefusedError("there is no frozen plan to audit")
    states = outcomes(history.confirm_runs(state), state.plan.jobs)
    found = audit_result(history, state, states)
    if found is None:
        raise RefusedError("no audit was started. Run: sendit audit")
    return {**found.view(), "test_touches": count_test_touches(args["study"], entries)}


@operation("versions", Power.READ)
def _versions(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List immutable versions (`v1`, `v2`, ...) of a study and its test-set touches."""
    del who
    study = args["study"]
    entries = list(service.ledger.entries())
    history = History.read(study, entries)
    versions = [item.view() for item in study_versions_from_entries(study, entries)]
    latest = next(reversed(history.runs.values()), None)
    return {
        "study": study,
        "versions": versions,
        "test_touches": count_test_touches(study, entries),
        "follows": latest.document.study.follows if latest else None,
        "tags": list(latest.document.study.tags) if latest else [],
    }


@operation("catalog", Power.READ)
def _catalog(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Summarize every study in the ledger: latest version, kind, status, touches, and results."""
    del who, args
    entries = list(service.ledger.entries())
    studies = sorted({entry.study for entry in entries if entry.study})
    rows = []
    for study in studies:
        history = History.read(study, entries)
        versions = study_versions_from_entries(study, entries)
        latest_ver = versions[-1] if versions else None
        latest_run = next(reversed(history.runs.values()), None)
        rows.append(
            {
                "study": study,
                "version": latest_ver.label if latest_ver else "",
                "kind": latest_ver.kind if latest_ver else "",
                "status": latest_ver.status if latest_ver else (
                    "running" if latest_run and latest_run.active else (
                        latest_run.outcome if latest_run else "new"
                    )
                ),
                "test_touches": count_test_touches(study, entries),
                "result": latest_ver.result_summary if latest_ver else "",
                "runs": len(history.runs),
                "real_runs": sum(len(v.runs) for v in versions),
                "tags": list(latest_run.document.study.tags) if latest_run else [],
                "follows": latest_run.document.study.follows if latest_run else None,
                "hardware_mixed": bool(latest_ver and latest_ver.hardware.mixed),
            }
        )
    return rows


# Reports


@operation("report", Power.READ)
def _report(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Build a study's report from the ledger."""
    del who
    return build(args["study"], service.ledger.entries(), service.test, _records(service))


@operation("verify", Power.READ)
def _verify(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Check a report's ID against the ledger."""
    del who
    entries = list(service.ledger.entries())
    return verify(args["id"], entries, service.test, _records(service))


@operation("reply", Power.RUN)
def _reply(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Add the author's reply to a label. The label itself stays."""
    history = history_of(service, args["study"])
    state = history.current
    if state is None:
        raise RefusedError("only a frozen plan has labels")
    case = make_case(history, state, service.test, _records(service))
    known = [label.id for label in labels(case)]
    if args["label"] not in known:
        raise RefusedError(f"there is no label {args['label']!r}. There are: {', '.join(known)}")
    data = {"plan": state.id, "label": args["label"], "text": args["text"].strip()}
    service.ledger.append(EntryType.LABEL_REPLY, data, study=args["study"], actor=who.actor)
    return data


@operation("delete_files", Power.APPROVE)
def _delete_files(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Delete a finished run's output files. Its results and history stay."""
    run = service.run(args["run"])
    if run.active:
        raise RefusedError(f"run {run.id} is still going")

    def files(states: Any) -> set[str]:
        found: set[str] = set()
        for state in states:
            for raw in ((state.result or {}).get("outputs") or {}).values():
                ref = blob(raw)
                if ref.kind.value == "tree" and service.blobs.has(ref.sha256):
                    found |= {item.sha256 for item in read_tree(service.blobs, ref).values()}
                found.add(ref.sha256)
            if state.checkpoint is not None:
                found.add(state.checkpoint["blob"]["sha256"])
        return found

    kept: set[str] = set()
    for other in service.coordinator.runs.values():
        # A job another run also uses keeps its files.
        kept |= files(s for s in other.jobs.values() if other.id != run.id)
        for state in other.jobs.values():
            if state.result and state.status is JobStatus.DONE:
                kept.add(state.result["record"]["sha256"])
        kept |= {ref.sha256 for ref in other.submission.code.values()}
    gone = sorted(sha for sha in files(run.jobs.values()) - kept if service.blobs.has(sha))
    data = {"files": len(gone), "reason": args.get("reason", "")}
    service.ledger.append(
        EntryType.FILES_DELETED,
        data,
        study=run.document.study.name,
        run=run.id,
        actor=who.actor,
    )
    for sha256 in gone:
        service.blobs.delete_blob(sha256)
    return {"run": run.id, **data}


__all__ = ["Service", "history_of"]
