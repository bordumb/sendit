"""What people and programs see of a run. Every view is plain JSON data."""

from __future__ import annotations

from typing import Any

from ..domain.jobs import Job, JobKind
from ..domain.study import Mode
from .state import JobState, JobStatus, NodeInfo, RunState

HIDDEN = "hidden until the run finishes"


def scores_hidden(run: RunState) -> bool:
    """Whether a confirm run is still going and nobody chose to look early."""
    return run.mode is Mode.CONFIRM and run.active and not run.peeked


def _secret_names(run: RunState) -> set[str]:
    return {claim.metric for claim in run.document.claims}


def _is_score(name: str, secret: set[str]) -> bool:
    return any(name == metric or name.endswith(f".{metric}") for metric in secret)


def _scores(run: RunState, job: Job) -> bool:
    """Whether a job only makes scores. A repeated scoring job counts too."""
    return job.kind is JobKind.SCORE or (
        run.document.evaluator is not None and job.stage == "score"
    )


def visible_values(run: RunState, state: JobState) -> dict[str, Any]:
    """Return a job's numbers, without the scores that must stay hidden for now."""
    values = dict((state.result or {}).get("values", {}))
    if not scores_hidden(run):
        return values
    if _scores(run, state.job):
        return {}
    secret = _secret_names(run)
    return {name: value for name, value in values.items() if not _is_score(name, secret)}


def visible_non_finite(run: RunState, state: JobState) -> dict[str, str]:
    """Return non-finite metric labels without leaking hidden confirm scores."""
    found = dict((state.result or {}).get("non_finite", {}))
    if not found or not scores_hidden(run):
        return found
    if _scores(run, state.job):
        return {}
    secret = _secret_names(run)
    return {name: value for name, value in found.items() if not _is_score(name, secret)}


def visible_non_finite_logged(run: RunState, state: JobState) -> dict[str, int]:
    """Return counts of live non-finite metrics logged during a job, respecting confirm hiding."""
    found = dict(state.non_finite_logged)
    if not found or not scores_hidden(run):
        return found
    if _scores(run, state.job):
        return {}
    secret = _secret_names(run)
    return {name: count for name, count in found.items() if not _is_score(name, secret)}


def visible_text(run: RunState, state: JobState | None, text: str) -> str:
    """Return log text, without lines that mention a hidden score."""
    if not scores_hidden(run):
        return text
    if state is not None and _scores(run, state.job):
        return ""
    secret = _secret_names(run)
    lines = [
        f"[{HIDDEN}]\n" if any(name in line for name in secret) else line
        for line in text.splitlines(keepends=True)
    ]
    return "".join(lines)


def run_summary(run: RunState, now: float, note: str = "") -> dict[str, Any]:
    """Return one line's worth of facts about a run."""
    counts = {status.value: 0 for status in JobStatus}
    for state in run.jobs.values():
        counts[state.status.value] += 1
    lease = run.target.lease
    return {
        "run": run.id,
        "study": run.document.study.name,
        "mode": run.mode.value,
        "purpose": run.submission.purpose,
        "request_id": run.submission.request_id,
        "active": run.active,
        "outcome": run.outcome,
        "reason": run.cancelled or run.draining,
        "note": note,
        "jobs": {"total": len(run.jobs), **{k: v for k, v in counts.items() if v}},
        "reused": sum(state.reused for state in run.jobs.values()),
        "spent_usd": round(run.spent(now), 4),
        "budget_usd": lease.max_budget_usd if lease else None,
        "submitted_at": run.submitted_at,
        "finished_at": run.finished_at,
        "lease_ends": run.lease_ends if lease and run.active else None,
        "by": run.submission.actor.model_dump(mode="json"),
        "scores_hidden": scores_hidden(run),
        "peeked": run.peeked,
    }


def _job(run: RunState, state: JobState) -> dict[str, Any]:
    failure = state.failure if state.status is not JobStatus.DONE else None
    item: dict[str, Any] = {
        "key": state.job.key,
        "id": state.job.id,
        "stage": state.job.stage,
        "arm": state.job.arm,
        "seed": state.job.seed,
        "status": state.status.value,
        "reused": state.reused,
        "attempt": state.attempt,
        "nodes": [spot.node for spot in state.places],
        "started_at": state.started_at,
        "ended_at": state.ended_at,
        "checkpoint_step": (state.checkpoint or {}).get("step"),
        "checkpoint_phase": state.checkpoint_phase or None,
        "resumed_from": state.resumed_from,
        "failure": failure
        and {key: failure.get(key) for key in ("kind", "message", "traceback", "reason")},
        "values": visible_values(run, state),
        "usage": (state.result or {}).get("usage"),
        "resources": state.job.resources.model_dump(mode="json"),
    }
    if bad := visible_non_finite(run, state):
        item["non_finite"] = bad
    if logged_bad := visible_non_finite_logged(run, state):
        item["non_finite_logged"] = logged_bad
    if state.reused and state.result:
        if from_run := state.result.get("from_run"):
            item["from_run"] = from_run
        if from_study := state.result.get("from_study"):
            item["from_study"] = from_study
    if state.result and isinstance(state.result.get("hardware"), dict):
        item["hardware"] = state.result["hardware"]
    return item


def _node_cuda(node: NodeInfo) -> str | None:
    if not node.hardware:
        return None
    if raw := node.hardware.get("cuda"):
        return str(raw)
    gpus = node.hardware.get("gpus") or ()
    if gpus and isinstance(gpus[0], dict) and gpus[0].get("cuda"):
        return str(gpus[0]["cuda"])
    return None


def _node(node: NodeInfo) -> dict[str, Any]:
    return {
        "name": node.name,
        "status": node.status.value,
        "gpus": node.gpus,
        "gpu_model": node.shape.gpu_model if node.shape else None,
        "vram_gb": node.shape.vram_gb if node.shape else None,
        "cpus": node.shape.cpus if node.shape else None,
        "memory_gb": node.shape.memory_gb if node.shape else None,
        "cuda": _node_cuda(node),
        "local": node.local,
        "hourly_usd": node.hourly_usd,
        "requested_at": node.requested_at,
        "ready_at": node.ready_at,
        "released_at": node.released_at,
        "boot_seconds": node.boot_seconds,
        "prepare_seconds": node.prepare_seconds,
        "reason": node.reason,
        "no_stock": node.no_stock,
    }


def run_detail(run: RunState, now: float, note: str = "") -> dict[str, Any]:
    """Return everything about a run that fits on a screen or in a program."""
    return {
        **run_summary(run, now, note),
        "job_list": [_job(run, state) for state in run.jobs.values()],
        "machines": [_node(node) for node in run.nodes.values()],
        "target": run.target.model_dump(mode="json", exclude_defaults=True),
    }
