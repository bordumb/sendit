"""What people and programs see of a run. Every view is plain JSON data."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..domain.jobs import Job, JobKind
from ..domain.study import Mode
from .state import JobState, JobStatus, NodeInfo, NodeStatus, RunState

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


def metric_hidden(run: RunState, state: JobState, metric_name: str) -> bool:
    """Whether one metric on one job must stay hidden under confirm anti-peeking."""
    if not scores_hidden(run):
        return False
    if _scores(run, state.job):
        return True
    return _is_score(metric_name, _secret_names(run))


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


def _stall_seconds(run: RunState, state: JobState, now: float | None) -> float | None:
    if state.status is not JobStatus.RUNNING or now is None:
        return None
    stage = next((s for s in run.document.stages if s.name == state.job.stage), None)
    threshold = float(stage.stall_warn) if stage is not None else 300.0
    progress = state.live.get("progress") or {}
    last_ts = progress.get("updated_at") or state.live.get("updated_at") or state.started_at
    if last_ts is None:
        return None
    quiet = now - float(last_ts)
    if quiet < threshold:
        return None
    for spot in state.places:
        node = run.nodes.get(spot.node)
        if (
            node is not None
            and isinstance(node.live.get("gpu_percent"), int | float)
            and float(node.live["gpu_percent"]) >= 5.0
        ):
            return None
    return round(quiet, 1)


def _visible_events(
    events: list[dict[str, Any]], hidden: bool, is_score_job: bool, secret: set[str]
) -> list[dict[str, Any]]:
    if not events:
        return []
    if hidden and is_score_job:
        return []
    if not hidden:
        return [dict(item) for item in events]
    cleaned: list[dict[str, Any]] = []
    for item in events:
        data = item.get("data") or {}
        if isinstance(data, Mapping):
            safe_data = {k: v for k, v in data.items() if not _is_score(str(k), secret)}
        else:
            safe_data = {}
        cleaned.append({**item, "data": safe_data})
    return cleaned


def visible_live(run: RunState, state: JobState, now: float | None = None) -> dict[str, Any]:
    """Return bounded live observability state for one job, strictly honoring confirm hiding."""
    raw = state.live
    stalled = _stall_seconds(run, state, now)
    if not raw and stalled is None:
        return {}
    hidden = scores_hidden(run)
    is_score_job = _scores(run, state.job)
    secret = _secret_names(run) if hidden else set()
    out: dict[str, Any] = {}
    if progress := raw.get("progress"):
        out["progress"] = dict(progress)
    if "updated_at" in raw:
        out["updated_at"] = raw["updated_at"]
    if stalled is not None:
        out["stalled_seconds"] = stalled
    if not (hidden and is_score_job):
        if latest := raw.get("latest"):
            kept = {k: v for k, v in latest.items() if not hidden or not _is_score(k, secret)}
            if kept:
                out["latest"] = kept
        if summary := raw.get("summary"):
            kept_s = {
                k: dict(v) for k, v in summary.items() if not hidden or not _is_score(k, secret)
            }
            if kept_s:
                out["summary"] = kept_s
        if spark := raw.get("spark"):
            kept_sp = {
                k: list(v) for k, v in spark.items() if not hidden or not _is_score(k, secret)
            }
            if kept_sp:
                out["spark"] = kept_sp
        if warnings := raw.get("warnings"):
            kept_w = {
                k: dict(v) for k, v in warnings.items() if not hidden or not _is_score(k, secret)
            }
            if kept_w:
                out["warnings"] = kept_w
        if events := _visible_events(list(raw.get("events") or ()), hidden, is_score_job, secret):
            out["events"] = events
    return out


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


def _run_economics(run: RunState) -> tuple[float, float | None, float | None]:
    burn = sum(
        node.hourly_usd
        for node in run.nodes.values()
        if node.status in (NodeStatus.REQUESTED, NodeStatus.READY)
    )
    if not run.active:
        return round(burn, 4), None, None
    running = [s for s in run.jobs.values() if s.status is JobStatus.RUNNING]
    waiting = [s for s in run.jobs.values() if s.status is JobStatus.WAITING]
    done_durs = [
        float(s.ended_at - s.started_at)
        for s in run.jobs.values()
        if s.status is JobStatus.DONE
        and not s.reused
        and s.started_at is not None
        and s.ended_at is not None
        and s.ended_at > s.started_at
    ]
    running_etas = [
        float(eta)
        for s in running
        if isinstance(eta := (s.live.get("progress") or {}).get("eta_seconds"), int | float)
    ]
    est_seconds: float | None = None
    if running_etas:
        current_wave = max(running_etas)
        extra_waves = 0.0
        if waiting and running:
            avg_job = sum(done_durs) / len(done_durs) if done_durs else current_wave
            parallel = max(1, len(running))
            extra_waves = (len(waiting) / parallel) * avg_job
        est_seconds = round(max(0.0, current_wave + extra_waves), 1)
    elif done_durs and (running or waiting):
        avg_job = sum(done_durs) / len(done_durs)
        parallel = max(1, len(running))
        est_seconds = round(((len(running) + len(waiting)) / parallel) * avg_job, 1)
    est_usd = (
        round(burn * est_seconds / 3600.0, 4) if est_seconds is not None and burn > 0 else None
    )
    return round(burn, 4), est_seconds, est_usd


def run_summary(run: RunState, now: float, note: str = "") -> dict[str, Any]:
    """Return one line's worth of facts about a run."""
    counts = {status.value: 0 for status in JobStatus}
    for state in run.jobs.values():
        counts[state.status.value] += 1
    lease = run.target.lease
    burn_rate, est_seconds, est_usd = _run_economics(run)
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
        "burn_rate_usd_hr": burn_rate,
        "est_remaining_seconds": est_seconds,
        "est_remaining_usd": est_usd,
        "submitted_at": run.submitted_at,
        "finished_at": run.finished_at,
        "lease_ends": run.lease_ends if lease and run.active else None,
        "by": run.submission.actor.model_dump(mode="json"),
        "scores_hidden": scores_hidden(run),
        "peeked": run.peeked,
    }


def job_view(run: RunState, state: JobState, now: float | None = None) -> dict[str, Any]:
    """Return one job's safe, plain-JSON summary view."""
    failure = state.failure if state.status is not JobStatus.DONE else None
    item: dict[str, Any] = {
        "key": state.job.key,
        "id": state.job.id,
        "stage": state.job.stage,
        "kind": state.job.kind.value,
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
        "transfers": (state.result or {}).get("transfers", []),
        "resources": state.job.resources.model_dump(mode="json"),
    }
    if scores_hidden(run) and item["transfers"]:
        item["transfers"] = [
            {k: v for k, v in row.items() if k != "sha256"} for row in item["transfers"]
        ]
    if scores_hidden(run) and item["usage"]:
        item["usage"] = {k: v for k, v in item["usage"].items() if k != "telemetry"}
    if live := visible_live(run, state, now):
        item["live"] = live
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


def node_view(node: NodeInfo, now: float | None = None) -> dict[str, Any]:
    """Return one machine's safe, plain-JSON summary view."""
    out: dict[str, Any] = {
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
        "runtime": node.runtime,
        "reason": node.reason,
        "no_stock": node.no_stock,
    }
    if now is not None and node.status.value == "requested":
        out["startup_phase"] = "provisioning" if node.connected_at is None else "preparing"
        start = node.requested_at if node.connected_at is None else node.connected_at
        out["phase_seconds"] = max(0, int(now - start))
    if node.live:
        out["live"] = dict(node.live)
    return out


def run_detail(run: RunState, now: float, note: str = "") -> dict[str, Any]:
    """Return everything about a run that fits on a screen or in a program."""
    detail = {
        **run_summary(run, now, note),
        "job_list": [job_view(run, state, now) for state in run.jobs.values()],
        "machines": [node_view(node, now) for node in run.nodes.values()],
        "environment": {
            "lock_sha256": run.submission.environment.lock_sha256
            if run.submission.environment
            else None,
            "python": run.document.environment.python,
            "image": run.document.environment.image,
            "baked": bool(run.document.environment.baked_image),
            "volume": bool(run.target.cache and run.target.cache.volume_id),
        },
        "target": run.target.model_dump(mode="json", exclude_defaults=True),
    }
    if run.document.metrics:
        detail["metrics"] = {
            name: spec.model_dump(mode="json") for name, spec in run.document.metrics.items()
        }
    return detail
