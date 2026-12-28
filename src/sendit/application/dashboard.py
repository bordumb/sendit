"""Scaled read-only workspace views for the localhost dashboard (`overview`, `job_detail`, `machines`, log slicing)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..domain.primitives import plain
from .state import JobState, JobStatus, NodeStatus, RunState
from .views import (
    job_view,
    node_view,
    run_summary,
    scores_hidden,
    visible_live,
    visible_text,
)

_STATUS_PRIORITY = {
    JobStatus.RUNNING.value: 0,
    JobStatus.FAILED.value: 1,
    JobStatus.MISSING.value: 2,
    JobStatus.WAITING.value: 3,
    JobStatus.DONE.value: 4,
    JobStatus.CANCELLED.value: 5,
}


def _job_alerts(run: RunState, state: JobState, item: dict[str, Any]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    base = {
        "run": run.id,
        "study": run.document.study.name,
        "job": state.job.key,
        "stage": state.job.stage,
        "status": state.status.value,
    }
    if state.status is JobStatus.FAILED:
        msg = (item.get("failure") or {}).get("message") or "job failed"
        alerts.append({**base, "kind": "failed", "message": str(msg).splitlines()[0][:140]})
    if logged := item.get("non_finite_logged"):
        detail = ", ".join(f"{k}×{n}" for k, n in sorted(logged.items())[:3])
        alerts.append({**base, "kind": "nan", "message": f"Non-finite metrics: {detail}"})
    elif bad := item.get("non_finite"):
        detail = ", ".join(f"{k}={v}" for k, v in sorted(bad.items())[:3])
        alerts.append({**base, "kind": "nan", "message": f"Non-finite output: {detail}"})
    live = item.get("live") or {}
    if stalled := live.get("stalled_seconds"):
        alerts.append(
            {**base, "kind": "stalled", "message": f"No step progress for {float(stalled):.0f}s"}
        )
    for metric_name, warn_info in (live.get("warnings") or {}).items():
        alerts.append(
            {
                **base,
                "kind": "warning",
                "message": (
                    f"{metric_name}={warn_info.get('value')} "
                    f"({warn_info.get('kind')} {warn_info.get('limit')})"
                ),
            }
        )
    return alerts


def build_overview(
    runs: Sequence[RunState],
    note_for: Callable[[str], str],
    now: float,
    *,
    status: str | None = None,
    stage: str | None = None,
    study: str | None = None,
    q: str | None = None,
    alerts_only: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Assemble lightweight cross-run dashboard KPIs, active runs, alerts, and paginated jobs."""
    ordered_runs = list(reversed(runs))
    active_runs: list[dict[str, Any]] = []
    recent_runs: list[dict[str, Any]] = []
    all_alerts: list[dict[str, Any]] = []
    all_jobs: list[dict[str, Any]] = []
    active_machines: list[dict[str, Any]] = []

    running_jobs = 0
    waiting_jobs = 0
    failed_jobs = 0
    done_jobs = 0
    burn_rate = 0.0
    active_gpus = 0
    gpu_utils: list[float] = []

    q_lower = (q or "").strip().lower()
    status_filter = (status or "").strip().lower()
    stage_filter = (stage or "").strip().lower()
    study_filter = (study or "").strip().lower()

    for run in ordered_runs:
        summary = run_summary(run, now, note_for(run.id))
        if len(recent_runs) < 10:
            recent_runs.append(summary)
        if run.active:
            active_runs.append(summary)
        for node in run.nodes.values():
            if node.status in (NodeStatus.REQUESTED, NodeStatus.READY):
                burn_rate += float(node.hourly_usd)
                active_gpus += int(node.gpus)
                if isinstance(node.live.get("gpu_percent"), int | float):
                    gpu_utils.append(float(node.live["gpu_percent"]))
                active_machines.append(
                    {
                        "run": run.id,
                        "study": run.document.study.name,
                        **node_view(node),
                    }
                )
        for state in run.jobs.values():
            if state.status is JobStatus.RUNNING:
                running_jobs += 1
            elif state.status is JobStatus.WAITING:
                waiting_jobs += 1
            elif state.status is JobStatus.FAILED:
                failed_jobs += 1
            elif state.status is JobStatus.DONE:
                done_jobs += 1
            item = job_view(run, state, now)
            alerts = _job_alerts(run, state, item)
            all_alerts.extend(alerts)
            row: dict[str, Any] = {
                "run": run.id,
                "study": run.document.study.name,
                "mode": run.mode.value,
                "run_active": run.active,
                "scores_hidden": scores_hidden(run),
                "has_alert": bool(alerts),
                "alert_kinds": [a["kind"] for a in alerts],
                **item,
            }
            if status_filter and row["status"] != status_filter:
                continue
            if stage_filter and row["stage"].lower() != stage_filter:
                continue
            if study_filter and row["study"].lower() != study_filter:
                continue
            if alerts_only and not alerts:
                continue
            if q_lower and not (
                q_lower in row["key"].lower()
                or q_lower in row["study"].lower()
                or q_lower in row["run"].lower()
                or q_lower in (row.get("arm") or "").lower()
                or q_lower in row["stage"].lower()
            ):
                continue
            all_jobs.append(row)

    all_jobs.sort(
        key=lambda row: (
            _STATUS_PRIORITY.get(row["status"], 9),
            -(row.get("started_at") or row.get("ended_at") or 0.0),
            row["key"],
        )
    )
    safe_limit = max(1, min(int(limit), 200))
    safe_offset = max(0, int(offset))
    page_items = all_jobs[safe_offset : safe_offset + safe_limit]

    return {
        "now": now,
        "kpis": {
            "active_runs": len(active_runs),
            "total_runs": len(ordered_runs),
            "running_jobs": running_jobs,
            "waiting_jobs": waiting_jobs,
            "failed_jobs": failed_jobs,
            "done_jobs": done_jobs,
            "burn_rate_usd_hr": round(burn_rate, 4),
            "active_gpus": active_gpus,
            "avg_gpu_percent": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
            "alerts_count": len(all_alerts),
        },
        "active_runs": active_runs,
        "recent_runs": recent_runs,
        "machines": active_machines,
        "alerts": all_alerts[:100],
        "jobs": {
            "total": len(all_jobs),
            "limit": safe_limit,
            "offset": safe_offset,
            "items": page_items,
        },
    }


def build_machines(
    runs: Sequence[RunState],
    now: float,
    *,
    active_only: bool = False,
    no_stock: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Return paginated fleet history and cost-efficiency totals across runs."""
    items: list[dict[str, Any]] = []
    active_count = 0
    total_spent = 0.0
    burn_rate = 0.0
    startup_waste = 0.0
    total_gpus = 0
    gpu_utils: list[float] = []

    for run in reversed(runs):
        for node in run.nodes.values():
            end = now if node.released_at is None else node.released_at
            duration_s = max(0.0, end - node.requested_at)
            cost_usd = 0.0 if node.no_stock else (duration_s / 3600.0) * float(node.hourly_usd)
            boot_s = float(node.boot_seconds or 0.0)
            prep_s = float(node.prepare_seconds or 0.0)
            startup_s = boot_s + prep_s
            startup_usd = (startup_s / 3600.0) * float(node.hourly_usd) if not node.no_stock else 0.0
            total_spent += cost_usd
            startup_waste += startup_usd
            is_active = node.status in (NodeStatus.REQUESTED, NodeStatus.READY)
            if is_active:
                active_count += 1
                burn_rate += float(node.hourly_usd)
                total_gpus += int(node.gpus)
                if isinstance(node.live.get("gpu_percent"), int | float):
                    gpu_utils.append(float(node.live["gpu_percent"]))
            if active_only and not is_active:
                continue
            if no_stock and not node.no_stock:
                continue
            items.append(
                {
                    "run": run.id,
                    "study": run.document.study.name,
                    "backend": run.target.backend,
                    "duration_seconds": round(duration_s, 1),
                    "spent_usd": round(cost_usd, 4),
                    "startup_usd": round(startup_usd, 4),
                    **node_view(node),
                }
            )

    items.sort(
        key=lambda row: (
            0 if row["status"] in ("ready", "requested") else 1,
            -(row.get("requested_at") or 0.0),
        )
    )
    safe_limit = max(1, min(int(limit), 200))
    safe_offset = max(0, int(offset))
    return {
        "summary": {
            "active_count": active_count,
            "total_count": len(items),
            "total_spent_usd": round(total_spent, 4),
            "burn_rate_usd_hr": round(burn_rate, 4),
            "startup_waste_usd": round(startup_waste, 4),
            "active_gpus": total_gpus,
            "avg_gpu_percent": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
        },
        "total": len(items),
        "limit": safe_limit,
        "offset": safe_offset,
        "items": items[safe_offset : safe_offset + safe_limit],
    }


def build_job_detail(
    run: RunState,
    state: JobState,
    now: float,
    note: str,
    *,
    series: list[dict[str, Any]],
    files: list[dict[str, Any]],
    files_hidden: bool,
) -> dict[str, Any]:
    """Assemble the dedicated full-page inspector payload for one job."""
    base = job_view(run, state, now)
    job = state.job
    stage = next((s for s in run.document.stages if s.name == job.stage), None)
    parents: list[dict[str, Any]] = []
    for ref in job.parents:
        parent_state = run.jobs.get(ref.job_id)
        if parent_state is not None:
            parents.append(
                {
                    "key": parent_state.job.key,
                    "id": parent_state.job.id,
                    "stage": parent_state.job.stage,
                    "arm": parent_state.job.arm,
                    "status": parent_state.status.value,
                    "output": ", ".join(ref.outputs),
                }
            )
    children: list[dict[str, Any]] = []
    for other in run.jobs.values():
        if any(ref.job_id == job.id for ref in other.job.parents):
            children.append(
                {
                    "key": other.job.key,
                    "id": other.job.id,
                    "stage": other.job.stage,
                    "arm": other.job.arm,
                    "status": other.status.value,
                }
            )
    node_name = (
        state.places[0].node
        if state.places
        else ((state.result or {}).get("nodes") or [None])[0]
    )
    node_info = run.nodes.get(node_name) if node_name else None
    checkpoints = [
        {
            "step": ck.get("step"),
            "phase": ck.get("phase") or "",
            "attempt": ck.get("attempt"),
        }
        for ck in state.checkpoints
    ]
    return {
        "run": run_summary(run, now, note),
        "job": {
            **base,
            "task": job.task,
            "kind": job.kind.value,
            "timeout": stage.timeout if stage is not None else None,
            "params": plain(job.params),
            "axes": plain(job.axes),
            "datasets": [
                {
                    "name": d.name,
                    "part": d.part.value,
                    "sha256": d.sha256,
                    "sealed": d.sealed,
                }
                for d in job.datasets
            ],
            "checkpoints": checkpoints,
            "has_metrics_log": bool(state.metrics_log),
            "events": visible_live(run, state, now).get("events", []),
        },
        "parents": parents,
        "children": children,
        "node": node_view(node_info) if node_info is not None else None,
        "specs": {k: v.model_dump(mode="json") for k, v in run.document.metrics.items()},
        "series": series,
        "files": files,
        "files_hidden": files_hidden,
    }


def slice_logs(
    rows: Sequence[tuple[int, str, int, str]],
    run: RunState,
    keys: Mapping[str, JobState],
    *,
    tail: int | None = None,
    offset: int | None = None,
    max_bytes: int = 262_144,
) -> dict[str, Any]:
    """Slice visible log text into a bounded line page (`tail` or `offset` + `max_bytes`)."""
    flat: list[dict[str, Any]] = []
    for _, job_id, attempt, raw_text in rows:
        safe = visible_text(run, keys.get(job_id), raw_text)
        job_key = keys[job_id].job.key if job_id in keys else job_id[:12]
        for line_text in safe.splitlines():
            flat.append({"job": job_key, "attempt": attempt, "text": line_text})

    total = len(flat)
    page_size = max(1, min(int(tail or 500), 5000))
    if offset is not None:
        start = max(0, min(int(offset), total))
        end = min(total, start + page_size)
    else:
        end = total
        start = max(0, total - page_size)

    chosen = flat[start:end]
    budget = max(1024, int(max_bytes))
    kept: list[dict[str, Any]] = []
    used = 0
    truncated = False
    # When reading from the tail, prefer keeping the newest lines within max_bytes.
    iterate = reversed(list(enumerate(chosen, start=start + 1))) if offset is None else enumerate(chosen, start=start + 1)
    for line_no, item in iterate:
        size = len(item["text"].encode("utf-8", errors="replace")) + 1
        if used + size > budget and kept:
            truncated = True
            break
        used += size
        kept.append({"line": line_no, **item})
    if offset is None:
        kept.reverse()
    actual_start = (kept[0]["line"] - 1) if kept else start
    actual_end = kept[-1]["line"] if kept else end
    return {
        "total_lines": total,
        "start_line": actual_start,
        "end_line": actual_end,
        "has_older": actual_start > 0,
        "has_newer": actual_end < total,
        "truncated_bytes": truncated,
        "log_lines": kept,
    }
