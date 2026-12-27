"""Turning a run's ledger entries into what a tracker wants."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..domain.ledger import Entry, EntryType
from ..domain.primitives import plain
from ..ports.trackers import Point, TrackedJob, TrackedRun
from .state import JobState, RunState, rebuild


def tracked(entries: Iterable[Entry]) -> TrackedRun:
    """Collect one run's jobs, settings and numbers.

    Raises:
        ValueError: If the entries hold no run, or its scores are still hidden.
    """
    entries = list(entries)
    if any(entry.data.get("hidden") for entry in entries):
        raise ValueError("this confirm run is still going, so its scores are hidden")
    runs = rebuild(entries)
    if not runs:
        raise ValueError("there is no such run")
    run = next(iter(runs.values()))
    points: dict[str, list[Point]] = {}
    attempts = {state.job.id: state.attempt for state in run.jobs.values()}
    for entry in entries:
        # Only the last attempt counts, or a restarted job would show its steps twice.
        if entry.type is EntryType.METRICS and entry.data["attempt"] == attempts.get(
            entry.data["job_id"]
        ):
            points.setdefault(entry.data["job_id"], []).extend(_points(entry))
    return TrackedRun(
        run=run.id,
        study=run.document.study.name,
        mode=run.mode.value,
        outcome=run.outcome or "running",
        jobs=tuple(_job(run, state, points.get(state.job.id, [])) for state in run.jobs.values()),
    )


def _points(entry: Entry) -> list[Point]:
    return [
        Point(int(p["step"]), float(p.get("time") or entry.time), p["values"])
        for p in entry.data["points"]
        if p.get("step") is not None
    ]


def _job(run: RunState, state: JobState, points: list[Point]) -> TrackedJob:
    job = state.job
    tags = {
        "sendit.run": run.id,
        "sendit.job": job.id,
        "sendit.mode": run.mode.value,
        "sendit.stage": job.stage,
        "sendit.code": job.software.code,
        "seed": str(job.seed),
        **({"arm": job.arm} if job.arm else {}),
    }
    if state.failure and state.failure.get("message"):
        tags["sendit.failure"] = str(state.failure["message"])[:500]
    params: Mapping[str, Any] = {**plain(job.axes), **plain(job.params), "seed": job.seed}
    return TrackedJob(
        id=job.id,
        key=job.key,
        status=state.status.value,
        params=params,
        values=(state.result or {}).get("values", {}),
        points=points,
        tags=tags,
        started=state.started_at,
        ended=state.ended_at,
    )
