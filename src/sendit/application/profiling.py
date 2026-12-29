"""Attribute measured machine time to workflow stages, without reading scores."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from ..domain.jobs import JobKind
from ..domain.ledger import Entry, EntryType
from ..domain.primitives import canonical_digest
from .state import RunState
from .timing import details, number, transfer

ATTEMPTS = (
    EntryType.ATTEMPT_STARTED,
    EntryType.ATTEMPT_FAILED,
    EntryType.RANK_DONE,
    EntryType.JOB_DONE,
    EntryType.JOB_FAILED,
    EntryType.JOB_CANCELLED,
)
PHASES = (
    "provisioning",
    "installation",
    "training",
    "evaluation",
    "artifact_transfer",
    "verification",
    "analysis",
    "review",
    "bookkeeping",
    "warmup",
    "encoding",
    "finalization",
    "wait",
    "overlap",
    "unclassified",
)
Span = tuple[float, float, str]


def empty_phases() -> dict[str, dict[str, float]]:
    """Missing measurements have a zero sample count."""
    return {p: {"seconds": 0.0, "usd": 0.0, "samples": 0} for p in PHASES}


def _spans(
    run: RunState, entries: Iterable[Entry], end: float, reports: list[dict[str, Any]]
) -> dict[str, list[Span]]:
    opened: dict[str, tuple[float, list[str], str]] = {}
    spans: dict[str, list[Span]] = defaultdict(list)
    ranks: dict[tuple[str, int], dict[str, Any]] = {}

    def close(job: str, when: float, data: dict[str, Any], outcome: str) -> None:
        if job not in opened:
            return
        start, machines, phase = opened.pop(job)
        duration = max(0.0, when - start)
        for rank, machine in enumerate(machines):
            usage = ranks.pop((job, rank), None) or (data.get("usage") if rank == 0 else None) or {}
            segments, info = details(usage, duration)
            transfers = [
                clean
                for row in data.get("transfers", [])
                if row.get("node") == machine and (clean := transfer(row))
            ]
            reports.append(
                dict(
                    job_id=job,
                    attempt=data.get("attempt"),
                    machine=machine,
                    dispatch_seconds=start - run.nodes[machine].requested_at,
                    node_rank=rank,
                    outcome=outcome,
                    coordinator_seconds=duration,
                    transfers=transfers,
                    **info,
                )
            )
            if any(r["rank"] >= -1 for r in info.get("intervals", [])):
                # Durations share a worker clock. Anchor offsets to dispatch ONLY for
                # allocating concurrent attempts. Expose the signed clock gap separately.
                for lo, hi, label in segments:
                    if lo < duration:
                        spans[machine].append((start + lo, min(start + hi, when), label))
                if info["worker_seconds"] < duration:
                    spans[machine].append((start + info["worker_seconds"], when, "unclassified"))
            else:
                # Preserve existing inference for old agents and uninstrumented stages.
                artifact = number(usage.get("artifact_seconds")) or 0.0
                elapsed = min(artifact, duration) if rank == 0 else 0.0
                spans[machine].append((start, when - elapsed, phase))
                if elapsed:
                    spans[machine].append((when - elapsed, when, "artifact_transfer"))

    for entry in entries:
        key = entry.data["job_id"]
        if entry.type is EntryType.RANK_DONE:
            ranks[(key, entry.data["rank"])] = entry.data["event"].get("usage") or {}
            continue
        close(key, entry.time, entry.data, entry.type.value)
        if entry.type is EntryType.ATTEMPT_STARTED and key in run.jobs:
            job = run.jobs[key].job
            scoring = job.kind is JobKind.SCORE or job.stage.lower().split("_")[0] in {
                "eval",
                "evaluate",
                "evaluation",
                "score",
                "validate",
                "test",
                "validation",
            }
            nodes = [p["node"] for p in entry.data["places"]]
            opened[key] = entry.time, nodes, "evaluation" if scoring else "training"
    for key in list(opened):
        close(key, end, {}, "active")
    return spans


def split_time(start: float, end: float, spans: list[Span]) -> dict[str, float]:
    """Split each occupied machine-second evenly among its concurrent attempts."""
    points = []
    for begin, finish, label in spans:
        lo, hi = max(start, begin), min(end, finish)
        if hi > lo:
            points.extend([(lo, label, 1), (hi, label, -1)])
    seconds: dict[str, float] = defaultdict(float)
    active: Counter[str] = Counter()
    last = start
    for when, label, change in [*sorted(points), (end, "", 0)]:
        if when > last:
            if count := active.total():
                for phase, n in active.items():
                    if n:
                        seconds[phase] += (when - last) * n / count
            else:
                seconds["unclassified"] += when - last
        active[label] += change
        last = when
    return dict(seconds)


def _first_training(reports: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Anchor worker offsets to the first dispatch on each lease, never a later retry."""
    first: dict[str, dict[str, Any]] = {}
    for report in reports:
        name = report["machine"]
        if name not in first or report["dispatch_seconds"] < first[name]["dispatch_seconds"]:
            first[name] = report
    observed = {}
    for name, report in first.items():
        intervals = report.get("intervals", [])
        start = min((s["start"] for s in intervals if s["name"] == "training"), default=None)
        dispatch = report["dispatch_seconds"]
        if (
            start is None
            or report.get("incomplete")
            or dispatch < 0
            or start > report["coordinator_seconds"]
        ):
            continue
        # Concurrent ranks can warm up together. Count their union before training once.
        warmup = [(s["start"], s["end"], "warmup") for s in intervals if s["name"] == "warmup"]
        observed[name] = {
            "request_to_dispatch_seconds": dispatch,
            "dispatch_to_training_seconds": start,
            "warmup_seconds": split_time(0, start, warmup).get("warmup"),
            "first_training_seconds": dispatch + start,
            "clock_gap_seconds": report["clock_gap_seconds"],
        }
    return observed


def profile_run(
    run: RunState, entries: Iterable[Entry], now: float, *, hidden: bool = False
) -> dict[str, Any]:
    """Reconstruct attempt windows from ledger facts, including retries and replacements."""
    end = run.finished_at if run.finished_at is not None else now
    reports: list[dict[str, Any]] = []
    attempts = _spans(run, entries, end, reports)
    if hidden:
        for report in reports:
            report.pop("intervals", None)
    starts = _first_training(reports)
    phases = empty_phases()
    startup = []
    env = run.document.environment
    lock = run.submission.environment
    cache = run.target.cache
    volume_key = canonical_digest(cache.volume_id) if cache and cache.volume_id else None
    for node in run.nodes.values():
        stop = node.released_at if node.released_at is not None else now
        cursor = node.requested_at
        spans = attempts.get(node.name, [])
        if node.boot_seconds is not None and node.prepare_seconds is not None:
            boot, prep = node.boot_seconds, node.prepare_seconds
            spans.extend(
                [
                    (cursor, cursor + boot, "provisioning"),
                    (cursor + boot, cursor + boot + prep, "installation"),
                ]
            )
            if not node.local and lock and lock.lock_sha256:
                startup.append(
                    {
                        "machine": node.name,
                        "backend": run.target.backend,
                        "region": getattr(run.target, "region", None),
                        "purpose": getattr(run.submission, "purpose", None),
                        "build_key": getattr(lock, "key", None),
                        **starts.get(node.name, {}),
                        "gpu": node.shape.gpu_model if node.shape else None,
                        "gpus": node.gpus,
                        "lock": lock.lock_sha256,
                        "python": env.python,
                        "base": env.image,
                        "baked": bool(env.baked_image),
                        "volume": volume_key is not None,
                        "volume_key": volume_key,
                        "python_configured": env.python,
                        "chosen_digest": env.baked_image,
                        "runtime": node.runtime,
                        "source": node.runtime.get("source", "unknown"),
                        "verified_hit": (
                            node.runtime.get("source") in ("cached", "baked")
                            and node.runtime.get("lock_sha256") == lock.lock_sha256
                            and node.runtime.get("python") == env.python
                        )
                        if node.runtime.get("source", "unknown") != "unknown"
                        else None,
                        "fallback": node.runtime.get("fallback"),
                        "setup_seconds": node.runtime.get("setup_seconds"),
                        "boot_seconds": boot,
                        "prepare_seconds": prep,
                        "pull_seconds": None,
                        "seconds": boot + prep,
                        "usd": (boot + prep) * node.hourly_usd / 3600,
                    }
                )
        for phase, elapsed in split_time(cursor, stop, spans).items():
            row = phases[phase]
            row["seconds"] += elapsed
            row["usd"] += elapsed * node.hourly_usd / 3600
            row["samples"] += 1
    return {
        "run": run.id,
        "study": run.document.study.name,
        "outcome": run.outcome or "active",
        "wall_seconds": max(0.0, end - run.submitted_at),
        "spent_usd": run.spent(now),
        "phases": phases,
        "startup": startup,
        "timing_version": 1,
        "queue_seconds": (
            max(0.0, min(n.requested_at for n in run.nodes.values()) - run.submitted_at)
            if run.nodes
            else None
        ),
        "machine_seconds": sum(p["seconds"] for p in phases.values()),
        "workers": {n.name: n.runtime for n in run.nodes.values()},
        "attempts": reports,
        "reused_jobs": sum(bool(getattr(state, "reused", False)) for state in run.jobs.values()),
        "instrumented_attempts": sum(bool(a.get("timing_version")) for a in reports),
        "counters_hidden": hidden,
    }
