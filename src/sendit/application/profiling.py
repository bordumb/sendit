"""Attribute measured machine time to workflow stages, without reading scores."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from ..domain.jobs import JobKind
from ..domain.ledger import Entry, EntryType
from .state import RunState

ATTEMPTS = (
    EntryType.ATTEMPT_STARTED,
    EntryType.ATTEMPT_FAILED,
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
    "unclassified",
)
Span = tuple[float, float, str]


def empty_phases() -> dict[str, dict[str, float]]:
    """Missing measurements have a zero sample count."""
    return {p: {"seconds": 0.0, "usd": 0.0, "samples": 0} for p in PHASES}


def _spans(run: RunState, entries: Iterable[Entry], end: float) -> dict[str, list[Span]]:
    opened: dict[str, tuple[float, list[str], str]] = {}
    spans: dict[str, list[Span]] = defaultdict(list)

    def close(job: str, when: float, artifact: float = 0.0) -> None:
        if job in opened:
            start, machines, phase = opened.pop(job)
            for rank, machine in enumerate(machines):
                # Only the lead rank publishes outputs. Clamp to the coordinator interval.
                transfer = min(max(0.0, artifact), max(0.0, when - start)) if rank == 0 else 0.0
                spans[machine].append((start, when - transfer, phase))
                if transfer:
                    spans[machine].append((when - transfer, when, "artifact_transfer"))

    for entry in entries:
        key = entry.data["job_id"]
        duration = (entry.data.get("usage") or {}).get("artifact_seconds")
        close(key, entry.time, duration if isinstance(duration, int | float) else 0.0)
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
        close(key, end)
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


def profile_run(run: RunState, entries: Iterable[Entry], now: float) -> dict[str, Any]:
    """Reconstruct attempt windows from ledger facts, including retries and replacements."""
    end = run.finished_at if run.finished_at is not None else now
    attempts = _spans(run, entries, end)
    phases = empty_phases()
    startup = []
    env = run.document.environment
    lock = run.submission.environment
    volume = bool(run.target.cache and run.target.cache.volume_id)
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
                        "backend": run.target.backend,
                        "gpu": node.shape.gpu_model if node.shape else None,
                        "gpus": node.gpus,
                        "lock": lock.lock_sha256,
                        "python": env.python,
                        "base": env.image,
                        "baked": bool(env.baked_image),
                        "volume": volume,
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
    }
