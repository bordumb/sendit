"""The state of a run, rebuilt from the ledger and nothing else."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..domain.budget import Billed, spent
from ..domain.jobs import BlobRef, Job
from ..domain.ledger import Entry, EntryType
from ..domain.placement import Assignment, NodeShape
from ..domain.primitives import tuples
from ..domain.study import Mode, StudyDocument
from ..domain.target import Target
from .live import is_non_finite_metric, update_live
from .submission import Submission


class JobStatus(StrEnum):
    """Where a job is. The last four are final."""

    WAITING = "waiting"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    MISSING = "missing"

    @property
    def final(self) -> bool:
        """Whether this run will not touch the job again."""
        return self not in (JobStatus.WAITING, JobStatus.RUNNING)


class NodeStatus(StrEnum):
    """Where a machine is. It costs money until released."""

    REQUESTED = "requested"
    READY = "ready"
    RETIRED = "retired"
    RELEASED = "released"


@dataclass
class JobState:
    """One job's history in this run."""

    job: Job
    status: JobStatus = JobStatus.WAITING
    attempt: int = 0
    retries_used: int = 0
    infra_restarts: int = 0
    exclusive: bool = False
    faulty: list[str] = field(default_factory=list)
    places: tuple[Assignment, ...] = ()
    shared: bool = False
    ranks_done: dict[int, dict[str, Any]] = field(default_factory=dict)
    checkpoint: dict[str, Any] | None = None
    checkpoint_attempt: int = 0
    checkpoint_phase: str = ""
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    resumed_from: int | None = None
    result: dict[str, Any] | None = None
    failure: dict[str, Any] | None = None
    reused: bool = False
    started_at: float | None = None
    ended_at: float | None = None
    non_finite_logged: dict[str, int] = field(default_factory=dict)
    non_finite_points: int = 0
    live: dict[str, Any] = field(default_factory=dict)
    metrics_log: dict[str, Any] | None = None


@dataclass
class NodeInfo:
    """One machine's history in this run."""

    name: str
    requested_at: float
    hourly_usd: float
    status: NodeStatus = NodeStatus.REQUESTED
    released_at: float | None = None
    shape: NodeShape | None = None
    strikes: int = 0
    reason: str = ""
    reference: str = ""
    hardware: dict[str, Any] = field(default_factory=dict)
    gpus: int = 0
    no_stock: bool = False
    local: bool = False
    boot_seconds: float | None = None
    prepare_seconds: float | None = None
    runtime: dict[str, Any] = field(default_factory=dict)
    connected_at: float | None = None
    ready_at: float | None = None
    live: dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        """Whether jobs may be sent here."""
        return self.status is NodeStatus.READY


@dataclass
class RunState:
    """Everything known about one run."""

    id: str
    submission: Submission
    submitted_at: float
    jobs: dict[str, JobState]
    nodes: dict[str, NodeInfo] = field(default_factory=dict)
    lease_ends: float | None = None
    warned: bool = False
    draining: str = ""
    cancelled: str = ""
    preflight_passed: int = 0
    preflight_failed: list[str] = field(default_factory=list)
    finished_at: float | None = None
    outcome: str = ""
    peeked: bool = False
    metric_marks: dict[str, int] = field(default_factory=dict)
    curves: dict[str, list[tuple[int, float]]] = field(default_factory=dict)

    @property
    def document(self) -> StudyDocument:
        """The study being run."""
        return self.submission.document

    @property
    def target(self) -> Target:
        """Where it runs."""
        return self.submission.target

    @property
    def mode(self) -> Mode:
        """How strict it is."""
        return self.submission.mode

    @property
    def active(self) -> bool:
        """Whether the coordinator still has work to do."""
        return self.finished_at is None

    @property
    def settled(self) -> bool:
        """Whether no job is waiting or running."""
        return all(job.status.final for job in self.jobs.values())

    def spent(self, now: float) -> float:
        """Return money spent so far, counting machines until release is confirmed."""
        return spent(
            (Billed(n.hourly_usd, n.requested_at, n.released_at) for n in self.nodes.values()), now
        )

    def live_nodes(self) -> list[NodeInfo]:
        """Machines that still cost money."""
        return [n for n in self.nodes.values() if n.status is not NodeStatus.RELEASED]

    def requested(self) -> int:
        """How much was really rented over the whole run, in the target's own unit."""
        return sum(
            self.target.weight(n.gpus)
            for n in self.nodes.values()
            if not n.no_stock and not n.local
        )

    @classmethod
    def begin(cls, entry: Entry) -> RunState:
        """Create a run from its first entry."""
        submission = Submission.model_validate(tuples(entry.data["submission"]))
        jobs = {job.id: JobState(job) for job in submission.plan.jobs}
        return cls(entry.run, submission, entry.time, jobs)

    def apply(self, entry: Entry) -> None:
        """Fold one more fact into the state."""
        handler = _HANDLERS.get(entry.type)
        if handler is not None:
            handler(self, entry, entry.data)


def _jobs_added(run: RunState, _: Entry, data: dict[str, Any]) -> None:
    for raw in data["jobs"]:
        job = Job.model_validate(tuples(raw))
        run.jobs.setdefault(job.id, JobState(job))


def _reused(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    job.status, job.reused, job.result, job.ended_at = JobStatus.DONE, True, data, entry.time


def _attempt_started(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    job.status = JobStatus.RUNNING
    job.attempt = data["attempt"]
    job.places = tuple(Assignment.model_validate(tuples(p)) for p in data["places"])
    job.shared = any(place.shared for place in job.places)
    job.ranks_done = {}
    job.started_at = entry.time
    job.resumed_from = data.get("resumed_from")
    job.non_finite_logged = {}
    job.non_finite_points = 0
    job.live = {}
    job.metrics_log = None


def _rank_done(run: RunState, _: Entry, data: dict[str, Any]) -> None:
    run.jobs[data["job_id"]].ranks_done[data["rank"]] = data


def _attempt_failed(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    job.status = JobStatus.WAITING
    job.failure = data
    job.ended_at = entry.time
    job.places = ()
    job.ranks_done = {}
    if data.get("metrics_log"):
        job.metrics_log = data["metrics_log"]
    if data["uses_retry"]:
        job.retries_used += 1
    if data["blames_machine"]:
        job.infra_restarts += 1
        for name in data["nodes"]:
            if data["kind"] == "node_fault":
                job.faulty.append(name)
                if name in run.nodes:
                    run.nodes[name].strikes += 1
    job.exclusive = job.exclusive or data["exclusive"]


def _checkpoint(run: RunState, _: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    job.checkpoint = data
    job.checkpoint_attempt = data["attempt"]
    job.checkpoint_phase = str(data.get("phase") or "")
    job.checkpoints.append(data)


def _job_done(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    job.status, job.result, job.ended_at = JobStatus.DONE, data, entry.time
    if data.get("metrics_log"):
        job.metrics_log = data["metrics_log"]
    for place in job.places:
        if place.node in run.nodes:
            run.nodes[place.node].strikes = 0
    job.places = ()


def _job_failed(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    job.status, job.failure, job.ended_at = JobStatus.FAILED, data, entry.time
    if data.get("metrics_log"):
        job.metrics_log = data["metrics_log"]
    job.places = ()


def _job_cancelled(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    job = run.jobs[data["job_id"]]
    missing = data.get("missing", False)
    job.status = JobStatus.MISSING if missing else JobStatus.CANCELLED
    job.failure, job.ended_at, job.places = data, entry.time, ()


def _node_requested(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    is_local = bool(data.get("local", False))
    for name in data["names"]:
        run.nodes[name] = NodeInfo(
            name, entry.time, data["hourly_usd"], gpus=data["gpus"], local=is_local
        )
    if not is_local and data.get("lease_ends") is not None:
        run.lease_ends = data["lease_ends"]


def _node_ready(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    node = run.nodes[data["name"]]
    node.status = NodeStatus.READY
    node.shape = NodeShape.model_validate(data["shape"])
    node.hourly_usd = data["hourly_usd"]
    node.reference = data["reference"]
    node.hardware = data["hardware"]
    node.boot_seconds = data.get("boot_seconds")
    node.prepare_seconds = data.get("prepare_seconds")
    node.runtime = data.get("runtime", {})
    node.ready_at = data.get("ready_at", entry.time)
    run.preflight_passed += 1


def _node_retired(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    node = run.nodes[data["name"]]
    if node.status is not NodeStatus.RELEASED:
        node.status = NodeStatus.RETIRED
    node.reason = data["reason"]
    if data.get("no_stock"):
        node.no_stock, node.hourly_usd = True, 0.0
    if entry.type is EntryType.NODE_REJECTED and data.get("preflight"):
        run.preflight_failed.append(data["reason"])


def _node_released(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    node = run.nodes[data["name"]]
    node.status, node.released_at = NodeStatus.RELEASED, entry.time


def _lease_renewed(run: RunState, _: Entry, data: dict[str, Any]) -> None:
    run.lease_ends = data["lease_ends"]


def _warned(run: RunState, _entry: Entry, _data: dict[str, Any]) -> None:
    run.warned = True


def _drain(run: RunState, _: Entry, data: dict[str, Any]) -> None:
    run.draining = data["reason"]


def _cancel(run: RunState, _: Entry, data: dict[str, Any]) -> None:
    if not data["jobs"]:
        run.cancelled = data["reason"]


def _finished(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    run.finished_at, run.outcome = entry.time, data["outcome"]


def _metrics(run: RunState, entry: Entry, data: dict[str, Any]) -> None:
    run.metric_marks[data["node"]] = data["event"]
    job = run.jobs.get(data["job_id"])
    points = data["points"]
    if job is not None:
        for point in points:
            values = point.get("values") or {}
            saw_non_finite = False
            for name, value in values.items():
                if is_non_finite_metric(value):
                    saw_non_finite = True
                    key = str(name)
                    job.non_finite_logged[key] = job.non_finite_logged.get(key, 0) + 1
            if saw_non_finite:
                job.non_finite_points += 1
        update_live(job.live, points, run.document.metrics, entry.time)
    search = run.document.search
    if search is None or search.watch is None or run.submission.purpose != "search":
        return
    for point in points:
        if point.get("step") is not None and search.watch in point.get("values", {}):
            value = point["values"][search.watch]
            if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
                line = run.curves.setdefault(data["job_id"], [])
                line.append((point["step"], float(value)))


def _peeked(run: RunState, _entry: Entry, _data: dict[str, Any]) -> None:
    run.peeked = True


_HANDLERS = {
    EntryType.JOBS_ADDED: _jobs_added,
    EntryType.JOB_REUSED: _reused,
    EntryType.ATTEMPT_STARTED: _attempt_started,
    EntryType.RANK_DONE: _rank_done,
    EntryType.ATTEMPT_FAILED: _attempt_failed,
    EntryType.CHECKPOINT: _checkpoint,
    EntryType.JOB_DONE: _job_done,
    EntryType.JOB_FAILED: _job_failed,
    EntryType.JOB_CANCELLED: _job_cancelled,
    EntryType.NODE_REQUESTED: _node_requested,
    EntryType.NODE_READY: _node_ready,
    EntryType.NODE_REJECTED: _node_retired,
    EntryType.NODE_QUARANTINED: _node_retired,
    EntryType.NODE_LOST: _node_retired,
    EntryType.NODE_RELEASED: _node_released,
    EntryType.LEASE_RENEWED: _lease_renewed,
    EntryType.BUDGET_WARNING: _warned,
    EntryType.BUDGET_DRAIN: _drain,
    EntryType.CANCEL_REQUESTED: _cancel,
    EntryType.RUN_FINISHED: _finished,
    EntryType.METRICS: _metrics,
    EntryType.PEEKED: _peeked,
}


def rebuild(entries: Iterable[Entry]) -> dict[str, RunState]:
    """Fold ledger entries into runs."""
    runs: dict[str, RunState] = {}
    for entry in entries:
        if entry.type is EntryType.RUN_SUBMITTED:
            runs[entry.run] = RunState.begin(entry)
        elif entry.run in runs:
            runs[entry.run].apply(entry)
    return runs


def blob(data: dict[str, Any]) -> BlobRef:
    """Read a blob reference, ignoring any links it carried."""
    return BlobRef(sha256=data["sha256"], size=data["size"], kind=data.get("kind", "file"))
