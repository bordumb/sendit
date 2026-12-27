"""A study's whole history, rebuilt from the ledger and nothing else."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..domain.jobs import Job
from ..domain.ledger import Actor, Entry, EntryType
from ..domain.primitives import tuples
from ..domain.study import Mode
from .compiler import DataPieces
from .plans import FrozenPlan
from .state import JobState, JobStatus, RunState

SMALL_PURPOSES = ("smoke", "check", "audit")
_NOT_THE_EXPERIMENT = ("node_lost", "node_fault", "transfer", "preflight")


@dataclass
class PlanState:
    """A plan and what happened to it."""

    plan: FrozenPlan
    drafted_at: float
    frozen_at: float | None = None
    frozen_seq: int = 0
    approved_by: Actor | None = None
    anchors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def id(self) -> str:
        """The plan's short name."""
        return self.plan.id


@dataclass(frozen=True)
class Read:
    """One job that was given sealed data."""

    dataset: str
    sha256: str
    run: str
    plan: str
    job_id: str
    time: float
    seq: int
    actor: Actor


@dataclass
class Sealed:
    """A sealed dataset."""

    name: str
    pieces: dict[str, tuple[str, int]]
    time: float
    actor: Actor
    overlap: dict[str, Any] = field(default_factory=dict)
    unsealed_at: float | None = None
    unseal_reason: str = ""

    def as_pieces(self) -> DataPieces:
        """Return the hashes the compiler needs."""
        return DataPieces(**tuples(self.pieces), sealed=True)


@dataclass
class History:
    """Runs, plans, sealed data and replies of one study."""

    study: str
    runs: dict[str, RunState] = field(default_factory=dict)
    run_seqs: dict[str, int] = field(default_factory=dict)
    plans: dict[str, PlanState] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    sealed: dict[str, Sealed] = field(default_factory=dict)
    unsealed: set[str] = field(default_factory=set)
    reads: list[Read] = field(default_factory=list)
    elsewhere: list[Read] = field(default_factory=list)
    replies: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    refused: list[dict[str, Any]] = field(default_factory=list)
    deleted: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_seq: int = 0
    last_time: float = 0.0

    @classmethod
    def read(cls, study: str, entries: Iterable[Entry]) -> History:
        """Fold ledger entries. Entries of other studies only matter for shared test data."""
        found = cls(study)
        actors: dict[str, tuple[Actor, str]] = {}
        for entry in entries:
            if entry.type is EntryType.RUN_SUBMITTED:
                actors[entry.run] = (entry.actor, entry.data["submission"].get("frozen") or "")
            if entry.type is EntryType.DATA_READ and "datasets" in entry.data:
                actor, plan = actors.get(entry.run, (entry.actor, ""))
                into = found.reads if entry.study == study else found.elsewhere
                into += [
                    Read(
                        item["name"],
                        item["sha256"],
                        entry.run,
                        plan or entry.run,
                        entry.data["job_id"],
                        entry.time,
                        entry.seq,
                        actor,
                    )
                    for item in entry.data["datasets"]
                    if item["sealed"]
                ]
            if entry.study == study:
                found._apply(entry)
                found.last_seq, found.last_time = entry.seq, entry.time
        return found

    def _apply(self, entry: Entry) -> None:
        data = entry.data
        match entry.type:
            case EntryType.RUN_SUBMITTED:
                self.runs[entry.run] = RunState.begin(entry)
                self.run_seqs[entry.run] = entry.seq
            case EntryType.PLAN_DRAFTED:
                plan = FrozenPlan.model_validate(tuples(data["plan"]))
                self.plans.setdefault(plan.id, PlanState(plan, entry.time))
            case EntryType.PLAN_FROZEN | EntryType.PLAN_AMENDED:
                state = self.plans[data["plan"]]
                state.frozen_at, state.frozen_seq = entry.time, entry.seq
                state.approved_by = entry.actor
                self.order.append(state.id)
            case EntryType.PLAN_ANCHORED:
                self.plans[data["plan"]].anchors.append({**data, "time": entry.time})
            case EntryType.DATA_SEALED:
                self.sealed[data["name"]] = Sealed(
                    data["name"],
                    {k: (v[0], v[1]) for k, v in data["pieces"].items()},
                    entry.time,
                    entry.actor,
                    data.get("overlap", {}),
                )
            case EntryType.DATA_UNSEALED:
                item = self.sealed[data["name"]]
                item.unsealed_at, item.unseal_reason = entry.time, data["reason"]
                self.unsealed |= {sha256 for sha256, _ in item.pieces.values()}
            case EntryType.LABEL_REPLY:
                key = f"{data['plan']}/{data['label']}"
                reply = {"text": data["text"], "by": entry.actor.name, "time": entry.time}
                self.replies.setdefault(key, []).append(reply)
            case EntryType.REFUSED:
                self.refused.append({**data, "by": entry.actor.model_dump(), "time": entry.time})
            case EntryType.FILES_DELETED:
                self.deleted[entry.run] = {**data, "time": entry.time}
            case _ if entry.run in self.runs:
                self.runs[entry.run].apply(entry)

    # Plans

    @property
    def current(self) -> PlanState | None:
        """The plan in force."""
        return self.plans[self.order[-1]] if self.order else None

    def chain(self, plan: PlanState) -> list[PlanState]:
        """Return a plan's versions, oldest first."""
        found = [plan]
        while (earlier := found[0].plan.amends) in self.plans:
            found.insert(0, self.plans[earlier])
        return found

    def same_tests(self, plan: PlanState) -> list[PlanState]:
        """Return the versions of a plan whose jobs and claims are the same as this one's."""
        return [item for item in self.chain(plan) if item.plan.same_test(plan.plan)]

    def confirm_runs(self, plan: PlanState, purpose: str = "run") -> list[RunState]:
        """Return the runs that carried out a plan or a version with the same test."""
        return [r for item in self.same_tests(plan) for r in self.plan_runs(item.id, purpose)]

    def plan_runs(self, plan_id: str, purpose: str = "run") -> list[RunState]:
        """Return the runs that carried out a plan."""
        return [
            run
            for run in self.runs.values()
            if run.submission.frozen == plan_id and run.submission.purpose == purpose
        ]

    def explored(self, before: int | None = None) -> list[RunState]:
        """Return explore runs, leaving out self-tests and code checks."""
        return [
            run
            for run in self.runs.values()
            if run.mode is Mode.EXPLORE
            and run.submission.purpose not in SMALL_PURPOSES
            and (before is None or self.run_seqs[run.id] < before)
        ]

    def seeds_used(self) -> set[int]:
        """Return every seed any run of this study has touched."""
        return {state.job.seed for run in self.runs.values() for state in run.jobs.values()}


def experiment_failed(state: JobState) -> bool:
    """Whether the experiment itself failed, and not a machine."""
    kind = (state.failure or {}).get("kind")
    return state.status is JobStatus.FAILED and kind not in _NOT_THE_EXPERIMENT


def settled(state: JobState) -> bool:
    """Whether this is a job's real outcome. Running it again cannot replace it."""
    return state.status is JobStatus.DONE or experiment_failed(state)


def outcomes(runs: Iterable[RunState], jobs: Iterable[Job] = ()) -> dict[str, JobState]:
    """Return each job's outcome over several runs. The first real outcome stands."""
    found = {job.id: JobState(job, JobStatus.MISSING) for job in jobs}
    for run in runs:
        for job_id, state in run.jobs.items():
            known = found.get(job_id)
            if known is None or not settled(known):
                found[job_id] = state
    return found
