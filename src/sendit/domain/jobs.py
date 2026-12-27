"""Jobs, their content-based identity, and plans that grow but never change."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter
from typing import Any, Self

from pydantic import Field, model_validator

from .primitives import (
    CallableRef,
    DomainModel,
    JsonValue,
    Name,
    ParamName,
    Scalar,
    Seconds,
    Sha256,
    canonical_digest,
)
from .study import Launcher, Mode, OutputSpec, Resources

ID_FORMAT = 1
MAX_KEY_LENGTH = 100


class JobKind(StrEnum):
    """Why a job exists."""

    EXPERIMENT = "experiment"
    SCORE = "score"
    REPEAT = "repeat"
    CHECK = "check"
    AUDIT = "audit"


class BlobKind(StrEnum):
    """Whether a stored output is one file or a folder manifest."""

    FILE = "file"
    TREE = "tree"


class BlobRef(DomainModel):
    """A stored file or folder, named by the hash of its bytes."""

    sha256: Sha256
    size: int = Field(ge=0)
    kind: BlobKind = Field(default=BlobKind.FILE, strict=False)


class DataPart(StrEnum):
    """Which part of a dataset a job may see."""

    WHOLE = "whole"
    INPUTS = "inputs"
    LABELS = "labels"


class DataRef(DomainModel):
    """A dataset delivered to one job."""

    name: Name
    alias: Name
    sha256: Sha256
    size: int = Field(default=0, ge=0)
    part: DataPart = Field(default=DataPart.WHOLE, strict=False)
    sealed: bool = False


class ParentRef(DomainModel):
    """A job that must finish first, and the files wanted from it."""

    job_id: Sha256
    key: str
    task: Name
    outputs: tuple[Name, ...] = ()


class Software(DomainModel):
    """Everything about code and environment that can change a result."""

    code: Sha256
    environment: Sha256
    env: dict[str, str] = Field(default_factory=dict)


def split_seed(seed: int) -> dict[str, int]:
    """Derive separate seeds for initialization, data order and data split."""

    def derive(purpose: str) -> int:
        digest = hashlib.sha256(f"{seed}:{purpose}".encode()).digest()
        return int.from_bytes(digest[:4], "big") >> 1

    return {name: derive(name) for name in ("init", "data_order", "split")}


class Job(DomainModel):
    """One unit of work. Its `id` covers everything that can change its result."""

    id: Sha256
    key: str = Field(min_length=1, max_length=120)
    kind: JobKind = Field(default=JobKind.EXPERIMENT, strict=False)
    stage: Name
    task: Name
    entrypoint: CallableRef
    seed: int
    axes: dict[ParamName, Scalar] = Field(default_factory=dict)
    params: dict[ParamName, JsonValue] = Field(default_factory=dict)
    arm: str | None = None
    parents: tuple[ParentRef, ...] = ()
    datasets: tuple[DataRef, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    software: Software
    resources: Resources = Resources()
    timeout: Seconds = 3600
    checkpoint_every: Seconds | None = None
    launcher: Launcher = Field(default=Launcher.NONE, strict=False)
    replicate: int = Field(default=0, ge=0)
    hardware: str | None = None

    def identity(self) -> str:
        """Compute the ID from the parts that can change a result."""
        world = self.resources.nodes * max(1, self.resources.gpus)
        return canonical_digest(
            {
                "format": ID_FORMAT,
                "entrypoint": self.entrypoint,
                "stage": self.stage,
                "task": self.task,
                "seed": self.seed,
                "axes": self.axes,
                "params": self.params,
                "software": self.software.model_dump(),
                "datasets": [(d.alias, d.sha256, d.part.value) for d in self.datasets],
                "parents": [(p.job_id, sorted(p.outputs)) for p in self.parents],
                "outputs": [(o.name, o.path) for o in self.outputs],
                "world": [self.launcher.value, self.resources.nodes, world] if world > 1 else [],
                "replicate": self.replicate,
                "hardware": self.hardware,
            }
        )

    @classmethod
    def create(cls, **fields: Any) -> Job:
        """Build a job and fill in its ID and a short, readable key."""
        draft = cls.model_validate({**fields, "id": "0" * 64, "key": "draft"})
        job_id = draft.identity()
        return draft.model_copy(update={"id": job_id, "key": shorten_key(fields["key"], job_id)})

    @model_validator(mode="after")
    def _check_parents(self) -> Self:
        ids = [parent.job_id for parent in self.parents]
        if len(set(ids)) != len(ids):
            raise ValueError(f"job {self.key} lists the same parent twice")
        return self


def shorten_key(key: str, job_id: str) -> str:
    """Keep a readable key within the length limit without losing uniqueness."""
    clean = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key.lower())
    if len(clean) <= MAX_KEY_LENGTH:
        return clean
    return f"{clean[: MAX_KEY_LENGTH - 9]}-{job_id[:8]}"


class Plan(DomainModel):
    """A checked set of jobs. New jobs may be added, and existing ones never change."""

    jobs: tuple[Job, ...] = Field(min_length=1)
    fixed: bool = False

    @model_validator(mode="after")
    def _check_graph(self) -> Self:
        by_id = {job.id: job for job in self.jobs}
        if len(by_id) != len(self.jobs):
            raise ValueError("two jobs in the plan are identical")
        if len({job.key for job in self.jobs}) != len(self.jobs):
            raise ValueError("two jobs in the plan share a key")
        for job in self.jobs:
            for parent in job.parents:
                source = by_id.get(parent.job_id)
                if source is None:
                    raise ValueError(f"job {job.key} needs {parent.key}, which is not in the plan")
                if missing := set(parent.outputs) - {out.name for out in source.outputs}:
                    raise ValueError(f"{parent.key} does not produce {sorted(missing)}")
        try:
            TopologicalSorter(
                {job.id: [parent.job_id for parent in job.parents] for job in self.jobs}
            ).prepare()
        except CycleError as exc:
            raise ValueError("jobs form a cycle") from exc
        return self

    @property
    def by_id(self) -> Mapping[str, Job]:
        """Jobs by ID."""
        return {job.id: job for job in self.jobs}

    def digest(self) -> str:
        """Return one hash naming exactly this set of jobs."""
        return canonical_digest(sorted(job.id for job in self.jobs))

    def extend(self, jobs: Iterable[Job]) -> Plan:
        """Return a plan with extra jobs, skipping ones already present.

        Raises:
            ValueError: If the plan is fixed.
        """
        known = self.by_id
        fresh = tuple(job for job in jobs if job.id not in known)
        if fresh and self.fixed:
            raise ValueError("this plan is fixed, so no jobs can be added")
        return Plan(jobs=(*self.jobs, *fresh), fixed=self.fixed)


class Commit(DomainModel):
    """The write-once record of one finished job."""

    job_id: Sha256
    job_key: str
    attempt: int = Field(ge=1)
    record: BlobRef
    outputs: dict[Name, BlobRef] = Field(default_factory=dict)
    parents: tuple[tuple[Sha256, Sha256], ...] = ()
    provenance: dict[str, Any] = Field(default_factory=dict)

    def digest(self) -> str:
        """Return a hash of the results, ignoring when and where they were made."""
        return canonical_digest(
            [
                self.job_id,
                self.record.sha256,
                {name: ref.sha256 for name, ref in self.outputs.items()},
                [list(pair) for pair in self.parents],
            ]
        )


__all__ = [
    "BlobKind",
    "BlobRef",
    "Commit",
    "DataPart",
    "DataRef",
    "Job",
    "JobKind",
    "Mode",
    "ParentRef",
    "Plan",
    "Software",
    "shorten_key",
    "split_seed",
]
