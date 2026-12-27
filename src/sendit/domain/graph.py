"""Immutable directed acyclic job graphs, typed artifact handoffs, and work units."""

from __future__ import annotations

from collections.abc import Sequence
from graphlib import CycleError, TopologicalSorter
from typing import Self

from pydantic import Field, model_validator

from .primitives import DomainModel, FormatTag, JobKey, Sha256, compute_sha256
from .staging import SidecarOutput, SidecarReceipt


class ArtifactRef(DomainModel):
    """Typed dependency edge requesting an upstream producer's committed artifact."""

    producer: JobKey
    format: FormatTag


class Artifact(DomainModel):
    """Immutable, content-addressed output bytes produced by a completed job."""

    producer: JobKey
    format: FormatTag
    data: bytes
    sha256: Sha256

    @model_validator(mode="after")
    def _verify_digest(self) -> Self:
        if compute_sha256(self.data) != self.sha256:
            raise ValueError(f"artifact sha256 mismatch for producer {self.producer}")
        return self

    @classmethod
    def from_bytes(cls, *, producer: JobKey, format: FormatTag, data: bytes) -> Artifact:
        """Construct an `Artifact` computing its canonical SHA-256 digest automatically.

        Args:
            producer: Key of the job that produced `data`.
            format: Versioned format tag matching the job's declared output format.
            data: Raw immutable payload bytes.

        Returns:
            Validated `Artifact` instance with verified `sha256`.
        """
        return cls(
            producer=producer,
            format=format,
            data=data,
            sha256=compute_sha256(data),
        )


class Job(DomainModel):
    """Immutable job specification supporting both data handoffs and wait-only barriers."""

    key: JobKey
    payload: bytes
    output: FormatTag
    inputs: tuple[ArtifactRef, ...] = ()
    after: tuple[JobKey, ...] = ()
    sidecars: tuple[SidecarOutput, ...] = ()

    @property
    def parents(self) -> tuple[str, ...]:
        """Return ordered union of wait-only barriers and data-delivering producers."""
        return self.after + tuple(item.producer for item in self.inputs)

    @model_validator(mode="after")
    def _validate_edges_and_sidecars(self) -> Self:
        if self.key in self.parents or len(self.parents) != len(set(self.parents)):
            raise ValueError(
                f"job {self.key}: dependencies must be distinct and exclude the job itself"
            )
        sidecar_names = [sc.name for sc in self.sidecars]
        sidecar_paths = [sc.relative_path for sc in self.sidecars]
        if len(set(sidecar_names)) != len(sidecar_names):
            raise ValueError(f"job {self.key}: duplicate sidecar output name")
        if len(set(sidecar_paths)) != len(sidecar_paths):
            raise ValueError(f"job {self.key}: duplicate sidecar relative path")
        return self


class ExecutionPlan(DomainModel):
    """Complete, cycle-checked job DAG verified before touching storage or cloud hosts."""

    revision: Sha256
    jobs: tuple[Job, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_topology(self) -> Self:
        formats = {job.key: job.output for job in self.jobs}
        if len(formats) != len(self.jobs):
            raise ValueError("duplicate job key in ExecutionPlan")
        for job in self.jobs:
            for parent_key in job.parents:
                if parent_key not in formats:
                    raise ValueError(f"missing dependency {parent_key} for job {job.key}")
            for need in job.inputs:
                if formats[need.producer] != need.format:
                    raise ValueError(
                        f"incompatible input format from {need.producer} for job {job.key}: "
                        f"expected {need.format}, producer emits {formats[need.producer]}"
                    )
        try:
            self.sorter().prepare()
        except CycleError as exc:
            raise ValueError("cyclic dependencies in ExecutionPlan") from exc
        return self

    def sorter(self) -> TopologicalSorter[str]:
        """Build a topological sorter preserving declaration order among ready jobs.

        Returns:
            Prepared-ready `TopologicalSorter` over all job keys.
        """
        graph: TopologicalSorter[str] = TopologicalSorter()
        for job in self.jobs:
            graph.add(job.key)
        for job in self.jobs:
            graph.add(job.key, *job.parents)
        return graph

    def digest(self) -> Sha256:
        """Compute canonical SHA-256 identity of the serialized plan.

        Returns:
            64-character SHA-256 digest binding stored commits to this exact plan.
        """
        return compute_sha256(self.model_dump_json().encode("utf-8"))

    @classmethod
    def fan_out(
        cls,
        *,
        revision: Sha256,
        jobs: Sequence[Job],
        reducer: Job | None = None,
    ) -> ExecutionPlan:
        """Construct a parallel fan-out plan with an optional barrier/handoff reducer.

        Args:
            revision: Deterministic SHA-256 digest of worker source code.
            jobs: Independent root jobs executed concurrently across slots.
            reducer: Optional downstream job collecting outputs from all `jobs`.

        Returns:
            Validated `ExecutionPlan`.
        """
        roots = tuple(jobs)
        if reducer is None:
            return cls(revision=revision, jobs=roots)
        expected_inputs = tuple(
            ArtifactRef(producer=root.key, format=root.output) for root in roots
        )
        wired_reducer = (
            reducer
            if reducer.inputs or reducer.after
            else reducer.model_copy(update={"inputs": expected_inputs})
        )
        return cls(revision=revision, jobs=(*roots, wired_reducer))

    @classmethod
    def staged_groups(
        cls,
        *,
        revision: Sha256,
        stages: Sequence[Sequence[Job]],
        handoff_inputs: bool = True,
    ) -> ExecutionPlan:
        """Construct a multi-wave DAG where each stage depends on the preceding wave.

        Models workflows like Phase-1 parallel discovery/tuning feeding Phase-2
        parallel evaluation tracks (T1, T2, T3) feeding a final seed/study merge.

        Args:
            revision: Deterministic SHA-256 digest of worker source code.
            stages: Ordered sequence of parallel job groups.
            handoff_inputs: When True, auto-wires each stage without explicit edges
                to receive artifacts from all jobs in the immediately preceding stage;
                when False, wires wait-only `after` barriers instead.

        Returns:
            Validated multi-stage `ExecutionPlan`.
        """
        if not stages or any(not group for group in stages):
            raise ValueError("stages must be non-empty and contain non-empty job groups")
        wired_all: list[Job] = []
        prev_group: tuple[Job, ...] = ()
        for group in stages:
            current_wired: list[Job] = []
            for job in group:
                if prev_group and not job.inputs and not job.after:
                    if handoff_inputs:
                        refs = tuple(
                            ArtifactRef(producer=p.key, format=p.output) for p in prev_group
                        )
                        job = job.model_copy(update={"inputs": refs})
                    else:
                        barriers = tuple(p.key for p in prev_group)
                        job = job.model_copy(update={"after": barriers})
                current_wired.append(job)
            prev_group = tuple(current_wired)
            wired_all.extend(current_wired)
        return cls(revision=revision, jobs=tuple(wired_all))


class WorkUnit(DomainModel):
    """Self-contained execution request delivered to one worker slot."""

    revision: Sha256
    job: Job
    inputs: tuple[Artifact, ...] = ()
    scratch_dir: str | None = None

    @model_validator(mode="after")
    def _verify_matching_inputs(self) -> Self:
        if len(self.inputs) != len(self.job.inputs):
            raise ValueError("input count does not match job.inputs declaration")
        for need, value in zip(self.job.inputs, self.inputs, strict=True):
            if (need.producer, need.format) != (value.producer, value.format):
                raise ValueError(
                    f"input mismatch for job {self.job.key}: expected "
                    f"({need.producer}, {need.format}), got ({value.producer}, {value.format})"
                )
        return self


class CommittedResult(DomainModel):
    """Durable, checksum-verified record stored by the coordinator for one completed job."""

    plan_digest: Sha256
    parent_digests: tuple[Sha256, ...]
    artifact: Artifact
    sidecars: tuple[SidecarReceipt, ...] = ()
