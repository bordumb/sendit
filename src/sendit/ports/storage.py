"""Outbound port for coordinator-owned, write-once artifact and sidecar persistence."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol

from ..domain import Artifact, CommittedResult, ExecutionPlan, Job

__all__ = ["ArtifactStorePort", "ArtifactStoreSessionPort"]


class ArtifactStoreSessionPort(Protocol):
    """Locked, plan-bound session for restoring and committing immutable job results."""

    @property
    def root(self) -> Path:
        """Return filesystem root directory of this execution store."""
        ...

    def restore(self, job: Job) -> CommittedResult | None:
        """Restore a previously committed result if its checksum and parent lineage match.

        Args:
            job: Job to look up in the write-once store.

        Returns:
            Verified `CommittedResult` if already committed, else `None`.
        """
        ...

    def commit(
        self,
        job: Job,
        artifact: Artifact,
        *,
        sidecar_sources: Mapping[str, Path] | None = None,
    ) -> CommittedResult:
        """Atomically persist `artifact` and any declared sidecar bundles once.

        Args:
            job: Completed job specification.
            artifact: Validated primary output artifact.
            sidecar_sources: Mapping from sidecar name to staged local path.

        Returns:
            Durable `CommittedResult` including sidecar SHA-256 receipts.
        """
        ...

    def sidecar_destination(self, job_key: str, sidecar_name: str) -> Path:
        """Return durable local path where a committed sidecar bundle resides.

        Args:
            job_key: Producer job key.
            sidecar_name: Declared sidecar output name.

        Returns:
            Filesystem path of the committed sidecar directory or file.
        """
        ...


class ArtifactStorePort(Protocol):
    """Port opening an exclusive, plan-verified artifact store session."""

    def open_session(
        self, directory: Path, plan: ExecutionPlan
    ) -> AbstractContextManager[ArtifactStoreSessionPort]:
        """Acquire exclusive lock on `directory`, bind `plan`, and yield a store session.

        Args:
            directory: Store directory for `plan.json`, commits, and sidecar bundles.
            plan: Validated `ExecutionPlan` whose digest anchors all commits.

        Returns:
            Context manager yielding an `ArtifactStoreSessionPort`.
        """
        ...
