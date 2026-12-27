"""Air-gapped code archiving, SHA-256 dataset pinning, pre-flight gates, and sidecars."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from .primitives import (
    CommandVector,
    DomainModel,
    EnvMap,
    JobKey,
    PositiveSeconds,
    RelativePosixPath,
    RemotePosixPath,
    Sha256,
)


class CodeArchiveSpec(DomainModel):
    """Deterministic source tree specification for remote code staging."""

    root_dir: str = Field(min_length=1)
    include_paths: tuple[RelativePosixPath, ...] = Field(min_length=1)
    remote_extract_dir: RemotePosixPath = "/tmp/sendit_src"

    @model_validator(mode="after")
    def _unique_includes(self) -> Self:
        if len(set(self.include_paths)) != len(self.include_paths):
            raise ValueError("duplicate entries in CodeArchiveSpec.include_paths")
        return self


class PinnedDataset(DomainModel):
    """Read-only dataset file bound to a mandatory cryptographic SHA-256 digest."""

    name: JobKey
    local_path: str = Field(min_length=1)
    remote_path: RemotePosixPath
    sha256: Sha256


class PreflightGate(DomainModel):
    """Mandatory fast self-test command verified on each host prior to job dispatch."""

    command: CommandVector
    timeout_seconds: PositiveSeconds = 300


class SidecarOutput(DomainModel):
    """Large checkpoint or audit bundle produced inside a job's scratch directory."""

    name: JobKey
    relative_path: RelativePosixPath


class SidecarReceipt(DomainModel):
    """Verified digest and byte size of a retrieved sidecar bundle."""

    name: JobKey
    sha256: Sha256
    size_bytes: int = Field(ge=0)


class WorkspaceManifest(DomainModel):
    """Complete staging contract for workers, proving air-gap status by construction.

    When `datasets` is empty, `is_air_gapped` holds unconditionally—ensuring synthetic
    discovery workers never receive benchmark or evaluation corpora.
    """

    code: CodeArchiveSpec | None = None
    datasets: tuple[PinnedDataset, ...] = ()
    bootstrap_commands: tuple[CommandVector, ...] = ()
    preflight: PreflightGate | None = None
    env: EnvMap = EnvMap()

    @model_validator(mode="after")
    def _validate_distinct_datasets(self) -> Self:
        names = [ds.name for ds in self.datasets]
        if len(set(names)) != len(names):
            raise ValueError("duplicate dataset name in WorkspaceManifest")
        remote_targets = [ds.remote_path for ds in self.datasets]
        if len(set(remote_targets)) != len(remote_targets):
            raise ValueError("duplicate dataset remote_path in WorkspaceManifest")
        if self.code is not None and self.code.remote_extract_dir in remote_targets:
            raise ValueError("dataset remote_path collides with code remote_extract_dir")
        return self

    @property
    def is_air_gapped(self) -> bool:
        """Return True when zero external dataset files are staged onto workers."""
        return len(self.datasets) == 0
