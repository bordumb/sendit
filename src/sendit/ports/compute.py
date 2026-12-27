"""Outbound ports for ephemeral compute clusters, execution slots, and health probes."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Literal, Protocol

from ..domain import (
    CommandVector,
    DomainModel,
    LeaseReceipt,
    NodeRecord,
    NodeTopology,
    SlotCoordinate,
    TeardownReceipt,
    WorkspaceManifest,
    WorkUnit,
)

__all__ = [
    "EmitCallback",
    "ExecutionSlotPort",
    "FleetJournalPort",
    "FleetProviderPort",
    "ProviderHealth",
    "ProvisionedClusterPort",
    "SlotExecutionOutput",
    "WorkerHandler",
]

type EmitCallback = Callable[[bytes], None]
type WorkerHandler = Callable[[WorkUnit, EmitCallback], bytes]


class ProviderHealth(DomainModel):
    """Non-secret readiness report for one compute provider or local runtime."""

    provider: Literal["local", "fly", "runpod", "aws"]
    ready: bool
    cli_or_driver: str | None = None
    credential_source: Literal["env", "config", "dotenv", "not_required", "missing"]
    detail: str


class SlotExecutionOutput(DomainModel):
    """Raw output returned by one worker slot prior to coordinator commit."""

    data: bytes
    sidecar_paths: tuple[tuple[str, str], ...] = ()


class ExecutionSlotPort(Protocol):
    """Port representing one bounded concurrency slot on a local or remote device."""

    @property
    def coordinate(self) -> SlotCoordinate:
        """Return the node, device, and slot coordinate owned by this slot."""
        ...

    async def execute(self, work: WorkUnit, emit: EmitCallback) -> SlotExecutionOutput:
        """Execute `work` on this slot, streaming progress frames via `emit`.

        Args:
            work: Immutable job and resolved upstream input artifacts.
            emit: Callback invoked whenever the worker emits progress bytes.

        Returns:
            `SlotExecutionOutput` containing result bytes and staged local sidecar paths.
        """
        ...


class FleetJournalPort(Protocol):
    """Outbound port recording durable lease, host readiness, and teardown receipts."""

    def record_lease(self, receipt: LeaseReceipt) -> None:
        """Persist the pre-launch lease and cost ceiling receipt.

        Args:
            receipt: Validated `LeaseReceipt` captured before provisioning completes.
        """
        ...

    def record_nodes(self, nodes: tuple[NodeRecord, ...]) -> None:
        """Persist readiness snapshots of all provisioned hosts.

        Args:
            nodes: Tuple of ready `NodeRecord` entries.
        """
        ...

    def record_teardown(self, receipt: TeardownReceipt) -> None:
        """Persist post-cleanup spend and verified-empty status.

        Args:
            receipt: Validated `TeardownReceipt` captured inside `finally:`.
        """
        ...


class ProvisionedClusterPort(Protocol):
    """Active compute cluster session capable of staging assets and spawning worker slots."""

    @property
    def provider(self) -> Literal["local", "fly", "runpod", "aws"]:
        """Return provider identifier."""
        ...

    @property
    def nodes(self) -> tuple[NodeRecord, ...]:
        """Return provisioned node records."""
        ...

    @property
    def topology(self) -> NodeTopology:
        """Return CPU or GPU slot topology for each node."""
        ...

    @property
    def retries(self) -> int:
        """Return transient failure retry budget for slots in this cluster."""
        ...

    def stage_workspace(
        self,
        manifest: WorkspaceManifest,
        *,
        code_archive: Path | None = None,
        project_root: Path | None = None,
    ) -> None:
        """Stage code and pinned datasets, verify SHA-256 digests, and run preflight gates.

        Args:
            manifest: Validated workspace manifest declaring code, datasets, and preflight.
            code_archive: Pre-built deterministic `.tar.gz` code bundle if applicable.
            project_root: Local project root for resolving relative dataset paths.
        """
        ...

    def build_slots(
        self,
        worker_command: CommandVector,
        *,
        manifest: WorkspaceManifest | None = None,
        handler: WorkerHandler | None = None,
    ) -> tuple[ExecutionSlotPort, ...]:
        """Construct round-robin execution slots across all provisioned nodes and devices.

        Args:
            worker_command: Trusted command vector launching the worker protocol loop.
            manifest: Optional staged workspace manifest providing runtime environment paths.
            handler: Optional in-process Python handler for zero-subprocess local runs.

        Returns:
            Tuple of `ExecutionSlotPort` instances ordered across hosts and devices first.
        """
        ...


class FleetProviderPort(Protocol):
    """Hexagonal driven port abstracting Local, Fly.io, Runpod, and AWS compute fleets."""

    @property
    def provider_name(self) -> Literal["local", "fly", "runpod", "aws"]:
        """Return canonical provider discriminator."""
        ...

    @property
    def topology(self) -> NodeTopology:
        """Return configured CPU or GPU topology per node."""
        ...

    @property
    def node_count(self) -> int:
        """Return number of nodes managed by this target."""
        ...

    def check_health(self) -> ProviderHealth:
        """Probe CLI/SDK availability and credential readiness without exposing secrets.

        Returns:
            `ProviderHealth` summary for diagnostics and pre-flight checks.
        """
        ...

    def max_compute_usd(self, *, practice: bool = False) -> float:
        """Calculate worst-case compute spend in USD under the configured hard lease cap.

        Args:
            practice: Whether to apply practice-mode lease clamping.

        Returns:
            Maximum USD compute spend (`0.0` for local targets).
        """
        ...

    def open_cluster(
        self,
        journal: FleetJournalPort,
        *,
        practice: bool = False,
    ) -> AbstractContextManager[ProvisionedClusterPort]:
        """Provision or attach to the target cluster with guaranteed teardown on exit.

        Args:
            journal: Audit journal recording lease, host, and teardown receipts.
            practice: When True, clamps lease duration and concurrency for safe smoke tests.

        Returns:
            Context manager yielding a ready `ProvisionedClusterPort` and verifying
            complete teardown in `finally:`.
        """
        ...
