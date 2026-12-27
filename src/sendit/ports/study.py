"""Inbound port defining a reproducible scientific study independent of placement."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from ..domain import (
    CommandVector,
    CompletedOutcome,
    ExecutionPlan,
    Job,
    WorkspaceManifest,
)
from .compute import WorkerHandler

__all__ = ["StudyPort"]


class StudyPort[SettingsT](Protocol):
    """Type-parameterized study contract decoupling experiment logic from infrastructure.

    Any study implementing `StudyPort` runs unchanged across local CPU, local multi-GPU,
    Fly.io CPU fleets, Runpod GPU pods, and AWS EC2 instances.
    """

    @property
    def name(self) -> str:
        """Return canonical study identifier."""
        ...

    @property
    def worker_command(self) -> CommandVector:
        """Return command vector invoking the study's worker protocol loop."""
        ...

    @property
    def local_handler(self) -> WorkerHandler | None:
        """Return optional in-process handler for fast single-process execution."""
        ...

    def parse_settings(self, raw: Mapping[str, Any]) -> SettingsT:
        """Parse raw configuration data into a strictly typed immutable settings object.

        Args:
            raw: Raw parsed TOML or dictionary mapping.

        Returns:
            Immutable validated study settings object.
        """
        ...

    def build_workspace(
        self,
        settings: SettingsT,
        project_root: Path,
        *,
        practice: bool = False,
    ) -> WorkspaceManifest:
        """Declare code bundles, SHA-256 pinned datasets, and pre-flight self-test gates.

        Args:
            settings: Parsed study settings.
            project_root: Local project root directory.
            practice: Whether running in bounded practice/smoke mode.

        Returns:
            Validated `WorkspaceManifest`.
        """
        ...

    def build_plan(
        self,
        settings: SettingsT,
        *,
        practice: bool = False,
    ) -> ExecutionPlan:
        """Build the complete immutable work DAG for `settings`.

        Args:
            settings: Parsed study settings.
            practice: Whether to build a reduced practice-mode DAG slice.

        Returns:
            Cycle-checked `ExecutionPlan`.
        """
        ...

    def validate_job_output(self, job: Job, data: bytes, settings: SettingsT) -> None:
        """Verify structural and scientific invariants on worker output before commit.

        Args:
            job: Completed job specification.
            data: Raw primary output bytes returned by the worker.
            settings: Parsed study settings.
        """
        ...

    def summarize(
        self,
        completed: Mapping[str, CompletedOutcome],
        store_root: Path,
        settings: SettingsT,
    ) -> tuple[dict[str, Any], str]:
        """Aggregate committed outcomes into a JSON-serializable summary and Markdown report.

        Args:
            completed: Mapping from job key to `CompletedOutcome` in plan order.
            store_root: Durable store root for reading committed sidecar bundles.
            settings: Parsed study settings.

        Returns:
            Tuple of `(summary_dict, markdown_report)`.
        """
        ...
