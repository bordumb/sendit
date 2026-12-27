"""End-to-end study and DAG campaign orchestration across hexagonal ports."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from ..domain import (
    BlockedOutcome,
    CommandVector,
    CommittedResult,
    CompletedOutcome,
    DomainModel,
    ExecutionPlan,
    FailedOutcome,
    Job,
    JobOutcome,
    Sha256,
    WorkspaceManifest,
)
from ..ports import (
    ArtifactStorePort,
    FleetJournalPort,
    FleetProviderPort,
    StudyPort,
    WorkerHandler,
)
from .bundling import build_deterministic_code_archive, verify_local_datasets
from .scheduler import (
    CommitObserver,
    ProgressObserver,
    ResultValidator,
    count_topological_waves,
    execute_plan,
)

__all__ = [
    "CampaignReport",
    "DryRunPlanReport",
    "inspect_plan_campaign",
    "inspect_study_campaign",
    "run_plan_campaign",
    "run_study_campaign",
]


class DryRunPlanReport(DomainModel):
    """Zero-spend static verification summary of a study or execution plan."""

    provider: Literal["local", "fly", "runpod", "aws"]
    accelerator: Literal["cpu", "gpu"]
    node_count: int
    slots_per_node: int
    total_slots: int
    plan_revision: Sha256
    plan_digest: Sha256
    job_count: int
    wave_count: int
    air_gapped: bool
    verified_datasets: tuple[str, ...]
    max_compute_usd: float


class CampaignReport(DomainModel):
    """Complete execution summary returned after running a DAG or study campaign."""

    provider: Literal["local", "fly", "runpod", "aws"]
    plan_digest: Sha256
    total_jobs: int
    completed_count: int
    restored_count: int
    failed_count: int
    blocked_count: int
    air_gapped: bool
    max_compute_usd: float
    outcomes: dict[str, JobOutcome]
    summary_json_path: str | None = None
    report_markdown_path: str | None = None

    @property
    def succeeded(self) -> bool:
        """Return True when every job in the plan completed without failures or blocks."""
        return self.completed_count == self.total_jobs


_EMPTY_MANIFEST = WorkspaceManifest()


def inspect_plan_campaign(
    plan: ExecutionPlan,
    provider: FleetProviderPort,
    *,
    manifest: WorkspaceManifest = _EMPTY_MANIFEST,
    project_root: Path | None = None,
    practice: bool = False,
) -> DryRunPlanReport:
    """Validate `plan`, verify local dataset SHA-256 checksums, and compute cost ceilings.

    Touches zero cloud APIs and spends zero dollars.

    Args:
        plan: Validated `ExecutionPlan`.
        provider: Target `FleetProviderPort` placement provider.
        manifest: Workspace staging manifest.
        project_root: Optional local root for dataset path resolution.
        practice: Whether to inspect practice-mode lease bounds.

    Returns:
        `DryRunPlanReport` summarizing topology, checksums, and maximum USD cost.
    """
    verified = verify_local_datasets(manifest, project_root)
    slots_per_node = provider.topology.total_slots_per_node
    nodes = provider.node_count
    return DryRunPlanReport(
        provider=provider.provider_name,
        accelerator=provider.topology.accelerator,
        node_count=nodes,
        slots_per_node=slots_per_node,
        total_slots=nodes * slots_per_node,
        plan_revision=plan.revision,
        plan_digest=plan.digest(),
        job_count=len(plan.jobs),
        wave_count=count_topological_waves(plan),
        air_gapped=manifest.is_air_gapped,
        verified_datasets=tuple(sorted(verified)),
        max_compute_usd=provider.max_compute_usd(practice=practice),
    )


def inspect_study_campaign[SettingsT](
    study: StudyPort[SettingsT],
    raw_settings: Mapping[str, Any],
    provider: FleetProviderPort,
    *,
    project_root: Path,
    practice: bool = False,
) -> DryRunPlanReport:
    """Parse study settings, verify pinned datasets, and inspect topology with zero spend.

    Args:
        study: Study implementation adhering to `StudyPort`.
        raw_settings: Parsed TOML dictionary of study parameters.
        provider: Target `FleetProviderPort`.
        project_root: Local project root directory.
        practice: Whether to inspect practice-mode bounds.

    Returns:
        Validated `DryRunPlanReport`.
    """
    settings = study.parse_settings(raw_settings)
    manifest = study.build_workspace(settings, project_root, practice=practice)
    plan = study.build_plan(settings, practice=practice)
    return inspect_plan_campaign(
        plan,
        provider,
        manifest=manifest,
        project_root=project_root,
        practice=practice,
    )


def run_plan_campaign(
    plan: ExecutionPlan,
    *,
    worker_command: CommandVector,
    provider: FleetProviderPort,
    store: ArtifactStorePort,
    journal: FleetJournalPort,
    run_dir: Path,
    manifest: WorkspaceManifest = _EMPTY_MANIFEST,
    project_root: Path | None = None,
    practice: bool = False,
    local_handler: WorkerHandler | None = None,
    on_progress: ProgressObserver | None = None,
    validate: ResultValidator | None = None,
    on_commit: CommitObserver | None = None,
) -> CampaignReport:
    """Provision target cluster, stage code & pinned datasets, execute `plan`, and tear down.

    Args:
        plan: Cycle-checked `ExecutionPlan`.
        worker_command: Trusted command vector launching the worker runtime.
        provider: Driven `FleetProviderPort` managing local or ephemeral cloud hosts.
        store: Driven `ArtifactStorePort` managing write-once results and sidecars.
        journal: Driven `FleetJournalPort` recording lease, host, and teardown receipts.
        run_dir: Root run directory for durable execution artifacts.
        manifest: Air-gapped or dataset-pinned workspace manifest.
        project_root: Optional local root for code archive and dataset paths.
        practice: When True, isolates outputs in a practice subdirectory with clamped lease.
        local_handler: Optional in-process callable for single-process local runs.
        on_progress: Optional observer receiving live worker progress bytes.
        validate: Optional validator checking result bytes before commit.
        on_commit: Optional observer invoked when each job commits or restores.

    Returns:
        `CampaignReport` detailing every job outcome and cost bounds.
    """
    verify_local_datasets(manifest, project_root)
    store_dir = run_dir / ("store_practice" if practice else "store")
    max_usd = provider.max_compute_usd(practice=practice)

    with tempfile.TemporaryDirectory() as tmp_str:
        code_archive: Path | None = None
        if manifest.code is not None:
            code_archive = Path(tmp_str) / "code_bundle.tar.gz"
            build_deterministic_code_archive(manifest.code, code_archive, project_root=project_root)

        with provider.open_cluster(journal, practice=practice) as cluster:
            cluster.stage_workspace(
                manifest,
                code_archive=code_archive,
                project_root=project_root,
            )
            slots = cluster.build_slots(
                worker_command,
                manifest=manifest,
                handler=local_handler,
            )
            kwargs: dict[str, Any] = {"retries": cluster.retries}
            if on_progress is not None:
                kwargs["on_progress"] = on_progress
            if validate is not None:
                kwargs["validate"] = validate
            if on_commit is not None:
                kwargs["on_commit"] = on_commit
            outcomes = asyncio.run(execute_plan(plan, store_dir, store, slots, **kwargs))

    completed = [o for o in outcomes.values() if isinstance(o, CompletedOutcome)]
    restored = [o for o in completed if o.attempts == 0]
    failed = [o for o in outcomes.values() if isinstance(o, FailedOutcome)]
    blocked = [o for o in outcomes.values() if isinstance(o, BlockedOutcome)]
    return CampaignReport(
        provider=provider.provider_name,
        plan_digest=plan.digest(),
        total_jobs=len(plan.jobs),
        completed_count=len(completed),
        restored_count=len(restored),
        failed_count=len(failed),
        blocked_count=len(blocked),
        air_gapped=manifest.is_air_gapped,
        max_compute_usd=max_usd,
        outcomes=outcomes,
    )


def run_study_campaign[SettingsT](
    study: StudyPort[SettingsT],
    raw_settings: Mapping[str, Any],
    *,
    provider: FleetProviderPort,
    store: ArtifactStorePort,
    journal: FleetJournalPort,
    project_root: Path,
    run_dir: Path,
    practice: bool = False,
    on_progress: ProgressObserver | None = None,
) -> CampaignReport:
    """Execute a complete scientific study end-to-end and render `summary.json` & `results.md`.

    Args:
        study: Study implementation adhering to `StudyPort`.
        raw_settings: Raw TOML configuration dictionary.
        provider: Target `FleetProviderPort` (Local CPU/GPU, Fly.io, Runpod, or AWS).
        store: Write-once `ArtifactStorePort`.
        journal: Fleet lifecycle `FleetJournalPort`.
        project_root: Local project root directory.
        run_dir: Output run directory.
        practice: Whether to run in bounded practice mode.
        on_progress: Optional live progress observer.

    Returns:
        `CampaignReport` including paths to `summary.json` and `results.md` on full success.
    """
    settings = study.parse_settings(raw_settings)
    manifest = study.build_workspace(settings, project_root, practice=practice)
    plan = study.build_plan(settings, practice=practice)
    output_root = run_dir / ("practice" if practice else "outputs")
    output_root.mkdir(parents=True, exist_ok=True)

    def _validate(job: Job, data: bytes) -> None:
        study.validate_job_output(job, data, settings)

    def _publish(job: Job, committed: CommittedResult) -> None:
        dest = output_root / f"{job.key}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(committed.artifact.data)
        tmp.replace(dest)

    report = run_plan_campaign(
        plan,
        worker_command=study.worker_command,
        provider=provider,
        store=store,
        journal=journal,
        run_dir=run_dir,
        manifest=manifest,
        project_root=project_root,
        practice=practice,
        local_handler=study.local_handler,
        on_progress=on_progress,
        validate=_validate,
        on_commit=_publish,
    )
    if not report.succeeded:
        return report

    completed_map = {
        key: outcome
        for key, outcome in report.outcomes.items()
        if isinstance(outcome, CompletedOutcome)
    }
    store_dir = run_dir / ("store_practice" if practice else "store")
    summary_dict, markdown_text = study.summarize(completed_map, store_dir, settings)
    summary_dir = run_dir / ("practice_report" if practice else ".")
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = (summary_dir / "summary.json").resolve()
    markdown_path = (summary_dir / "results.md").resolve()
    summary_path.write_text(
        json.dumps(summary_dict, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(markdown_text, encoding="utf-8")
    return report.model_copy(
        update={
            "summary_json_path": str(summary_path),
            "report_markdown_path": str(markdown_path),
        }
    )
