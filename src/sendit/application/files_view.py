"""Read-only inspection of saved run outputs, records, checkpoints, and reusable commits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..domain.jobs import BlobKind, BlobRef
from ..domain.study import Mode
from .commits import CommitStore, read_tree
from .coordinator import commit_space
from .state import blob

if TYPE_CHECKING:
    from ..ports.storage import BlobStorePort
    from .state import JobState, RunState

__all__ = ["collect_files_for_states", "list_run_files", "reusable_jobs"]


def _entry(
    *,
    job_key: str,
    output: str,
    path: str,
    kind: str,
    ref: BlobRef,
    stored: bool,
) -> dict[str, Any]:
    return {
        "job": job_key,
        "output": output,
        "path": path,
        "kind": kind,
        "sha256": ref.sha256,
        "size": ref.size,
        "stored": stored,
    }


def _output_entries(
    job_key: str,
    out_name: str,
    out_path: str,
    ref: BlobRef,
    blobs: BlobStorePort,
) -> list[dict[str, Any]]:
    if ref.kind is not BlobKind.TREE:
        return [
            _entry(
                job_key=job_key,
                output=out_name,
                path=out_path,
                kind="file",
                ref=ref,
                stored=blobs.has(ref.sha256),
            )
        ]
    if not blobs.has(ref.sha256):
        return [
            _entry(
                job_key=job_key,
                output=out_name,
                path=out_path,
                kind="tree",
                ref=ref,
                stored=False,
            )
        ]
    return [
        _entry(
            job_key=job_key,
            output=out_name,
            path=f"{out_path}/{rel_path}",
            kind="file",
            ref=item,
            stored=blobs.has(item.sha256),
        )
        for rel_path, item in sorted(read_tree(blobs, ref).items())
    ]


def _checkpoint_entries(
    job_key: str,
    checkpoint: Mapping[str, Any] | None,
    blobs: BlobStorePort,
) -> list[dict[str, Any]]:
    if checkpoint is None or not (raw_ck := checkpoint.get("blob")):
        return []
    ref = blob(raw_ck)
    step = checkpoint.get("step")
    ck_name = f"checkpoint@{step}" if step is not None else "checkpoint"
    if ref.kind is BlobKind.TREE and blobs.has(ref.sha256):
        return [
            _entry(
                job_key=job_key,
                output=ck_name,
                path=f"{ck_name}/{rel_path}",
                kind="checkpoint",
                ref=item,
                stored=blobs.has(item.sha256),
            )
            for rel_path, item in sorted(read_tree(blobs, ref).items())
        ]
    return [
        _entry(
            job_key=job_key,
            output=ck_name,
            path=ck_name,
            kind="checkpoint",
            ref=ref,
            stored=blobs.has(ref.sha256),
        )
    ]


def _job_file_entries(state: JobState, blobs: BlobStorePort) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    job_key = state.job.key
    result = state.result or {}
    if raw_rec := result.get("record"):
        rec = blob(raw_rec)
        entries.append(
            _entry(
                job_key=job_key,
                output="record",
                path="record.json",
                kind="record",
                ref=rec,
                stored=blobs.has(rec.sha256),
            )
        )
    declared_paths = {out.name: out.path for out in state.job.outputs}
    for out_name, raw_out in sorted((result.get("outputs") or {}).items()):
        ref = blob(raw_out)
        out_path = declared_paths.get(out_name, out_name)
        entries.extend(_output_entries(job_key, out_name, out_path, ref, blobs))
    if state.metrics_log is not None:
        mref = blob(state.metrics_log)
        entries.append(
            _entry(
                job_key=job_key,
                output="metrics",
                path="metrics.jsonl",
                kind="metrics",
                ref=mref,
                stored=blobs.has(mref.sha256),
            )
        )
    entries.extend(_checkpoint_entries(job_key, state.checkpoint, blobs))
    return entries


def collect_files_for_states(
    states: Sequence[JobState],
    blobs: BlobStorePort,
) -> list[dict[str, Any]]:
    """Collect read-only output records, trees, metrics logs, and checkpoints for selected jobs."""
    entries: list[dict[str, Any]] = []
    for state in states:
        entries.extend(_job_file_entries(state, blobs))
    return entries


def list_run_files(
    run: RunState,
    states: Sequence[JobState],
    blobs: BlobStorePort,
) -> dict[str, Any]:
    """Collect read-only output records, trees, metrics logs, and checkpoints for a run."""
    return {
        "run": run.id,
        "study": run.document.study.name,
        "files": collect_files_for_states(states, blobs),
    }


def reusable_jobs(
    blobs: BlobStorePort,
    mode_name: str,
    job_ids: Sequence[str],
) -> list[str]:
    """Return job IDs that already have a complete saved commit for the given run mode."""
    commits = CommitStore(blobs, commit_space(Mode(mode_name)))
    return [job_id for job_id in job_ids if commits.reusable(job_id) is not None]
