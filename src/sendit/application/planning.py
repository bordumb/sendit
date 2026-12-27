"""Preparing a run on the client: expand jobs, check files and put them in the store."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..domain.jobs import BlobRef, Job, Plan
from ..domain.ledger import Actor
from ..domain.primitives import canonical_digest
from ..domain.study import StudyDocument
from ..domain.target import Target
from ..ports.storage import BlobStorePort
from .bundling import SourceFile, build_archive, collect_sources, source_digest
from .compiler import (
    SCORE_STAGE,
    Compiler,
    DataPieces,
    Selection,
    dataset_paths,
    gather_facts,
)
from .submission import EnvironmentBuild, Submission


def upload_code(
    document: StudyDocument, project_root: Path, blobs: BlobStorePort
) -> dict[str, BlobRef]:
    """Bundle and store the code each stage needs."""
    if document.code is None:
        return {}
    root = project_root / document.code.root
    wanted: list[Sequence[str]] = [s.include or document.code.include for s in document.stages]
    if document.evaluator is not None:
        wanted.append(document.evaluator.include or document.code.include)
    if document.audit is not None:
        wanted.append(document.audit.include or document.code.include)
    found: dict[str, BlobRef] = {}
    for include in wanted:
        files = collect_sources(root, include, document.code.allow_data)
        digest = source_digest(files)
        if digest not in found:
            found[digest] = blobs.put_bytes(build_archive(files))
    return found


def environment_build(
    document: StudyDocument, project_root: Path, blobs: BlobStorePort
) -> EnvironmentBuild | None:
    """Describe how a machine builds the environment from the project's lock file."""
    name = document.environment.lock
    if name is None:
        return None
    return lock_build(project_root / name, document.environment.python, blobs)


def lock_build(lock: Path, version: str, blobs: BlobStorePort) -> EnvironmentBuild:
    """Describe how a machine builds the environment in one lock file."""
    files = [SourceFile(lock.name, lock, executable=False)]
    if lock.name == "uv.lock":
        project = lock.parent / "pyproject.toml"
        files.append(SourceFile(project.name, project, executable=False))
        command = ("uv", "sync", "--frozen", "--no-install-project", "--no-dev", "-p", version)
    else:
        script = f'uv venv -q -p "{version}" .venv && uv pip install -q -r "{lock.name}"'
        command = ("/bin/sh", "-c", script)
    archive = blobs.put_bytes(build_archive(sorted(files, key=lambda item: item.name)))
    return EnvironmentBuild(
        key=canonical_digest([archive.sha256, list(command)]),
        archive=archive,
        command=command,
        python=".venv/bin/python",
    )


def build_submission(
    document: StudyDocument,
    project_root: Path,
    target: Target,
    selection: Selection,
    *,
    blobs: BlobStorePort,
    python: tuple[str, ...],
    actor: Actor,
    request_id: str,
    sealed: Mapping[str, DataPieces] | None = None,
    jobs: Sequence[Job] | None = None,
    frozen: str | None = None,
    purpose: str = "run",
    facts: Mapping[str, Any] | None = None,
    max_usd: float | None = None,
) -> Submission:
    """Compile a study and store everything its jobs need."""
    if jobs is None:
        found = gather_facts(document, project_root, sealed)
        plan = Compiler(document, found).plan(selection)
    else:
        plan = Plan(jobs=tuple(jobs), fixed=document.study.fixed or frozen is not None)
    paths = dataset_paths(document, project_root)
    for sha256 in {d.sha256 for job in plan.jobs for d in job.datasets if not d.sealed}:
        if not blobs.has(sha256):
            blobs.put_file(paths[sha256], expected=sha256)
    on_this_machine = target.backend == "local"
    return Submission(
        request_id=request_id,
        document=document,
        target=target,
        mode=selection.mode,
        plan=plan,
        code=upload_code(document, project_root, blobs),
        python=python,
        environment=None if on_this_machine else environment_build(document, project_root, blobs),
        actor=actor,
        frozen=frozen,
        purpose=purpose,
        facts=None if facts is None else dict(facts),
        max_usd=max_usd,
    )


__all__ = ["SCORE_STAGE", "build_submission", "environment_build", "lock_build", "upload_code"]
