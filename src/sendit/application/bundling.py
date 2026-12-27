"""Deterministic source revisioning, reproducible code archiving, and dataset verification."""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
from collections.abc import Sequence
from pathlib import Path

from ..domain import CodeArchiveSpec, PinnedDataset, Sha256, WorkspaceManifest, compute_sha256

__all__ = [
    "build_deterministic_code_archive",
    "compute_path_sha256",
    "source_tree_revision",
    "verify_local_datasets",
]

_EXCLUDED_PARTS = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", ".git"})
_EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".pyd", ".so", ".DS_Store")


def _iter_eligible_files(base: Path) -> list[Path]:
    if base.is_file():
        return [base]
    files: list[Path] = []
    for candidate in sorted(base.rglob("*")):
        if not candidate.is_file():
            continue
        if any(part in _EXCLUDED_PARTS for part in candidate.parts):
            continue
        if candidate.name.endswith(_EXCLUDED_SUFFIXES):
            continue
        files.append(candidate)
    return files


def compute_path_sha256(target: Path) -> Sha256:
    """Compute a deterministic SHA-256 digest over a single file or directory tree.

    Args:
        target: File or directory path on disk.

    Returns:
        Canonical 64-character lowercase SHA-256 hex digest.

    Raises:
        FileNotFoundError: If `target` does not exist.
    """
    if not target.exists():
        raise FileNotFoundError(f"cannot hash missing path: {target}")
    if target.is_file():
        hasher = hashlib.sha256()
        with target.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
        return hasher.hexdigest()

    hasher = hashlib.sha256()
    for file_path in _iter_eligible_files(target):
        rel = file_path.relative_to(target).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        with file_path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
    return hasher.hexdigest()


def source_tree_revision(root_dir: Path, include_paths: Sequence[str]) -> Sha256:
    """Compute a deterministic SHA-256 revision over allowlisted source files.

    Args:
        root_dir: Root directory containing the allowlisted relative paths.
        include_paths: Ordered sequence of relative file or directory paths.

    Returns:
        Deterministic 64-character SHA-256 digest of all matching source files.

    Raises:
        FileNotFoundError: If any included path is missing under `root_dir`.
    """
    resolved_root = root_dir.resolve()
    hasher = hashlib.sha256()
    seen: set[str] = set()
    for rel_entry in sorted(include_paths):
        entry_path = (resolved_root / rel_entry).resolve()
        if not entry_path.exists():
            raise FileNotFoundError(f"missing source path {rel_entry} under {resolved_root}")
        for file_path in _iter_eligible_files(entry_path):
            arcname = file_path.relative_to(resolved_root).as_posix()
            if arcname in seen:
                continue
            seen.add(arcname)
            hasher.update(arcname.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(file_path.read_bytes())
    return hasher.hexdigest()


def build_deterministic_code_archive(
    spec: CodeArchiveSpec,
    destination: Path,
    *,
    project_root: Path | None = None,
) -> Sha256:
    """Create a byte-reproducible `.tar.gz` bundle from `spec` and return its SHA-256.

    Normalizes file timestamps, UIDs, GIDs, and archive member ordering so identical
    source trees produce identical archive digests across machines.

    Args:
        spec: Validated `CodeArchiveSpec` defining source root and included paths.
        destination: Output `.tar.gz` file path.
        project_root: Optional base directory when `spec.root_dir` is relative.

    Returns:
        Canonical SHA-256 digest of the written `.tar.gz` archive.
    """
    raw_root = Path(spec.root_dir)
    base_root = (
        raw_root if raw_root.is_absolute() or project_root is None else (project_root / raw_root)
    ).resolve()

    destination.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w") as archive:
        for rel_entry in sorted(spec.include_paths):
            entry_path = (base_root / rel_entry).resolve()
            if not entry_path.exists():
                raise FileNotFoundError(f"missing code archive path: {entry_path}")
            for file_path in _iter_eligible_files(entry_path):
                arcname = file_path.relative_to(base_root).as_posix()
                if arcname in seen:
                    continue
                seen.add(arcname)
                payload = file_path.read_bytes()
                info = tarfile.TarInfo(name=arcname)
                info.size = len(payload)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                archive.addfile(info, io.BytesIO(payload))

    raw_tar = tar_buffer.getvalue()
    with (
        destination.open("wb") as raw_out,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out,
    ):
        gz_out.write(raw_tar)
    return compute_sha256(destination.read_bytes())


def verify_local_datasets(
    manifest: WorkspaceManifest,
    project_root: Path | None = None,
) -> dict[str, Path]:
    """Verify existence and exact SHA-256 integrity of every pinned dataset locally.

    Args:
        manifest: Workspace manifest declaring pinned datasets.
        project_root: Optional base directory for resolving relative local paths.

    Returns:
        Mapping from dataset name to verified local `Path`.

    Raises:
        FileNotFoundError: If a declared dataset file does not exist.
        ValueError: If a dataset's SHA-256 digest does not match its pinned checksum.
    """
    verified: dict[str, Path] = {}
    for dataset in manifest.datasets:
        resolved = _resolve_dataset_path(dataset, project_root)
        actual = compute_path_sha256(resolved)
        if actual != dataset.sha256:
            raise ValueError(
                f"SHA-256 mismatch for dataset {dataset.name} ({resolved}): "
                f"expected {dataset.sha256}, got {actual}"
            )
        verified[dataset.name] = resolved
    return verified


def _resolve_dataset_path(dataset: PinnedDataset, project_root: Path | None) -> Path:
    candidate = Path(dataset.local_path)
    if not candidate.is_absolute() and project_root is not None:
        candidate = project_root / candidate
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"missing pinned dataset {dataset.name}: {resolved}")
    return resolved
