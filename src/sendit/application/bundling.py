"""Turning source folders into identical bundles on every machine."""

from __future__ import annotations

import gzip
import hashlib
import io
import re
import stat
import tarfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..domain.primitives import canonical_digest, sha256_bytes
from ..domain.study import Environment

_SKIPPED_DIRS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        ".git",
        ".worktrees",
        ".ipynb_checkpoints",
    }
)
_SKIPPED_NAMES = frozenset({".DS_Store"})
_SKIPPED_SUFFIXES = (".pyc", ".pyo")
_BINARY_SUFFIXES = (".so", ".pyd", ".dylib", ".dll", ".o", ".a")
_DATA_SUFFIXES = (
    ".npz",
    ".npy",
    ".parquet",
    ".arrow",
    ".feather",
    ".csv",
    ".tsv",
    ".jsonl",
    ".h5",
    ".hdf5",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".zip",
    ".gz",
    ".tar",
    ".zst",
    ".db",
    ".sqlite",
)
_MAX_SOURCE_BYTES = 2 * 1024 * 1024
_SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(rb"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{32,}"),
    re.compile(rb"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(rb"\brpa_[A-Za-z0-9]{30,}\b"),
)


class BundleError(ValueError):
    """A file cannot be shipped safely."""


@dataclass(frozen=True)
class SourceFile:
    """One file to ship."""

    name: str
    path: Path
    executable: bool


def _walk(entry: Path) -> Iterable[Path]:
    if entry.is_file():
        yield entry
        return
    for child in sorted(entry.iterdir(), key=lambda item: item.name):
        if child.is_dir() and not child.is_symlink():
            if child.name not in _SKIPPED_DIRS and not child.name.endswith(".egg-info"):
                yield from _walk(child)
        else:
            yield child


def collect_sources(
    root: Path, include: Sequence[str], allow_data: Sequence[str] = ()
) -> tuple[SourceFile, ...]:
    """List the files to ship, refusing anything that would be dropped or leak.

    Raises:
        BundleError: If a file is compiled code, unlisted data, a likely secret or a link
            that leaves the source folder.
        FileNotFoundError: If an included path does not exist.
    """
    base = root.resolve()
    allowed = {(base / item).resolve() for item in allow_data}
    found: dict[str, SourceFile] = {}
    for item in sorted(include):
        entry = base / item
        if not entry.exists():
            raise FileNotFoundError(f"code path {item!r} does not exist under {base}")
        for path in _walk(entry):
            if path.name in _SKIPPED_NAMES or path.suffix in _SKIPPED_SUFFIXES:
                continue
            real = path.resolve()
            if not real.is_relative_to(base):
                raise BundleError(f"{path} points outside the code folder")
            if not real.is_file():
                raise BundleError(f"{path} is a broken link or a special file")
            name = path.relative_to(base).as_posix()
            permitted = any(real == ok or real.is_relative_to(ok) for ok in allowed)
            _refuse_unsafe(name, real, permitted=permitted)
            executable = bool(real.stat().st_mode & stat.S_IXUSR)
            found.setdefault(name, SourceFile(name, real, executable))
    if not found:
        raise BundleError(f"no source files found under {base} for {list(include)}")
    return tuple(found[name] for name in sorted(found))


def _refuse_unsafe(name: str, path: Path, *, permitted: bool) -> None:
    if path.suffix in _BINARY_SUFFIXES or ".so." in path.name:
        raise BundleError(
            f"{name} is compiled for this machine and would not run elsewhere. "
            "Build it in the image or in the environment instead"
        )
    size = path.stat().st_size
    if not permitted:
        if path.suffix.lower() in _DATA_SUFFIXES:
            raise BundleError(
                f"{name} looks like data. Declare it under [[datasets]], "
                "or list it in code.allow_data"
            )
        if size > _MAX_SOURCE_BYTES:
            raise BundleError(f"{name} is {size:,} bytes, too large for source code")
    if size <= _MAX_SOURCE_BYTES:
        data = path.read_bytes()
        if any(pattern.search(data) for pattern in _SECRET_PATTERNS):
            raise BundleError(f"{name} seems to contain a secret. Use [secrets] instead")


def source_digest(files: Sequence[SourceFile]) -> str:
    """Return one hash over names, contents and executable bits."""
    return canonical_digest(
        [[item.name, item.executable, sha256_bytes(item.path.read_bytes())] for item in files]
    )


def build_archive(files: Sequence[SourceFile]) -> bytes:
    """Pack files into an archive whose bytes depend only on their content."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for item in files:
            data = item.path.read_bytes()
            info = tarfile.TarInfo(item.name)
            info.size = len(data)
            info.mode = 0o755 if item.executable else 0o644
            archive.addfile(info, io.BytesIO(data))
    packed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=packed, mtime=0) as stream:
        stream.write(buffer.getvalue())
    return packed.getvalue()


def environment_digest(environment: Environment, project_root: Path) -> str:
    """Hash the lock file, Python version and image that a job runs in."""
    lock = None
    if environment.lock is not None:
        path = project_root / environment.lock
        if not path.is_file():
            raise FileNotFoundError(f"lock file {environment.lock} does not exist")
        lock = sha256_bytes(path.read_bytes())
    identity = {"python": environment.python, "lock": lock, "image": environment.image}
    if environment.baked_image:
        identity["baked_image"] = environment.baked_image
    return canonical_digest(identity)


def file_sha256(path: Path) -> str:
    """Hash a file without loading it into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
