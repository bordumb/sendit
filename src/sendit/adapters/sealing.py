"""Encrypting test data on the owner's computer, so the plain file is never uploaded."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..application.bundling import file_sha256
from ..domain.study import Dataset, StudyDocument
from ..ports.storage import BlobStorePort
from .agent.binary import agent_binary

_TEXT = {".txt", ".csv", ".tsv", ".jsonl", ".ndjson"}
_ARRAYS = {".npy", ".npz"}


def parts(dataset: Dataset, root: Path) -> dict[str, Path]:
    """Return the files that make up a dataset."""
    texts = (
        {"inputs": dataset.inputs, "labels": dataset.labels}
        if dataset.split
        else {"whole": dataset.path}
    )
    return {name: root / text for name, text in texts.items() if text is not None}


def seal_file(path: Path, blobs: BlobStorePort) -> dict[str, Any]:
    """Encrypt one file, check the copy, upload it, and return its key and hashes."""
    program = agent_binary()
    key = subprocess.run([program, "key"], capture_output=True, text=True, check=True).stdout
    digest = file_sha256(path)
    with tempfile.TemporaryDirectory(prefix="sendit-seal-") as folder:
        locked, opened = Path(folder) / "locked", Path(folder) / "opened"
        _crypt("seal", path, locked, key)
        _crypt("unseal", locked, opened, key)
        if file_sha256(opened) != digest:
            raise OSError(f"the encrypted copy of {path} does not open correctly")
        ref = blobs.put_file(locked)
    return {
        "sha256": digest,
        "size": path.stat().st_size,
        "key": key.strip(),
        "blob": ref.model_dump(mode="json"),
    }


def open_file(sealed: dict[str, Any], destination: Path, blobs: BlobStorePort) -> None:
    """Decrypt an unsealed file, never over an existing one."""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sendit-seal-") as folder:
        locked = Path(folder) / "locked"
        blobs.fetch(sealed["blob"]["sha256"], locked)
        _crypt("unseal", locked, destination, sealed["key"])


def _crypt(action: str, source: Path, output: Path, key: str) -> None:
    command = [agent_binary(), action, "--in", source, "--out", output]
    done = subprocess.run(command, input=key, text=True, capture_output=True)
    if done.returncode != 0:
        raise OSError(f"could not {action} {source}: {done.stderr.strip()}")


@dataclass(frozen=True)
class Overlap:
    """How much of a test set also appears in data the experiment may read."""

    other: str
    rows: int
    shared: int | None

    def view(self) -> dict[str, Any]:
        """Return plain data. Rows themselves are never shown."""
        return {"with": self.other, "rows": self.rows, "shared": self.shared}


def overlaps(dataset: Dataset, document: StudyDocument, root: Path) -> list[Overlap]:
    """Count test rows that also appear in other data. `None` means it could not compare."""
    chosen = {name: path for name, path in parts(dataset, root).items() if name != "labels"}
    found = []
    mine = [row for path in chosen.values() for row in rows(path) or ()]
    comparable = all(rows(path) is not None for path in chosen.values())
    for other in document.datasets:
        if other.name == dataset.name or other.sealed:
            continue
        paths = [path for name, path in parts(other, root).items() if name != "labels"]
        theirs = [rows(path) for path in paths]
        if not comparable or any(item is None for item in theirs):
            same = {file_sha256(p) for p in chosen.values()} & {file_sha256(p) for p in paths}
            found.append(Overlap(other.name, len(mine), len(mine) or 1 if same else None))
            continue
        known = {row for item in theirs for row in item or ()}
        found.append(Overlap(other.name, len(mine), sum(row in known for row in mine)))
    return found


def rows(path: Path) -> list[bytes] | None:
    """Return a hash for each row of a file, or nothing for a format with no known rows."""
    if path.suffix in _TEXT:
        return [sha256(line).digest() for line in _lines(path)]
    if path.suffix in _ARRAYS:
        # NumPy is optional: sendit itself never needs it.
        if importlib.util.find_spec("numpy") is None:
            return None
        np: Any = importlib.import_module("numpy")
        loaded = np.load(path, allow_pickle=False)
        arrays = [loaded[name] for name in loaded.files] if path.suffix == ".npz" else [loaded]
        return [
            sha256(np.ascontiguousarray(row).tobytes()).digest()
            for array in arrays
            if array.ndim > 1
            for row in array
        ]
    return None


def _lines(path: Path) -> Iterator[bytes]:
    with path.open("rb") as handle:
        for line in handle:
            if stripped := line.strip():
                yield stripped
