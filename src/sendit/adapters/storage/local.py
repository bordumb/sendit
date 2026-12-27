"""A blob store in an ordinary folder."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from ...domain.jobs import BlobRef
from ..files import create_only, sync_dir, write_atomic


class CorruptBlobError(OSError):
    """Stored bytes no longer match their name."""


def checked_name(name: str) -> PurePosixPath:
    """Return a record name that stays inside its folder."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"invalid record name {name!r}")
    return path


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class LocalBlobStore:
    """Files laid out as `blobs/<first two characters>/<sha256>` and `records/<name>`."""

    def __init__(self, root: Path) -> None:
        """Create the folder if needed."""
        self._root = root.resolve()
        (self._root / "blobs").mkdir(parents=True, exist_ok=True)
        (self._root / "records").mkdir(exist_ok=True)

    @property
    def local_root(self) -> Path | None:
        """Folder that local workers may use directly."""
        return self._root

    @property
    def largest_file(self) -> int:
        """Folders take files of any size."""
        return 2**63

    def blob_path(self, sha256: str) -> Path:
        """Return where a blob lives."""
        if len(sha256) != 64 or not all(ch in "0123456789abcdef" for ch in sha256):
            raise ValueError(f"invalid blob name {sha256!r}")
        return self._root / "blobs" / sha256[:2] / sha256

    def has(self, sha256: str) -> bool:
        """Whether a blob is stored."""
        return self.blob_path(sha256).is_file()

    def put_file(self, path: Path, *, expected: str | None = None) -> BlobRef:
        """Copy a file in, publishing it only once its hash is known to be right."""
        staging = self._root / "blobs"
        fd, name = tempfile.mkstemp(prefix=".tmp-", dir=staging)
        temporary = Path(name)
        digest = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, "wb") as output, path.open("rb") as source:
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    size += len(block)
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
            sha256 = digest.hexdigest()
            if expected is not None and sha256 != expected:
                raise CorruptBlobError(f"{path} has hash {sha256}, expected {expected}")
            self._publish(temporary, sha256)
        finally:
            temporary.unlink(missing_ok=True)
        return BlobRef(sha256=sha256, size=size)

    def put_bytes(self, data: bytes) -> BlobRef:
        """Store bytes."""
        sha256 = hashlib.sha256(data).hexdigest()
        fd, name = tempfile.mkstemp(prefix=".tmp-", dir=self._root / "blobs")
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            self._publish(temporary, sha256)
        finally:
            temporary.unlink(missing_ok=True)
        return BlobRef(sha256=sha256, size=len(data))

    def _publish(self, temporary: Path, sha256: str) -> None:
        target = self.blob_path(sha256)
        if target.is_file() and _digest(target) == sha256:
            return
        target.parent.mkdir(exist_ok=True)
        temporary.chmod(0o444)
        temporary.replace(target)
        sync_dir(target.parent)

    def read(self, sha256: str) -> bytes:
        """Return a blob's bytes after checking its hash."""
        data = self.blob_path(sha256).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise CorruptBlobError(f"blob {sha256} is damaged")
        return data

    def fetch(self, sha256: str, destination: Path) -> None:
        """Copy a blob to a file after checking its hash."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".tmp-", dir=destination.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            shutil.copyfile(self.blob_path(sha256), temporary)
            if _digest(temporary) != sha256:
                raise CorruptBlobError(f"blob {sha256} is damaged")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def verify(self, sha256: str) -> bool:
        """Whether the stored bytes still match their name."""
        path = self.blob_path(sha256)
        return path.is_file() and _digest(path) == sha256

    def upload_link(self, sha256: str, size: int) -> str | None:
        """Local folders have no links."""
        del sha256, size
        return None

    def download_link(self, sha256: str) -> str | None:
        """Local folders have no links."""
        del sha256
        return None

    def put_record(self, name: str, data: bytes, *, only_if_absent: bool = False) -> bool:
        """Store a small named record."""
        path = self._root / "records" / checked_name(name)
        if only_if_absent:
            return create_only(path, data)
        write_atomic(path, data)
        return True

    def get_record(self, name: str) -> bytes | None:
        """Return a named record."""
        path = self._root / "records" / checked_name(name)
        return path.read_bytes() if path.is_file() else None

    def list_records(self, prefix: str) -> Iterator[str]:
        """List record names under a prefix."""
        base = self._root / "records"
        for path in sorted(base.rglob("*")):
            if path.is_file() and not path.name.startswith(".tmp-"):
                name = path.relative_to(base).as_posix()
                if name.startswith(prefix):
                    yield name

    def delete_blob(self, sha256: str) -> None:
        """Remove a blob."""
        self.blob_path(sha256).unlink(missing_ok=True)
