"""Storing large files by hash and small records by name."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from ..domain.jobs import BlobRef


class BlobStorePort(Protocol):
    """Write-once storage. Every file is named by its SHA-256."""

    @property
    def local_root(self) -> Path | None:
        """Folder that local workers may read and write directly, if there is one."""
        ...

    @property
    def largest_file(self) -> int:
        """The most bytes one file may have."""
        ...

    def has(self, sha256: str) -> bool:
        """Whether a blob is stored."""
        ...

    def put_file(self, path: Path, *, expected: str | None = None) -> BlobRef:
        """Store a file, checking its hash when `expected` is given."""
        ...

    def put_bytes(self, data: bytes) -> BlobRef:
        """Store bytes."""
        ...

    def read(self, sha256: str) -> bytes:
        """Return a blob's bytes after checking its hash."""
        ...

    def fetch(self, sha256: str, destination: Path) -> None:
        """Copy a blob to `destination` after checking its hash."""
        ...

    def verify(self, sha256: str) -> bool:
        """Whether the stored bytes still match their name."""
        ...

    def upload_link(self, sha256: str, size: int) -> str | None:
        """Return a short-lived link a worker may upload to, if supported."""
        ...

    def download_link(self, sha256: str) -> str | None:
        """Return a short-lived link a worker may download from, if supported."""
        ...

    def put_record(self, name: str, data: bytes, *, only_if_absent: bool = False) -> bool:
        """Store a small named record. Returns False if it existed and was kept."""
        ...

    def get_record(self, name: str) -> bytes | None:
        """Return a named record."""
        ...

    def list_records(self, prefix: str) -> Iterator[str]:
        """List record names under a prefix."""
        ...

    def delete_blob(self, sha256: str) -> None:
        """Remove a blob. Records that mention it stay."""
        ...
