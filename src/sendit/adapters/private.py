"""An encrypted copy, in the store, of the small private files a new coordinator needs.

These are the keys of sealed data and the SSH keys of running machines. Without them, a
coordinator that takes over could not read the one or reach the other.
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from ..ports.storage import BlobStorePort
from .agent.binary import agent_binary
from .files import write_atomic
from .home import Home

_LARGEST = 256 * 1024
_NAME = re.compile(r"/private/(\d{8})-(\d{8})$")


class PrivateCopies:
    """Copies private files whenever they change. The key itself never reaches the store."""

    def __init__(self, home: Home, blobs: BlobStorePort, epoch: int = 0) -> None:
        """Remember whose files these are."""
        self._home = home
        self._blobs = blobs
        self._epoch = epoch
        self._prefix = f"ledger/{home.id}/private/"
        self._seen: list[tuple[str, int, int]] = []
        self._count = 0

    def _files(self) -> list[Path]:
        found = [self._home.keys, *self._home.providers.rglob("*")]
        return sorted(
            p for p in found if p.is_file() and p.name != "token" and p.stat().st_size <= _LARGEST
        )

    def copy(self) -> bool:
        """Send a new copy if anything changed since the last one."""
        files = self._files()
        seen = [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files]
        if seen == self._seen or not files:
            return False
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w:gz") as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(self._home.root).as_posix())
        name = f"{self._prefix}{self._epoch:08d}-{self._count:08d}"
        self._blobs.put_record(name, self._sealed("seal", raw.getvalue()))
        self._seen, self._count = seen, self._count + 1
        return True

    def restore(self) -> bool:
        """Bring back the newest copy, if this coordinator holds the right key.

        Raises:
            ValueError: If the copy cannot be opened with this coordinator's key.
        """
        names = [n for n in self._blobs.list_records(self._prefix) if _NAME.search(n)]
        if not names:
            return False
        data = self._sealed("unseal", self._blobs.get_record(max(names)) or b"")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for item in archive.getmembers():
                source = archive.extractfile(item) if item.isfile() else None
                if source is not None and ".." not in Path(item.name).parts:
                    path = self._home.root / item.name.lstrip("/")
                    write_atomic(path, source.read(), mode=0o600)
        return True

    def _sealed(self, action: str, data: bytes) -> bytes:
        with tempfile.TemporaryDirectory(prefix="private-", dir=self._home.root) as folder:
            source, result = Path(folder) / "in", Path(folder) / "out"
            source.touch(mode=0o600)
            source.write_bytes(data)
            done = subprocess.run(
                [agent_binary(), action, "--in", source, "--out", result],
                input=self._home.vault_key(),
                capture_output=True,
                text=True,
            )
            if done.returncode != 0:
                raise ValueError(
                    "the private files in the store belong to another vault key, so sealed data "
                    f"and running machines cannot be reached: {done.stderr.strip()}"
                )
            return result.read_bytes()
