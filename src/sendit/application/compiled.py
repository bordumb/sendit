"""Copies of compiled programs, so that a new machine can skip compiling."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Container

from ..domain.jobs import BlobKind, BlobRef
from ..ports.storage import BlobStorePort
from .commits import read_tree

_log = logging.getLogger(__name__)
LARGEST = 4 << 30


class CompiledPrograms:
    """The latest saved programs for each kind of machine and environment.

    Losing or damaging a copy costs time and never changes a result.
    """

    def __init__(self, blobs: BlobStorePort, every: float) -> None:
        """Remember where copies live and how often to renew them."""
        self.known: dict[str, BlobRef] = {}
        self._blobs = blobs
        self._every = every
        self._wanted: dict[str, str] = {}
        self._asked: dict[str, float] = {}

    def latest(self, key: str) -> BlobRef | None:
        """Return saved programs whose files all still exist."""
        found = self.known.get(key)
        if found is None:
            return None
        try:
            files = read_tree(self._blobs, found)
        except (OSError, ValueError, KeyError) as exc:
            _log.info("compiled programs are gone: %s", exc)
            return None
        return found if all(self._blobs.has(item.sha256) for item in files.values()) else None

    def ask(self, key: str, node: str) -> None:
        """Note that a machine compiled something new."""
        self._wanted[key] = node

    def due(self, nodes: Container[str]) -> list[tuple[str, str]]:
        """Return machines that should save a copy now."""
        now = time.monotonic()
        ready = [
            (key, node)
            for key, node in self._wanted.items()
            if node in nodes and now - self._asked.get(key, -1e9) >= self._every
        ]
        for key, _ in ready:
            del self._wanted[key]
            self._asked[key] = now
        return ready

    def merge(self, key: str, fresh: BlobRef) -> BlobRef:
        """Combine a new copy with the previous one, since machines compile different programs."""
        previous = self.latest(key)
        if previous is not None and previous != fresh:
            old, new = self._listing(previous), self._listing(fresh)
            combined = {**old, **new}
            if combined.keys() != new.keys() and _size(combined) <= LARGEST:
                files = [combined[path] for path in sorted(combined)]
                stored = self._blobs.put_bytes(json.dumps({"files": files}).encode())
                fresh = stored.model_copy(update={"kind": BlobKind.TREE})
        self.known[key] = fresh
        return fresh

    def _listing(self, ref: BlobRef) -> dict[str, dict[str, object]]:
        return {item["path"]: item for item in json.loads(self._blobs.read(ref.sha256))["files"]}


def _size(files: dict[str, dict[str, object]]) -> int:
    return sum(int(str(item["size"])) for item in files.values())
