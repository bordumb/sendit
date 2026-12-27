"""Copying the ledger to the store in small pieces, and restoring it from there.

Every coordinator claims a number, its epoch, with a record only one of them can create.
A piece belongs to the epoch that wrote it. What an old coordinator wrote after a newer one
took over is ignored, so two coordinators can never mix their histories.
"""

from __future__ import annotations

import gzip
import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..domain.ledger import Entry, verify_chain
from ..ports.ledger import LedgerPort
from ..ports.storage import BlobStorePort

_PIECE = re.compile(r"/pieces/(\d{8})/(\d{10})-(\d{10})\.json\.gz$")
_CLAIM = re.compile(r"/epochs/(\d{8})\.json$")
_MAX_ENTRIES = 5000


class LedgerTakenError(RuntimeError):
    """Another coordinator is using this store."""


@dataclass
class LedgerCopies:
    """Keeps the copy in the store no more than a minute behind.

    `name` identifies this ledger, since several coordinators may share one store.
    """

    name: str
    ledger: LedgerPort
    blobs: BlobStorePort
    epoch: int = 0
    shortest: float = 5.0
    longest: float = 60.0
    merge_after: int = 200
    clock: Callable[[], float] = time.monotonic
    copied: int = 0
    _pieces: int = 0
    _last: float = -1e9
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def claim(self) -> int:
        """Take charge with a number higher than anyone has used."""
        mark = uuid.uuid4().hex
        while True:
            top = max(read_claims(self.blobs, self.name), default=0)
            epoch = self.ledger.claim_epoch(top)
            size = self._size()
            claim = json.dumps({"from": size, "by": mark}).encode()
            name = f"ledger/{self.name}/epochs/{epoch:08d}.json"
            made = self.blobs.put_record(name, claim, only_if_absent=True)
            if made or self.blobs.get_record(name) == claim:
                self.epoch = epoch
                return epoch

    def _size(self) -> int:
        return max((entry.seq for entry in self.ledger.entries(after=self.copied)), default=0)

    def due(self, *, committed: bool) -> bool:
        """Whether it is time for another copy."""
        waited = self.clock() - self._last
        return waited >= (self.shortest if committed else self.longest)

    def copy(self) -> int:
        """Send every entry the store does not have. Returns how many were sent."""
        with self._lock:
            self._last = self.clock()
            sent = 0
            while entries := self._some():
                self._send(entries)
                self.copied = entries[-1].seq
                sent += len(entries)
                self._pieces += 1
            if self._pieces >= self.merge_after:
                self._merge()
            return sent

    def _some(self) -> list[Entry]:
        found: list[Entry] = []
        for entry in self.ledger.entries(after=self.copied):
            found.append(entry)
            if len(found) >= _MAX_ENTRIES:
                break
        return found

    def _send(self, entries: list[Entry]) -> None:
        data = json.dumps([entry.model_dump(mode="json") for entry in entries]).encode()
        span = f"{entries[0].seq:010d}-{entries[-1].seq:010d}"
        name = f"ledger/{self.name}/pieces/{self.epoch:08d}/{span}.json.gz"
        self.blobs.put_record(name, gzip.compress(data, 6))

    def _merge(self) -> None:
        """Write everything so far as a few large pieces, so restoring stays quick."""
        batch: list[Entry] = []
        for entry in self.ledger.entries():
            batch.append(entry)
            if len(batch) >= _MAX_ENTRIES:
                self._send(batch)
                batch = []
        if batch:
            self._send(batch)
        self._pieces = 0


def read_claims(blobs: BlobStorePort, name: str) -> dict[int, int]:
    """Return, for each epoch, how many entries existed when it began."""
    found: dict[int, int] = {}
    for record in blobs.list_records(f"ledger/{name}/epochs/"):
        if match := _CLAIM.search(record):
            found[int(match[1])] = json.loads(blobs.get_record(record) or b"{}")["from"]
    return found


def read_copy(blobs: BlobStorePort, name: str) -> list[Entry]:
    """Read the newest history from the store and check every link of its chain.

    Raises:
        BrokenChainError: If a piece is missing or was changed.
    """
    claims = read_claims(blobs, name)
    pieces: dict[int, list[tuple[int, int, str]]] = {}
    for record in blobs.list_records(f"ledger/{name}/pieces/"):
        if match := _PIECE.search(record):
            pieces.setdefault(int(match[1]), []).append((int(match[2]), int(match[3]), record))
    epochs = sorted(pieces)
    entries: list[Entry] = []
    for epoch in epochs:
        later = [start for other, start in claims.items() if other > epoch]
        limit = min(later, default=1 << 62)
        options = sorted(pieces[epoch], key=lambda piece: (piece[0], -piece[1]))
        while True:
            have = len(entries)
            useful = [p for p in options if p[0] <= have + 1 and p[1] > have]
            if not useful or have >= limit:
                break
            _, _, record = max(useful, key=lambda piece: piece[1])
            text = gzip.decompress(blobs.get_record(record) or b"")
            raw: list[dict[str, Any]] = json.loads(text)
            entries += [Entry.model_validate(item) for item in raw if have < item["seq"] <= limit]
    verify_chain(entries)
    return entries
