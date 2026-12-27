"""The permanent record of everything that happened."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

from ..domain.ledger import SYSTEM, Actor, Entry, EntryType


class LedgerPort(Protocol):
    """Append facts and read them back in order. Nothing can be edited."""

    def append(
        self,
        type: EntryType,
        data: dict[str, Any],
        *,
        study: str = "",
        run: str = "",
        actor: Actor = SYSTEM,
    ) -> Entry:
        """Add one entry and return it."""
        ...

    def entries(
        self,
        *,
        study: str | None = None,
        run: str | None = None,
        types: Iterable[EntryType] | None = None,
        after: int = 0,
    ) -> Iterator[Entry]:
        """Read entries in order."""
        ...

    def claim_epoch(self, at_least: int = 0) -> int:
        """Raise and return the number that says which coordinator is in charge."""
        ...

    def append_log(self, run: str, job_id: str, attempt: int, text: str) -> None:
        """Keep live log text. Logs are not part of the chain."""
        ...

    def read_log(
        self, run: str, job_id: str | None = None, after: int = 0
    ) -> list[tuple[int, str, int, str]]:
        """Return `(position, job_id, attempt, text)` rows."""
        ...

    def tail(self, count: int) -> list[Entry]:
        """Return the newest entries, oldest first."""
        ...

    def get_cursor(self, name: str) -> int:
        """Return the last agent event handled for a machine."""
        ...

    def set_cursor(self, name: str, value: int) -> None:
        """Remember the last agent event handled for a machine."""
        ...

    def snapshot(self, path: Path) -> None:
        """Write a consistent copy."""
        ...
