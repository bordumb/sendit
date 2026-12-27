"""An append-only ledger in one SQLite file."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ...domain.ledger import GENESIS, SYSTEM, Actor, Entry, EntryType

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    seq INTEGER PRIMARY KEY,
    time REAL NOT NULL,
    type TEXT NOT NULL,
    study TEXT NOT NULL,
    run TEXT NOT NULL,
    actor TEXT NOT NULL,
    data TEXT NOT NULL,
    prev TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_run ON entries (run, seq);
CREATE INDEX IF NOT EXISTS entries_study ON entries (study, seq);
CREATE TRIGGER IF NOT EXISTS no_edit BEFORE UPDATE ON entries
    BEGIN SELECT RAISE(ABORT, 'ledger entries cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON entries
    BEGIN SELECT RAISE(ABORT, 'ledger entries cannot be deleted'); END;
CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY,
    run TEXT NOT NULL,
    job_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS logs_run ON logs (run, id);
CREATE TABLE IF NOT EXISTS notes (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
"""


class SqliteLedger:
    """Safe to share between threads and between processes on one machine."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        """Open or create the ledger."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._clock = clock
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        path.chmod(0o600)
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = FULL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        """Close the file."""
        with self._lock:
            self._db.close()

    def append(
        self,
        type: EntryType,
        data: dict[str, Any],
        *,
        study: str = "",
        run: str = "",
        actor: Actor = SYSTEM,
    ) -> Entry:
        """Add one entry, chained to the last one."""
        # Going through JSON first means the stored text and the hash always agree.
        clean = json.loads(json.dumps(data, allow_nan=False))
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    "SELECT seq, hash FROM entries ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                seq, prev = (row[0] + 1, row[1]) if row else (1, GENESIS)
                fields = {
                    "seq": seq,
                    "time": self._clock(),
                    "type": type.value,
                    "study": study,
                    "run": run,
                    "actor": actor.model_dump(mode="json"),
                    "data": clean,
                    "prev": prev,
                }
                sealed = Entry.seal(fields)
                self._db.execute(
                    "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        seq,
                        fields["time"],
                        type.value,
                        study,
                        run,
                        json.dumps(fields["actor"], sort_keys=True),
                        json.dumps(clean, sort_keys=True),
                        prev,
                        sealed,
                    ),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return Entry.model_validate({**fields, "hash": sealed})

    def load(self, entries: Iterable[Entry]) -> None:
        """Fill an empty ledger with entries restored from a copy.

        Raises:
            ValueError: If the ledger already has entries.
        """
        rows = [
            (
                *(entry.seq, entry.time, entry.type.value, entry.study, entry.run),
                json.dumps(entry.actor.model_dump(mode="json"), sort_keys=True),
                json.dumps(entry.data, sort_keys=True),
                *(entry.prev, entry.hash),
            )
            for entry in entries
        ]
        with self._lock:
            if self._db.execute("SELECT 1 FROM entries LIMIT 1").fetchone():
                raise ValueError("this ledger is not empty")
            self._db.execute("BEGIN IMMEDIATE")
            self._db.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self._db.execute("COMMIT")

    def entries(
        self,
        *,
        study: str | None = None,
        run: str | None = None,
        types: Iterable[EntryType] | None = None,
        after: int = 0,
    ) -> Iterator[Entry]:
        """Read entries in order."""
        where: list[str] = ["seq > ?"]
        values: list[Any] = [after]
        if study is not None:
            where.append("study = ?")
            values.append(study)
        if run is not None:
            where.append("run = ?")
            values.append(run)
        if types is not None:
            names = [item.value for item in types]
            where.append(f"type IN ({', '.join('?' * len(names))})")
            values.extend(names)
        query = f"SELECT * FROM entries WHERE {' AND '.join(where)} ORDER BY seq"
        with self._lock:
            rows = self._db.execute(query, values).fetchall()
        for seq, at, kind, study_, run_, actor, data, prev, sealed in rows:
            yield Entry.model_validate(
                {
                    "seq": seq,
                    "time": at,
                    "type": kind,
                    "study": study_,
                    "run": run_,
                    "actor": json.loads(actor),
                    "data": json.loads(data),
                    "prev": prev,
                    "hash": sealed,
                }
            )

    def tail(self, count: int) -> list[Entry]:
        """Return the newest entries, oldest first."""
        with self._lock:
            row = self._db.execute("SELECT MAX(seq) FROM entries").fetchone()
        return list(self.entries(after=max(0, (row[0] or 0) - count)))

    def claim_epoch(self, at_least: int = 0) -> int:
        """Raise and return the number that says which coordinator is in charge."""
        with self._lock:
            current = self.get_cursor("epoch")
            epoch = max(current, at_least) + 1
            self.set_cursor("epoch", epoch)
            return epoch

    def get_cursor(self, name: str) -> int:
        """Return a remembered number, or zero."""
        with self._lock:
            row = self._db.execute("SELECT value FROM notes WHERE name = ?", (name,)).fetchone()
        return row[0] if row else 0

    def set_cursor(self, name: str, value: int) -> None:
        """Remember a number."""
        with self._lock:
            self._db.execute(
                "INSERT INTO notes VALUES (?, ?) "
                "ON CONFLICT (name) DO UPDATE SET value = excluded.value",
                (name, value),
            )

    def append_log(self, run: str, job_id: str, attempt: int, text: str) -> None:
        """Keep live log text."""
        with self._lock:
            self._db.execute(
                "INSERT INTO logs (run, job_id, attempt, text) VALUES (?, ?, ?, ?)",
                (run, job_id, attempt, text),
            )

    def read_log(
        self, run: str, job_id: str | None = None, after: int = 0
    ) -> list[tuple[int, str, int, str]]:
        """Return `(position, job_id, attempt, text)` rows."""
        query = "SELECT id, job_id, attempt, text FROM logs WHERE run = ? AND id > ?"
        values: list[Any] = [run, after]
        if job_id is not None:
            query += " AND job_id = ?"
            values.append(job_id)
        with self._lock:
            return self._db.execute(query + " ORDER BY id LIMIT 5000", values).fetchall()

    def snapshot(self, path: Path) -> None:
        """Write a consistent copy without the live logs."""
        path.unlink(missing_ok=True)
        with self._lock:
            copy = sqlite3.connect(path)
            try:
                self._db.backup(copy)
                copy.execute("DELETE FROM logs")
                copy.commit()
            finally:
                copy.close()
