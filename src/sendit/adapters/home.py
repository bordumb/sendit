"""The folder where a coordinator keeps its ledger, keys and machines."""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import subprocess
from pathlib import Path
from typing import Any

from .agent.binary import agent_binary
from .files import create_only, write_atomic


class HomeBusyError(RuntimeError):
    """Another coordinator is already using this folder."""


class Home:
    """Paths inside one coordinator's folder, which only its owner can read."""

    def __init__(self, root: Path) -> None:
        """Create the folder if needed."""
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ledger = self.root / "ledger.db"
        self.keys = self.root / "sealed-keys.json"
        self.store = self.root / "store"
        self.nodes = self.root / "nodes"
        self.providers = self.root / "providers"
        self.door = self.root / "coordinator.json"
        self.log = self.root / "coordinator.log"
        self.drafts = self.root / "drafts"
        self._lock: int | None = None

    @classmethod
    def default(cls, project: Path) -> Home:
        """Use `$SENDIT_HOME`, or a folder in the project that git ignores by itself."""
        if chosen := os.environ.get("SENDIT_HOME"):
            return cls(Path(chosen))
        home = cls(project / ".sendit")
        create_only(home.root / ".gitignore", b"*\n")
        return home

    @property
    def id(self) -> str:
        """A short name for this ledger that no other ledger shares."""
        path = self.root / "id"
        create_only(path, secrets.token_hex(4).encode())
        return path.read_text().strip()

    def vault_key(self) -> str:
        """Return the key that protects private files in the store, making it once."""
        path = self.root / "vault.key"
        if not path.exists():
            made = subprocess.run([agent_binary(), "key"], capture_output=True, check=True)
            create_only(path, made.stdout.strip(), mode=0o600)
        return path.read_text().strip()

    def set_vault_key(self, key: str) -> None:
        """Use the key another coordinator of this ledger used."""
        write_atomic(self.root / "vault.key", key.encode(), mode=0o600)

    def adopt(self, name: str) -> None:
        """Take over another ledger's name, before restoring its copy."""
        write_atomic(self.root / "id", name.encode())

    def lock(self) -> None:
        """Make sure only one coordinator uses this folder.

        Raises:
            HomeBusyError: If one is already running.
        """
        handle = os.open(self.root / "lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(handle)
            raise HomeBusyError(f"a coordinator already runs in {self.root}") from exc
        self._lock = handle

    def busy(self) -> bool:
        """Whether a coordinator is using this folder right now."""
        if self._lock is not None:
            return True
        handle = os.open(self.root / "lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(handle)
        return False

    def unlock(self) -> None:
        """Let another coordinator use this folder."""
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    def open_door(self, **facts: Any) -> None:
        """Say how to reach the running coordinator. Only this user can read it."""
        write_atomic(self.door, json.dumps(facts).encode(), mode=0o600)

    def read_door(self) -> dict[str, Any] | None:
        """Return how to reach the coordinator, if one left word."""
        try:
            return json.loads(self.door.read_text())
        except (FileNotFoundError, ValueError):
            return None
