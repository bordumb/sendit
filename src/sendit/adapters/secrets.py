"""Finding credentials by reference and holding run secrets in memory."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path

from ..domain.jobs import BlobRef
from .dotenv import read_dotenv
from .files import write_atomic

SCHEMES = ("env", "keychain", "file", "command")
WORDS = ("ssh-agent", "ambient")


class CredentialError(ValueError):
    """A credential reference is wrong or has no value."""


def check_reference(reference: str) -> str:
    """Accept only references, so that no file ever holds a secret itself."""
    scheme, sep, rest = reference.partition(":")
    if reference in WORDS or (sep and scheme in SCHEMES and rest):
        return reference
    raise CredentialError(
        "this looks like a credential itself, not a reference to one. Put the value in an "
        'environment variable and write credential = "env:NAME", or use keychain:NAME, '
        "file:PATH, command:NAME, ssh-agent or ambient"
    )


class Credentials:
    """Resolves references when they are needed, never before."""

    def __init__(
        self, helpers: Mapping[str, Iterable[str]] | None = None, *, env_root: Path | None = None
    ) -> None:
        """Remember the configured helper commands and optional `.env` search root."""
        self._helpers = {name: tuple(words) for name, words in (helpers or {}).items()}
        self._env_root = env_root

    @property
    def env_root(self) -> Path | None:
        """Directory from which `.env` fallback lookup starts."""
        return self._env_root

    def resolve(self, reference: str) -> str:
        """Return the value behind a reference.

        Raises:
            CredentialError: If there is no value. The message never includes a value.
        """
        check_reference(reference)
        if reference in WORDS:
            return reference
        scheme, _, name = reference.partition(":")
        value = {
            "env": self._from_env,
            "keychain": self._from_keychain,
            "file": self._from_file,
            "command": self._from_command,
        }[scheme](name)
        if not value:
            raise CredentialError(f"{reference} is empty")
        return value

    def _from_env(self, name: str) -> str:
        if name in os.environ and os.environ[name].strip():
            return os.environ[name].strip()
        if self._env_root is not None:
            found = read_dotenv(self._env_root).get(name, "").strip()
            if found:
                return found
        raise CredentialError(
            f"the environment variable {name} is not set (export it or put {name}=... in .env)"
        )

    def _from_file(self, name: str) -> str:
        path = Path(name).expanduser()
        if not path.is_file():
            raise CredentialError(f"{path} does not exist")
        if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise CredentialError(f"{path} can be read by others. Run: chmod 600 {path}")
        return path.read_text().strip()

    def _from_keychain(self, name: str) -> str:
        if sys.platform == "darwin":
            command = ["security", "find-generic-password", "-s", name, "-w"]
        elif shutil.which("secret-tool"):
            command = ["secret-tool", "lookup", "service", name]
        else:
            raise CredentialError("no system keychain was found here. Use env: or file: instead")
        return self._run(command, f"the keychain has no entry called {name!r}")

    def _from_command(self, name: str) -> str:
        if name not in self._helpers:
            raise CredentialError(f"no helper called {name!r} under [helpers] in sendit.toml")
        return self._run(list(self._helpers[name]), f"the helper {name!r} failed")

    @staticmethod
    def _run(command: list[str], problem: str) -> str:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            raise CredentialError(problem)
        return done.stdout.strip()


class MemoryVault:
    """Run secrets, kept in memory and nowhere else."""

    def __init__(self) -> None:
        """Start empty."""
        self._values: dict[str, dict[str, str]] = {}
        self._lock = threading.Lock()

    def put(self, run: str, values: Mapping[str, str]) -> None:
        """Remember values for one run."""
        with self._lock:
            self._values.setdefault(run, {}).update(values)

    def get(self, run: str, names: Iterable[str]) -> dict[str, str]:
        """Return the values that are known."""
        with self._lock:
            known = self._values.get(run, {})
            return {name: known[name] for name in names if name in known}

    def missing(self, run: str, names: Iterable[str]) -> list[str]:
        """List names with no value, for example after a coordinator restart."""
        known = self.get(run, names)
        return [name for name in names if name not in known]


class SealedFiles:
    """Keeps the keys of encrypted test data in one private file beside the ledger."""

    def __init__(self, path: Path) -> None:
        """Remember where keys live."""
        self._path = path
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict[str, object]]:
        return json.loads(self._path.read_text()) if self._path.is_file() else {}

    def keep(self, sha256: str, key: str, blob: BlobRef) -> None:
        """Remember a key. A key already here is never replaced."""
        with self._lock:
            keys = self._load()
            if sha256 not in keys:
                keys[sha256] = {"key": key, "blob": blob.model_dump(mode="json")}
                self._path.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(self._path, json.dumps(keys).encode(), mode=0o600)

    def encrypted(self, sha256: str) -> BlobRef | None:
        """Return the encrypted copy of a sealed file."""
        found = self._load().get(sha256)
        return None if found is None else BlobRef.model_validate(found["blob"])

    def key(self, sha256: str) -> str:
        """Return the key for one sealed file."""
        found = self._load().get(sha256)
        if found is None:
            raise CredentialError("the key for this sealed data is not on this coordinator")
        return str(found["key"])


_WORD = re.compile(r"[^a-z0-9-]+")


def owner_name(raw: str) -> str:
    """Turn a user name into something every provider accepts in a machine name."""
    return _WORD.sub("-", raw.lower()).strip("-")[:16] or "someone"
