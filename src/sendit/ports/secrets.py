"""Credentials and keys, which only ever travel by name in files and records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol

from ..domain.jobs import BlobRef


class CredentialPort(Protocol):
    """Turns a reference such as `env:NAME` into its value at run time."""

    def resolve(self, reference: str) -> str:
        """Return the value."""
        ...


class SecretVault(Protocol):
    """Values for the secrets a study names, held in memory only."""

    def put(self, run: str, values: Mapping[str, str]) -> None:
        """Remember values for one run."""
        ...

    def get(self, run: str, names: Iterable[str]) -> dict[str, str]:
        """Return the values that are known."""
        ...


class SealedDataPort(Protocol):
    """Encrypted test data whose keys never leave the coordinator, except to approved jobs."""

    def keep(self, sha256: str, key: str, blob: BlobRef) -> None:
        """Remember the key and the encrypted copy of a file."""
        ...

    def encrypted(self, sha256: str) -> BlobRef | None:
        """Return the encrypted copy of a sealed file."""
        ...

    def key(self, sha256: str) -> str:
        """Return the key. The caller must have checked that the job may have it."""
        ...
