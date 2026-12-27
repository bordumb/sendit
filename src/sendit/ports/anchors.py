"""Publishing a plan's hash where its author cannot change it later."""

from __future__ import annotations

from typing import Any, Protocol


class AnchorError(RuntimeError):
    """The hash could not be published or checked."""


class AnchorPort(Protocol):
    """An outside service that remembers a hash and when it saw it."""

    def publish(self, name: str, digest: str) -> dict[str, Any]:
        """Publish a hash and return proof that can be checked later."""
        ...

    def check(self, digest: str, proof: dict[str, Any]) -> str:
        """Check a proof and describe it.

        Raises:
            AnchorError: If it does not prove this hash.
        """
        ...
