"""Ledger entries, each one chained to the entry before it."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Any

from pydantic import Field

from .primitives import DomainModel, Sha256, canonical_digest

GENESIS = "0" * 64


class EntryType(StrEnum):
    """Every kind of fact the ledger can hold."""

    COORDINATOR_STARTED = "coordinator_started"
    RUN_SUBMITTED = "run_submitted"
    JOBS_ADDED = "jobs_added"
    JOB_REUSED = "job_reused"
    ATTEMPT_STARTED = "attempt_started"
    ATTEMPT_FAILED = "attempt_failed"
    RANK_DONE = "rank_done"
    CHECKPOINT = "checkpoint"
    METRICS = "metrics"
    JOB_DONE = "job_done"
    JOB_FAILED = "job_failed"
    JOB_CANCELLED = "job_cancelled"
    NONDETERMINISM = "nondeterminism"
    DATA_READ = "data_read"
    DATA_SEALED = "data_sealed"
    DATA_UNSEALED = "data_unsealed"
    NODE_REQUESTED = "node_requested"
    NODE_READY = "node_ready"
    NODE_REJECTED = "node_rejected"
    NODE_QUARANTINED = "node_quarantined"
    NODE_LOST = "node_lost"
    NODE_RELEASED = "node_released"
    LEASE_RENEWED = "lease_renewed"
    BUDGET_WARNING = "budget_warning"
    BUDGET_DRAIN = "budget_drain"
    CANCEL_REQUESTED = "cancel_requested"
    RUN_FINISHED = "run_finished"
    STRAY_RELEASED = "stray_released"
    PLAN_DRAFTED = "plan_drafted"
    PLAN_FROZEN = "plan_frozen"
    PLAN_AMENDED = "plan_amended"
    PLAN_ANCHORED = "plan_anchored"
    PEEKED = "peeked"
    CHECKS_RUN = "checks_run"
    AUDITED = "audited"
    LABEL_REPLY = "label_reply"
    COMPILED_SAVED = "compiled_saved"
    FILES_DELETED = "files_deleted"
    REFUSED = "refused"
    TOKEN_CREATED = "token_created"
    TOKEN_REVOKED = "token_revoked"


class Actor(DomainModel):
    """Who caused an entry."""

    name: str
    kind: str = "person"
    token: str | None = None


SYSTEM = Actor(name="sendit", kind="system")


class Entry(DomainModel):
    """One fact, in order, with the hash of the fact before it."""

    seq: int = Field(ge=1)
    time: float
    type: EntryType = Field(strict=False)
    study: str = ""
    run: str = ""
    actor: Actor = SYSTEM
    data: dict[str, Any] = Field(default_factory=dict)
    prev: Sha256
    hash: Sha256

    @staticmethod
    def seal(fields: dict[str, Any]) -> str:
        """Hash an entry's content together with the previous hash."""
        return canonical_digest(fields)

    def content(self) -> dict[str, Any]:
        """Return the hashed fields."""
        fields = self.model_dump(mode="json")
        fields.pop("hash")
        return fields


class BrokenChainError(ValueError):
    """An old ledger entry was edited, removed or reordered."""


def verify_chain(entries: Iterable[Entry]) -> str:
    """Check every link and return the last hash.

    Raises:
        BrokenChainError: At the first entry that does not match.
    """
    previous, expected = GENESIS, 1
    for entry in entries:
        if entry.seq != expected or entry.prev != previous:
            raise BrokenChainError(f"ledger entry {expected} is missing or out of order")
        if Entry.seal(entry.content()) != entry.hash:
            raise BrokenChainError(f"ledger entry {entry.seq} was changed after it was written")
        previous, expected = entry.hash, expected + 1
    return previous
