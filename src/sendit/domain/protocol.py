"""Structured failures, request-pinned wire protocol frames, and job outcomes."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, TypeAdapter

from .graph import Artifact, WorkUnit
from .primitives import DomainModel, JobKey, Label
from .staging import SidecarReceipt

MAX_WIRE_FRAME_BYTES = 64 * 1024 * 1024


class FailureKind(StrEnum):
    """Machine-readable classification of application and infrastructure failures."""

    REJECTED = "rejected"
    EXECUTION = "execution"
    TRANSPORT = "transport"
    TIMEOUT = "timeout"
    PROTOCOL = "protocol"
    VALIDATION = "validation"
    STORAGE = "storage"
    PREFLIGHT = "preflight"
    TEARDOWN = "teardown"

    @property
    def is_transient(self) -> bool:
        """Return True if failures of this kind are eligible for bounded retry."""
        return self in (FailureKind.TRANSPORT, FailureKind.TIMEOUT)


class Failure(DomainModel):
    """Serializable error payload preserving origin kind, code, and exception class."""

    kind: FailureKind
    code: Label
    detail: str
    cause: str


class JobError(Exception):
    """Typed exception wrapping a structured `Failure` across port boundaries."""

    def __init__(self, failure: Failure) -> None:
        """Initialize `JobError` from a validated `Failure` record.

        Args:
            failure: Structured failure details.
        """
        super().__init__(failure.detail)
        self.failure = failure

    @classmethod
    def capture(cls, kind: FailureKind, code: str, exc: BaseException) -> JobError:
        """Wrap an arbitrary exception into a categorized `JobError`.

        Args:
            kind: Failure category determining retry and reporting semantics.
            code: Concise machine-readable failure code.
            exc: Underlying exception instance.

        Returns:
            `JobError` carrying the captured `Failure`.
        """
        return cls(
            Failure(
                kind=kind,
                code=code,
                detail=str(exc) or type(exc).__name__,
                cause=type(exc).__name__,
            )
        )


class RequestFrame(DomainModel):
    """Single-line JSON request sent over stdin to a subprocess or remote worker."""

    token: UUID
    work: WorkUnit


class ProgressFrame(DomainModel):
    """Non-terminal progress frame streamed from a running worker."""

    token: UUID
    kind: Literal["progress"] = "progress"
    data: bytes


class ResultFrame(DomainModel):
    """Terminal success frame carrying primary output bytes and sidecar metadata."""

    token: UUID
    kind: Literal["result"] = "result"
    data: bytes
    sidecars: tuple[SidecarReceipt, ...] = ()


class RejectionFrame(DomainModel):
    """Terminal failure frame returned when a worker catches an error cleanly."""

    token: UUID
    kind: Literal["failure"] = "failure"
    failure: Failure


type WireFrame = ProgressFrame | ResultFrame | RejectionFrame
WIRE_FRAME_ADAPTER: TypeAdapter[WireFrame] = TypeAdapter(
    Annotated[WireFrame, Field(discriminator="kind")]
)


class CompletedOutcome(DomainModel):
    """Terminal job outcome representing a validated and committed result.

    An `attempts` count of `0` indicates restoration from a prior durable commit.
    """

    status: Literal["completed"] = "completed"
    job_key: JobKey
    artifact: Artifact
    sidecars: tuple[SidecarReceipt, ...] = ()
    attempts: int = Field(ge=0)


class FailedOutcome(DomainModel):
    """Terminal job outcome representing an unrecoverable or retry-exhausted error."""

    status: Literal["failed"] = "failed"
    job_key: JobKey
    failure: Failure
    attempts: int = Field(ge=0)


class BlockedOutcome(DomainModel):
    """Terminal job outcome when one or more upstream parent dependencies failed."""

    status: Literal["blocked"] = "blocked"
    job_key: JobKey
    failed_parents: tuple[JobKey, ...] = Field(min_length=1)


type JobOutcome = Annotated[
    CompletedOutcome | FailedOutcome | BlockedOutcome, Field(discriminator="status")
]
