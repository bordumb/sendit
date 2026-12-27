"""What went wrong, and what to do about it."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from .primitives import DomainModel


class FailureKind(StrEnum):
    """Causes that call for different responses."""

    NODE_LOST = "node_lost"
    NODE_FAULT = "node_fault"
    GPU_MEMORY = "gpu_memory"
    TIMEOUT = "timeout"
    USER_ERROR = "user_error"
    TRANSFER = "transfer"
    INVALID_OUTPUT = "invalid_output"
    PREFLIGHT = "preflight"
    BUDGET = "budget"
    CANCELLED = "cancelled"

    @property
    def blames_machine(self) -> bool:
        """Whether the machine, not the experiment, is at fault."""
        return self in (FailureKind.NODE_LOST, FailureKind.NODE_FAULT)


class Failure(DomainModel):
    """A failure with enough detail to act on."""

    kind: FailureKind = Field(strict=False)
    message: str
    traceback: str = ""


class Attempt(DomainModel):
    """Facts about the attempt that just failed."""

    retries_used: int = 0
    retries_allowed: int = 1
    was_sharing_gpu: bool = False
    had_exclusive_try: bool = False
    new_checkpoint: bool = False
    infra_restarts: int = 0


class Decision(DomainModel):
    """Whether to run again, and how."""

    retry: bool
    uses_retry: bool = False
    exclusive: bool = False
    reason: str


MAX_INFRA_RESTARTS = 20


def decide(kind: FailureKind, attempt: Attempt) -> Decision:
    """Choose the response to a failed attempt."""
    if kind.blames_machine or kind is FailureKind.TRANSFER:
        if attempt.infra_restarts >= MAX_INFRA_RESTARTS:
            return Decision(retry=False, reason="restarted too many times after machine faults")
        return Decision(retry=True, reason="the machine failed, not the job")
    has_retry = attempt.retries_used < attempt.retries_allowed
    if kind is FailureKind.GPU_MEMORY:
        if not attempt.was_sharing_gpu:
            return Decision(retry=False, reason="ran out of GPU memory while alone on the GPU")
        if attempt.had_exclusive_try or not has_retry:
            return Decision(retry=False, reason="ran out of GPU memory and no retry is left")
        return Decision(
            retry=True, uses_retry=True, exclusive=True, reason="trying again alone on a GPU"
        )
    if kind is FailureKind.TIMEOUT:
        if not attempt.new_checkpoint:
            return Decision(retry=False, reason="timed out without a new checkpoint")
        if not has_retry:
            return Decision(retry=False, reason="timed out and no retry is left")
        return Decision(retry=True, uses_retry=True, reason="resuming from the latest checkpoint")
    return Decision(retry=False, reason="retrying would give the same failure")
