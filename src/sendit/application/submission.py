"""What a client hands to a coordinator to start a run."""

from __future__ import annotations

from typing import Any, Self

from pydantic import Field, model_validator

from ..domain.jobs import BlobRef, Plan
from ..domain.ledger import Actor
from ..domain.primitives import DomainModel, Sha256
from ..domain.study import Mode, StudyDocument
from ..domain.target import Target


class EnvironmentBuild(DomainModel):
    """How a machine builds the Python environment from the lock file."""

    key: Sha256
    archive: BlobRef
    command: tuple[str, ...]
    python: str
    lock_sha256: Sha256 | None = None


class Submission(DomainModel):
    """A checked plan, with every file it needs already in the store."""

    request_id: str = Field(min_length=1, max_length=120)
    document: StudyDocument
    target: Target
    mode: Mode = Field(strict=False)
    plan: Plan
    code: dict[Sha256, BlobRef] = Field(default_factory=dict)
    python: tuple[str, ...] = ("python3",)
    environment: EnvironmentBuild | None = None
    actor: Actor
    frozen: str | None = None
    purpose: str = "run"
    facts: dict[str, Any] | None = None
    max_usd: float | None = None

    @model_validator(mode="after")
    def _honest_ids(self) -> Self:
        for job in self.plan.jobs:
            if job.identity() != job.id:
                raise ValueError(f"job {job.key} does not match its ID")
            if job.software.code not in self.code and self.document.code is not None:
                raise ValueError(f"the code for {job.key} was not uploaded")
        return self
