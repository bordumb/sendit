"""Putting an always-on coordinator somewhere."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import Field

from ..domain.primitives import DomainModel
from ..domain.settings import SenditSettings
from ..domain.target import Target


class HostSetup(DomainModel):
    """What a coordinator on a host is told when it starts. Holds no secret."""

    ledger: str
    owner: str
    settings: SenditSettings
    targets: dict[str, Target] = Field(default_factory=dict)


class HostPlan(DomainModel):
    """Everything a host must make true."""

    setup: HostSetup
    # Environment variables for the coordinator. Never printed, logged or put in a plan.
    secrets: dict[str, str] = Field(default_factory=dict, repr=False)
    # Credentials that stay references to the host's own login, by where they are used.
    ambient: tuple[str, ...] = ()


class Door(DomainModel):
    """How a client reaches a coordinator: an address, or a command that carries bytes."""

    ledger: str
    url: str | None = None
    command: tuple[str, ...] = ()
    token: str | None = Field(default=None, repr=False)


class HostState(DomainModel):
    """What a host says about its coordinator."""

    state: Literal["running", "starting", "stopped", "missing"]
    where: str
    detail: str = ""
    warnings: tuple[str, ...] = ()


class HostError(RuntimeError):
    """A host refused or failed. The message says what to do."""


class CoordinatorHostPort(Protocol):
    """Runs one coordinator, keeps it running, and gives clients a way in."""

    def outline(self, plan: HostPlan) -> list[str]:
        """Say in plain words what `ensure` creates or changes."""
        ...

    def ensure(self, plan: HostPlan) -> None:
        """Make the coordinator run with this setup. Repeating is harmless.

        Raises:
            HostError: If it cannot be started.
        """
        ...

    def describe(self) -> HostState:
        """Say whether the coordinator runs."""
        ...

    def door(self) -> Door | None:
        """Return the way in, or nothing when no coordinator was set up here."""
        ...

    def destroy(self) -> None:
        """Stop the coordinator and remove its secrets. Never deletes the only ledger copy."""
        ...
