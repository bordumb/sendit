"""Getting machines, and talking to the agents on them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any, Protocol

from pydantic import Field

from ..domain.primitives import DomainModel, NodeName
from ..domain.study import Environment
from ..domain.target import Target
from ..domain.wire import AgentEvent, AgentHello


class NodeState(StrEnum):
    """Where a machine is in its life."""

    PENDING = "pending"
    READY = "ready"
    GONE = "gone"
    FAILED = "failed"


class NodeReport(DomainModel):
    """What a provider says about one machine."""

    name: NodeName
    state: NodeState = Field(strict=False)
    connect: tuple[str, ...] = ()
    address: str = "127.0.0.1"
    hourly_usd: float | None = None
    reference: str = ""
    detail: str = ""


class NodeRequest(DomainModel):
    """A request for machines whose names are already in the ledger."""

    names: tuple[NodeName, ...]
    owner: str
    run: str
    target: Target
    lease_seconds: float
    environment: Environment = Environment()


class Protections(DomainModel):
    """Which ways of stopping a machine are active, and what a provider can enforce."""

    paid: bool
    provider_timer: bool
    provider_timer_note: str = ""
    enforces_isolation: bool = False
    shared_store: bool = False


class NoStockError(RuntimeError):
    """The provider has none of these machines right now, and created nothing for them."""

    def __init__(self, names: Sequence[str], detail: str = "") -> None:
        """Say which of the requested machines were not created."""
        super().__init__(detail or "out of stock")
        self.names = tuple(names)


class AllocationPort(Protocol):
    """Gets machines with an agent running on them. Clouds and queues look the same."""

    def protections(self, target: Target) -> Protections:
        """Say what this provider can and cannot enforce."""
        ...

    def request(self, request: NodeRequest) -> None:
        """Ask for machines and return without waiting. Repeating a name is harmless.

        The target always names one exact machine size.

        Raises:
            NoStockError: Names the machines that could not be created. Others were.
        """
        ...

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on machines. A missing name counts as gone."""
        ...

    def release(self, names: Sequence[str]) -> None:
        """Ask for machines to be deleted. Repeating is harmless."""
        ...

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List every machine whose name starts with `prefix`, whoever asked for it."""
        ...


class LinkError(ConnectionError):
    """The agent cannot be reached, or refused an order."""


class StaleCoordinatorError(LinkError):
    """A newer coordinator is in charge of this machine."""


class NodeLink(Protocol):
    """An open conversation with one agent."""

    @property
    def hello(self) -> AgentHello:
        """What the agent said when we connected."""
        ...

    @property
    def last_heard(self) -> float:
        """When the agent last said anything, on the monotonic clock."""
        ...

    @property
    def lost(self) -> bool:
        """Whether the connection has ended."""
        ...

    @property
    def replaced(self) -> bool:
        """Whether the agent now answers to a newer coordinator."""
        ...

    @property
    def lease_left(self) -> float:
        """Seconds left on the agent's own clock."""
        ...

    def call(self, op: str, args: dict[str, Any] | None = None, timeout: float = 60.0) -> Any:
        """Send an order and wait for the agent to accept it."""
        ...

    def events(self) -> list[AgentEvent]:
        """Take the events that arrived since the last call."""
        ...

    def close(self) -> None:
        """Hang up. The agent carries on."""
        ...


class NodeLinkPort(Protocol):
    """Opens conversations with agents."""

    def open(self, node: NodeReport, *, epoch: int, since: int) -> NodeLink:
        """Connect, claim the machine with `epoch`, and replay events after `since`."""
        ...


type Clock = Callable[[], float]
