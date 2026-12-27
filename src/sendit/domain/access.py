"""Who may do what. People and AI agents get different defaults."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from .ledger import Actor
from .primitives import DomainModel, NonNegativeFloat, Sha256


class Power(StrEnum):
    """One kind of permission."""

    READ = "read"
    RUN = "run"
    CONFIRM = "confirm"
    APPROVE = "approve"
    SEAL = "seal"
    ADMIN = "admin"


_ROLES: dict[str, frozenset[Power]] = {
    "read": frozenset({Power.READ}),
    "submit": frozenset({Power.READ, Power.RUN, Power.CONFIRM, Power.APPROVE, Power.SEAL}),
    "admin": frozenset(Power),
}
# An agent needs each of these granted by name, whatever its role.
_PEOPLE_ONLY = frozenset({Power.APPROVE, Power.SEAL})


class Grant(DomainModel):
    """What one token allows. Only the token's hash is ever stored."""

    name: str = Field(min_length=1, max_length=60)
    kind: Literal["person", "agent"] = "person"
    role: Literal["read", "submit", "admin"] = "submit"
    max_usd: NonNegativeFloat | None = None
    expires: float | None = None
    extra: tuple[Annotated[Power, Field(strict=False)], ...] = ()
    token: Sha256 | None = None

    @property
    def powers(self) -> frozenset[Power]:
        """Everything this token may do."""
        base = _ROLES[self.role]
        if self.kind == "agent":
            base -= _PEOPLE_ONLY
        return base | frozenset(Power(item) for item in self.extra)

    @property
    def actor(self) -> Actor:
        """How this token's owner is named in the ledger."""
        token = self.token[:12] if self.token else None
        return Actor(name=self.name, kind=self.kind, token=token)
