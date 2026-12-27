"""Spending arithmetic. Everything here is pure, so it can be tested exactly."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from .target import Lease

WARN_FRACTION = 0.8


@dataclass(frozen=True)
class Billed:
    """One machine's billing window. An unreleased machine is still billing."""

    hourly_usd: float
    requested_at: float
    released_at: float | None = None

    def usd(self, now: float) -> float:
        """Return the cost so far."""
        end = now if self.released_at is None else self.released_at
        return max(0.0, end - self.requested_at) * self.hourly_usd / 3600


def spent(machines: Iterable[Billed], now: float) -> float:
    """Return total spend, counting every machine until its release is confirmed."""
    return sum(machine.usd(now) for machine in machines)


class BudgetAction(StrEnum):
    """What the lease keeper should do now."""

    CONTINUE = "continue"
    WARN = "warn"
    RENEW = "renew"
    DRAIN = "drain"


def can_afford(lease: Lease, spent_usd: float, nodes: int, seconds: float) -> bool:
    """Whether running `nodes` machines for `seconds` more stays within budget."""
    extra = nodes * lease.max_hourly_usd_per_node * seconds / 3600
    return spent_usd + extra <= lease.max_budget_usd + 1e-9


def next_action(
    lease: Lease,
    *,
    spent_usd: float,
    nodes: int,
    seconds_left: float,
    drain_seconds: float,
    warned: bool,
) -> BudgetAction:
    """Choose the next budget step.

    Jobs are drained early enough to save a checkpoint before either the lease or the
    money runs out.
    """
    if not can_afford(lease, spent_usd, nodes, drain_seconds):
        return BudgetAction.DRAIN
    if seconds_left <= max(drain_seconds, lease.length * 0.2):
        if lease.renew and can_afford(lease, spent_usd, nodes, seconds_left + lease.length):
            return BudgetAction.RENEW
        if seconds_left <= drain_seconds:
            return BudgetAction.DRAIN
    if not warned and spent_usd >= WARN_FRACTION * lease.max_budget_usd:
        return BudgetAction.WARN
    return BudgetAction.CONTINUE
