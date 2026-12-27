"""Small pieces that several providers share."""

from __future__ import annotations

from ...domain.target import Target


def hard_stop_seconds(target: Target, lease_seconds: float) -> float:
    """Return the latest moment a machine may still exist, renewals included."""
    lease = target.lease
    if lease is None:
        return lease_seconds
    rate = lease.hourly(target.node.gpus)
    if not lease.renew or not rate:
        return lease_seconds + 300
    return max(lease_seconds, lease.max_budget_usd / rate * 3600) + 300
