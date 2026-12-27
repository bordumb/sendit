"""Finding machines nobody needs any more, and releasing them."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..domain.ledger import SYSTEM, Actor, EntryType
from ..domain.target import Target
from ..ports.ledger import LedgerPort
from ..ports.nodes import AllocationPort, NodeReport
from .state import NodeStatus, RunState

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Stray:
    """A machine that is running for no reason."""

    provider: str
    report: NodeReport

    def view(self) -> dict[str, object]:
        """Return plain data for people and programs."""
        return {
            "name": self.report.name,
            "provider": self.provider,
            "hourly_usd": self.report.hourly_usd,
            "reference": self.report.reference,
        }


def needed(runs: Iterable[RunState]) -> set[str]:
    """Name every machine an active run still counts on or is already releasing."""
    return {
        node.name
        for run in runs
        if run.active
        for node in run.nodes.values()
        if node.status is not NodeStatus.RELEASED
    }


class Reaper:
    """Compares what the providers list with what the ledger says should exist."""

    def __init__(self, ledger: LedgerPort, owner: str) -> None:
        """Only machines whose names carry this ledger's own prefix are ever touched."""
        self._ledger = ledger
        self._prefix = f"sendit-{owner}-"
        self._suspects: set[str] = set()

    def look(
        self, providers: Mapping[str, AllocationPort], runs: Iterable[RunState]
    ) -> tuple[list[Stray], dict[str, str]]:
        """Return the strays, and why any provider could not be asked."""
        # The list comes first. A machine requested after it cannot look like a stray.
        listed: list[Stray] = []
        problems: dict[str, str] = {}
        for name, provider in providers.items():
            try:
                listed += [Stray(name, item) for item in provider.list_owned(self._prefix)]
            except Exception as exc:
                problems[name] = str(exc) or type(exc).__name__
        wanted = needed(runs)
        return [stray for stray in listed if stray.report.name not in wanted], problems

    def release(
        self,
        providers: Mapping[str, AllocationPort],
        strays: Iterable[Stray],
        actor: Actor = SYSTEM,
    ) -> list[Stray]:
        """Release strays and write down each one."""
        released: list[Stray] = []
        for stray in strays:
            providers[stray.provider].release([stray.report.name])
            self._ledger.append(EntryType.STRAY_RELEASED, dict(stray.view()), actor=actor)
            released.append(stray)
        return released

    def sweep(
        self, providers: Mapping[str, AllocationPort], runs: Iterable[RunState]
    ) -> list[Stray]:
        """Release machines seen without a purpose twice in a row."""
        strays, problems = self.look(providers, runs)
        for name, text in problems.items():
            _log.warning("could not list machines at %s: %s", name, text)
        again = [stray for stray in strays if stray.report.name in self._suspects]
        self._suspects = {stray.report.name for stray in strays}
        return self.release(providers, again)


def provider_key(target: Target) -> str:
    """Name the account a target's machines live in."""
    return "/".join(filter(None, (target.backend, target.infra, target.region)))
