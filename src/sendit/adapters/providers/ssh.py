"""Machines you already own, used one run at a time."""

from __future__ import annotations

import json
import shlex
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ...domain.placement import NodeShape
from ...domain.target import Target
from ...ports.nodes import (
    NodeReport,
    NodeRequest,
    NodeState,
    NotCreatedError,
    Offer,
    Protections,
)
from ..agent.remote import (
    HOME,
    AgentStart,
    Installer,
    Reach,
    folder,
    own_machine,
    put_agent,
)
from ..files import write_atomic

_FOREVER = 10 * 365 * 86400.0


class SshProvider:
    """Hands out machines from a fixed list. `options.machines` in the target names them."""

    def __init__(
        self,
        credential: str | None,
        state: Path,
        *,
        machines: Sequence[str] = (),
        ssh: str = "ssh",
        installer: Installer | None = None,
    ) -> None:
        """Remember how to log in, and which machines every target may use."""
        self._credential = credential
        self._state = state
        self._machines = tuple(machines)
        self._ssh = ssh
        self._installer = installer or Installer()
        self._book = state / "machines.json"
        self._lock = threading.Lock()

    def protections(self, target: Target) -> Protections:
        """Your own machines cost nothing here, and only our agent is ever stopped."""
        del target
        return Protections(
            paid=False,
            provider_timer=False,
            provider_timer_note="your own machine is never switched off, only our agent stops",
        )

    # Which name uses which machine

    def _taken(self) -> dict[str, str]:
        return json.loads(self._book.read_text()) if self._book.is_file() else {}

    def _save(self, taken: dict[str, str]) -> None:
        write_atomic(self._book, json.dumps(taken).encode())

    def _addresses(self, target: Target) -> tuple[str, ...]:
        found = tuple(target.options.get("machines") or self._machines)
        if not found:
            raise ValueError('an SSH target needs [options] machines = ["me@lab-box"]')
        return found

    def _reach(self, address: str) -> Reach:
        return own_machine(address, self._credential, state=self._state, program=self._ssh)

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """Ask each machine what it has, and count those that are free."""
        addresses = self._addresses(target)
        with self._lock:
            busy = set(self._taken().values())

        def look(address: str) -> NodeShape:
            reach = self._reach(address)
            put_agent(reach)
            found = json.loads(reach.run(f"{HOME}/bin/sendit-agent probe"))
            cards = found["gpus"]
            return NodeShape(
                gpus=len(cards),
                vram_gb=min((card["memory_gb"] for card in cards), default=None),
                cpus=found["cpus"],
                memory_gb=found["memory_gb"],
                gpu_model=cards[0]["model"] if cards else None,
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            shapes = list(pool.map(look, addresses))
        # Planning with the smallest machine never promises too much.
        least = min(shapes, key=lambda shape: (shape.gpus, shape.cpus or 0))
        free = len(set(addresses) - busy)
        stock = "none" if free == 0 else "high" if free >= target.nodes else "low"
        detail = f"{free} of {len(addresses)} machines free"
        return (Offer(gpus=least.gpus, hourly_usd=0.0, stock=stock, detail=detail, shape=least),)

    def request(self, request: NodeRequest) -> None:
        """Set a free machine aside for each name.

        Raises:
            NotCreatedError: If every machine is in use.
        """
        waiting: dict[str, str] = {}
        with self._lock:
            taken = self._taken()
            for name in request.names:
                if name in taken:
                    continue
                addresses = self._addresses(request.target)
                free = [item for item in addresses if item not in taken.values()]
                if not free:
                    waiting[name] = "every machine on the list is in use"
                    continue
                taken[name] = free[0]
                leased = request.target.lease is not None
                seconds = request.lease_seconds if leased else _FOREVER
                needs_uv = request.environment.lock is not None
                self._installer.expect(name, AgentStart(seconds, needs_uv=needs_uv))
            self._save(taken)
        if waiting:
            raise NotCreatedError(sold_out=waiting)

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on machines, putting an agent on each once."""
        with self._lock:
            taken = self._taken()
        return {
            name: self._installer.report(self._report(name, taken[name]), self._reach(taken[name]))
            for name in names
            if name in taken
        }

    @staticmethod
    def _report(name: str, address: str) -> NodeReport:
        host = address.rpartition("@")[2].partition(":")[0]
        return NodeReport(
            name=name, state=NodeState.PENDING, hourly_usd=0.0, reference=address, address=host
        )

    def release(self, names: Sequence[str]) -> None:
        """Stop our agent and everything it started, delete its folder and free the machine."""
        with self._lock:
            taken = self._taken()
        for name in names:
            if name not in taken:
                continue
            where = folder(shlex.quote(name))
            find = f"""{HOME}/bin/sendit-agent status --dir "{where}" 2>/dev/null"""
            script = (
                f"number() {{ {find} | sed -n 's/.*\"pid\": *\\([0-9]*\\).*/\\1/p'; }}; "
                'p=$(number); [ -z "$p" ] || kill "$p"; '
                'for i in 1 2 3 4 5 6 7 8 9 10; do [ -z "$(number)" ] && break; sleep 0.5; done; '
                f'p=$(number); [ -z "$p" ] || kill -9 "$p"; rm -rf "{where}"'
            )
            self._reach(taken[name]).run(script)
            self._installer.forget(name)
            with self._lock:
                left = self._taken()
                left.pop(name, None)
                self._save(left)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List the machines set aside under our names."""
        with self._lock:
            taken = self._taken()
        return [self._report(n, address) for n, address in taken.items() if n.startswith(prefix)]
