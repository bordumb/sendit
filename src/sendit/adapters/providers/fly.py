"""Processor-only machines on Fly.io. It rents no GPUs any more."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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
from .. import base_images
from ..agent.remote import AgentStart, Installer, Reach
from ..files import write_atomic
from ..fly import ENDPOINT, EXTRA_GB_HOUR, REGIONS, SIZES, FlyApi
from ..http import ApiError
from .common import hard_stop_seconds

IMAGE = base_images.FLY
# With `auto_destroy`, Fly.io deletes the machine when this process ends.
_MAIN = (
    'until [ -e "$HOME/.sendit/leave" ] || [ "$(date +%s)" -ge "$SENDIT_HARD_STOP" ]; '
    "do sleep 5; done"
)
_LEAVE = 'mkdir -p "$HOME/.sendit" && touch "$HOME/.sendit/leave"'
_PRELUDE = 'export HOME="${HOME:-/root}" PATH="/usr/local/sbin:/usr/local/bin:$PATH"; '
_GONE = ("destroying", "destroyed")
_FULL = ("insufficient_capacity", "could not find a candidate host", "no capacity", "insufficient")
# The token is read from a private file, so it never shows in a process list.
_FLY = 'FLY_ACCESS_TOKEN="$(cat "$1")"; export FLY_ACCESS_TOKEN; shift; exec "$@"'


type _Size = tuple[str, int, int, float]


def _most_memory(kind: str, cpus: int) -> int:
    return cpus * (2048 if kind == "shared" else 8192)


def _with_memory(size: _Size, gigabytes: float) -> _Size | None:
    """Return a size with more memory and its new price, or None if it cannot have that much."""
    kind, cpus, memory, price = size
    step = 256 if kind == "shared" else 1024
    wanted = max(memory, -(-int(gigabytes * 1024) // step) * step)
    if wanted > _most_memory(kind, cpus):
        return None
    return kind, cpus, wanted, price + (wanted - memory) / 1024 * EXTRA_GB_HOUR


class FlyProvider:
    """Rents machines inside one app that holds nothing but jobs."""

    def __init__(
        self,
        credential: str,
        state: Path,
        *,
        app: str = "",
        organization: str = "personal",
        endpoint: str = ENDPOINT,
        fly: str = "fly",
        installer: Installer | None = None,
        pause: float = 1.0,
        patience: float = 1.0,
    ) -> None:
        """Connect to one organization.

        Raises:
            ValueError: If no app name was chosen. Names are shared by all of Fly.io.
        """
        if not app:
            raise ValueError(
                'choose an app for jobs only: [providers.fly] options = { app = "my-jobs" }'
            )
        self._api = FlyApi(credential, endpoint=endpoint, pause=pause, patience=patience)
        self._app = app
        self._organization = organization
        self._fly = fly
        self._installer = installer or Installer()
        self._token = state / "token"
        write_atomic(self._token, credential.encode(), mode=0o600)

    def protections(self, target: Target) -> Protections:
        """Fly.io has no lifetime setting, so the machine's own main process keeps the time."""
        del target
        return Protections(
            paid=True,
            provider_timer=False,
            provider_timer_note="Fly.io has no timer. The machine's main process ends on time",
        )

    @staticmethod
    def _size(target: Target) -> _Size:
        """Return kind, processors, memory in MB, and dollars an hour."""
        node = target.node
        if node.gpus or node.gpu:
            raise ValueError("Fly.io has no GPUs. Use another backend for this target")
        if node.size is not None:
            name = node.size.replace("-cpu-", "-")
            if name not in SIZES:
                raise ValueError(f"unknown Fly.io size {node.size!r}. Known: {', '.join(SIZES)}")
            choices = [SIZES[name]]
        else:
            choices = [size for size in SIZES.values() if size[1] >= (node.cpus or 1)]
            if not choices:
                raise ValueError("the largest Fly.io machine here has 16 processors")
        able = [size for choice in choices if (size := _with_memory(choice, node.memory_gb or 0))]
        if not able:
            biggest = max(choices, key=lambda size: _most_memory(size[0], size[1]))
            kind, cpus = biggest[:2]
            most = _most_memory(kind, cpus) // 1024
            raise ValueError(
                f"{cpus} {kind} processors can have {most} GB at most, not {node.memory_gb:g} GB"
            )
        return min(able, key=lambda size: size[3])

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """Report the list price. Fly.io does not say what is in stock."""
        _, cpus, memory, price = self._size(target)
        region = target.region or "iad"
        factor = REGIONS.get(region)
        shape = NodeShape(gpus=0, vram_gb=None, cpus=cpus, memory_gb=memory / 1024, gpu_model=None)
        hourly = None if factor is None else round(price * factor, 4)
        return (Offer(gpus=0, hourly_usd=hourly, detail=region, shape=shape),)

    def request(self, request: NodeRequest) -> None:
        """Create a machine for each name.

        Raises:
            NotCreatedError: Gives a reason for each machine that was not created.
        """
        self._api.ensure_app(self._app, self._organization)
        there = {machine["name"] for machine in self._machines()}
        refused: dict[str, str] = {}
        sold_out: dict[str, str] = {}
        needs_uv = request.environment.lock is not None
        for name in request.names:
            start = AgentStart(request.lease_seconds, _LEAVE, needs_uv)
            self._installer.expect(name, start)

        def create(name: str) -> None:
            try:
                self._create(name, request)
            except ApiError as exc:
                if exc.status == 409 and "unique machine name" in exc.detail:
                    return
                full = exc.status in (409, 412, 422) and any(t in exc.detail for t in _FULL)
                (sold_out if full else refused)[name] = exc.detail

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(create, [name for name in request.names if name not in there]))
        if refused or sold_out:
            raise NotCreatedError(refused, sold_out)

    def _create(self, name: str, request: NodeRequest) -> None:
        kind, cpus, memory, _ = self._size(request.target)
        stop = int(time.time() + hard_stop_seconds(request.target, request.lease_seconds))
        config = {
            "image": request.environment.image or IMAGE,
            "guest": {"cpu_kind": kind, "cpus": cpus, "memory_mb": memory},
            "env": {"SENDIT_HARD_STOP": str(stop), "HOME": "/root"},
            "init": {"exec": ["bash", "-c", _MAIN]},
            "restart": {"policy": "no"},
            "auto_destroy": True,
            "metadata": {"sendit": "job"},
        }
        body = {"name": name, "region": request.target.region or "iad", "config": config}
        self._api.call("POST", f"/apps/{self._app}/machines", {**body, "skip_secrets": True})

    def _machines(self) -> list[dict[str, Any]]:
        found = self._api.find(f"/apps/{self._app}/machines") or []
        return [machine for machine in found if machine["state"] not in _GONE]

    def _report(self, machine: dict[str, Any]) -> NodeReport:
        guest = (machine.get("config") or machine.get("incomplete_config") or {}).get("guest") or {}
        price = None
        for kind, cpus, memory, hourly in SIZES.values():
            if (kind, cpus) == (guest.get("cpu_kind"), guest.get("cpus")):
                extra = max(0, guest.get("memory_mb", memory) - memory) / 1024 * EXTRA_GB_HOUR
                price = (hourly + extra) * REGIONS.get(
                    machine.get("region", ""), max(REGIONS.values())
                )
        dead = machine["state"] in ("failed", "launch_failed", "stopped", "stopping")
        return NodeReport(
            name=machine["name"],
            state=NodeState.FAILED if dead else NodeState.PENDING,
            hourly_usd=price,
            reference=machine["id"],
            address=str(machine.get("private_ip") or ""),
            detail=f"Fly.io says {machine['state']}",
        )

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on machines, installing the agent on each once it has started."""
        found = {}
        for machine in self._machines():
            if machine["name"] in names:
                report = self._report(machine)
                if machine["state"] == "started":
                    report = self._installer.report(report, self._reach(machine["id"]))
                found[machine["name"]] = report
        return found

    def _reach(self, machine: str) -> Reach:
        words = ("sh", "-c", _FLY, "fly", str(self._token), self._fly)
        words += ("ssh", "console", "-q", "-a", self._app, "--machine", machine, "-C")
        return Reach(words, _PRELUDE, encoded=True)

    def release(self, names: Sequence[str]) -> None:
        """Delete machines by name."""
        for machine in self._machines():
            if machine["name"] in names:
                try:
                    path = f"/apps/{self._app}/machines/{machine['id']}"
                    self._api.call("DELETE", path, force="true")
                except ApiError as exc:
                    if exc.status != 404:
                        raise
        for name in names:
            self._installer.forget(name)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List machines by name. A stopped one still costs a little, so it counts."""
        return [self._report(m) for m in self._machines() if m["name"].startswith(prefix)]
