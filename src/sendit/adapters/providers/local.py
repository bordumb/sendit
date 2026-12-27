"""Machines that are really just folders on this computer."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...domain.placement import NodeShape
from ...domain.target import Target
from ...ports.nodes import NodeReport, NodeRequest, NodeState, Offer, Protections
from ..agent.binary import agent_binary
from ..files import write_atomic

_FOREVER = 10 * 365 * 86400.0


class LocalProvider:
    """Runs one agent per pretend machine, sharing the store folder directly."""

    def __init__(self, root: Path, store: Path | None = None) -> None:
        """Remember where machine folders and the shared store live."""
        self._root = root
        self._store = store
        root.mkdir(parents=True, exist_ok=True)

    def protections(self, target: Target) -> Protections:
        """Local machines cost nothing."""
        del target
        return Protections(
            paid=False,
            provider_timer=False,
            provider_timer_note="local machines cost nothing",
            enforces_isolation=True,
            shared_store=self._store is not None,
        )

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """Local machines are free and always there. This one's real size is reported."""
        found = json.loads(subprocess.run([agent_binary(), "probe"], capture_output=True).stdout)
        cards = found["gpus"]
        shape = NodeShape(
            gpus=len(cards),
            vram_gb=min((card["memory_gb"] for card in cards), default=None),
            cpus=min(found["cpus"], target.node.cpus or found["cpus"]),
            memory_gb=min(found["memory_gb"], target.node.memory_gb or found["memory_gb"]),
            gpu_model=cards[0]["model"] if cards else None,
        )
        return (Offer(gpus=len(cards), hourly_usd=0.0, stock="high", shape=shape),)

    def request(self, request: NodeRequest) -> None:
        """Start an agent for each name."""
        for name in request.names:
            folder = self._root / name
            if (folder / "agent.json").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            leased = request.target.lease is not None
            lease = request.lease_seconds if leased else _FOREVER
            command = [agent_binary(), "start", "--dir", folder, "--node", name]
            command += ["--lease", str(lease)]
            if self._store is not None:
                command += ["--store", self._store]
            env = {**os.environ, **_text_options(request.target.options.get("agent_env"))}
            subprocess.run(command, check=True, capture_output=True, env=env)
            write_atomic(folder / "agent.json", json.dumps({"requested": time.time()}).encode())

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report whether each agent process is alive."""
        return {name: self._report(name) for name in names if (self._root / name).is_dir()}

    def _report(self, name: str) -> NodeReport:
        folder = self._root / name
        alive = self._pid(folder) is not None
        started = (folder / "agent.json").exists()
        state = NodeState.READY if alive else NodeState.GONE if started else NodeState.PENDING
        return NodeReport(
            name=name,
            state=state,
            connect=(str(agent_binary()), "connect", "--dir", str(folder)),
            hourly_usd=0.0,
            reference=str(folder),
        )

    def _pid(self, folder: Path) -> int | None:
        # `ping` through the agent proves it is the right process, unlike a saved number.
        command = [agent_binary(), "status", "--dir", folder]
        answer = subprocess.run(command, capture_output=True, text=True)
        return json.loads(answer.stdout)["pid"] if answer.returncode == 0 else None

    def release(self, names: Sequence[str]) -> None:
        """Stop agents and everything they started, then delete their folders."""
        for name in names:
            folder = self._root / name
            if not folder.is_dir():
                continue
            pid = self._pid(folder)
            if pid is not None:
                os.kill(pid, signal.SIGTERM)
                deadline = time.monotonic() + 5
                while self._pid(folder) is not None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if self._pid(folder) is not None:
                    os.kill(pid, signal.SIGKILL)
            _remove(folder)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List machines that are still running, whoever started them."""
        found = [
            self._report(path.name)
            for path in sorted(self._root.iterdir())
            if path.is_dir() and path.name.startswith(prefix)
        ]
        return [report for report in found if report.state is not NodeState.GONE]


def _text_options(value: Any) -> dict[str, str]:
    return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}


def _remove(folder: Path) -> None:
    # Renaming first makes the machine disappear at once instead of file by file.
    doomed = folder.with_name(f".removing-{folder.name}-{time.time_ns()}")
    folder.rename(doomed)
    for _ in range(5):
        shutil.rmtree(doomed, ignore_errors=True)
        if not doomed.exists():
            return
        time.sleep(0.1)
