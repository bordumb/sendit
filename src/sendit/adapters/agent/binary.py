"""Finding the right sendit-agent program for a machine."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

from ...domain.wire import PROTOCOL

_PACKAGED = Path(__file__).parent / "bin"
_REPOSITORY = Path(__file__).parents[4] / "agent" / "target"
_ARCH = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64", "amd64": "x86_64"}


class AgentMissingError(FileNotFoundError):
    """No agent program was built for this kind of machine."""


def triple(system: str, machine: str) -> str:
    """Return the build name for an operating system and processor."""
    arch = _ARCH.get(machine.lower())
    if arch is None:
        raise AgentMissingError(f"no agent for {machine} processors")
    if system.lower() == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-unknown-linux-musl"


def agent_binary(system: str | None = None, machine: str | None = None) -> Path:
    """Return the agent program for a machine, defaulting to this one."""
    here = system is None and machine is None
    name = triple(system or platform.system(), machine or platform.machine())
    candidates = [_PACKAGED / f"sendit-agent-{name}", _REPOSITORY / name / "release/sendit-agent"]
    if here or name == triple(platform.system(), platform.machine()):
        if override := os.environ.get("SENDIT_AGENT"):
            return Path(override)
        candidates.append(_REPOSITORY / "release/sendit-agent")
    for path in candidates:
        if path.is_file():
            return path
    raise AgentMissingError(
        f"the agent for {name} is not built. Run: scripts/build_agents.sh {name}"
    )


def check_version(path: Path) -> None:
    """Refuse an agent that speaks another version of the message format."""
    answer = subprocess.run([path, "version"], capture_output=True, text=True, check=True)
    found = json.loads(answer.stdout)["protocol"]
    if found != PROTOCOL:
        raise AgentMissingError(f"{path} speaks protocol {found}, but this is {PROTOCOL}")
