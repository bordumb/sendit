"""Finding the adapter for a coordinator host, built in or installed as a plugin."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from ...ports.hosts import CoordinatorHostPort
from ...ports.storage import BlobStorePort
from ..secrets import Credentials

GROUP = "sendit.coordinator_hosts"
# Each entry is "module:function". The function takes a `HostContext`.
BUILT_IN = {
    "ssh": "sendit.adapters.hosts.ssh:SshHost",
    "fly": "sendit.adapters.hosts.fly:FlyHost",
}


@dataclass(frozen=True)
class HostContext:
    """What a host adapter gets to start with.

    `label` names the coordinator and is the same on every computer that shares the project.
    `store` opens the configured store, for hosts that fetch files from it.
    """

    label: str
    folder: Path
    credentials: Credentials
    credential: str | None = None
    address: str | None = None
    region: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    store: Callable[[], BlobStorePort | None] = lambda: None


class UnknownHostError(ValueError):
    """No adapter has this name."""


def names() -> list[str]:
    """List every host that can be used."""
    return sorted({"local", *BUILT_IN, *(entry.name for entry in entry_points(group=GROUP))})


def open_host(name: str, context: HostContext) -> CoordinatorHostPort:
    """Create the adapter for a host.

    Raises:
        UnknownHostError: If nothing is installed under that name.
    """
    factory: Callable[[HostContext], CoordinatorHostPort]
    if name in BUILT_IN:
        module, _, attribute = BUILT_IN[name].partition(":")
        factory = getattr(importlib.import_module(module), attribute)
    else:
        found = [entry for entry in entry_points(group=GROUP) if entry.name == name]
        if not found:
            raise UnknownHostError(
                f"there is no coordinator host {name!r}. Known: {', '.join(names())}"
            )
        factory = found[0].load()
    context.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    return factory(context)
