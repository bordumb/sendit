"""Finding the adapter for a provider, built in or installed as a plugin."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from ...ports.nodes import AllocationPort
from ..files import write_atomic
from ..secrets import WORDS, Credentials

GROUP = "sendit.providers"
# Each entry is "module:function". The function takes a `Context`.
BUILT_IN = {
    "local": "sendit.adapters.providers.registry:local",
    "runpod": "sendit.adapters.providers.registry:runpod",
    "ssh": "sendit.adapters.providers.registry:ssh",
    "fly": "sendit.adapters.providers.registry:fly",
    "aws": "sendit.adapters.providers.registry:aws",
    "slurm": "sendit.adapters.providers.registry:slurm",
    "kubernetes": "sendit.adapters.providers.registry:kubernetes",
}


@dataclass(frozen=True)
class Context:
    """What an adapter gets to start with."""

    name: str
    folder: Path
    credentials: Credentials
    credential: str | None = None
    region: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    store: Path | None = None
    machines: Path | None = None

    def secret(self, default: str) -> str:
        """Resolve the provider's credential, or its usual one when none is configured."""
        return self.credentials.resolve(self.credential or default)


class UnknownProviderError(ValueError):
    """No adapter has this name."""


def names() -> list[str]:
    """List every provider that can be used."""
    return sorted({*BUILT_IN, *(entry.name for entry in entry_points(group=GROUP))})


def build(context: Context) -> AllocationPort:
    """Create the adapter for a provider.

    Raises:
        UnknownProviderError: If nothing is installed under that name.
    """
    factory: Callable[[Context], AllocationPort]
    if context.name in BUILT_IN:
        module, _, function = BUILT_IN[context.name].partition(":")
        factory = getattr(importlib.import_module(module), function)
    else:
        found = [entry for entry in entry_points(group=GROUP) if entry.name == context.name]
        if not found:
            raise UnknownProviderError(
                f"there is no provider {context.name!r}. Known: {', '.join(names())}"
            )
        factory = found[0].load()
    context.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    return factory(context)


def find_credential(where: str, reference: str | None, credentials: Credentials) -> str | None:
    """Return the value to carry to another host, or nothing if the reference works anywhere.

    `where` is a place in `sendit.toml` such as `providers.runpod`.
    """
    if where == "providers.runpod" and reference in (None, "ambient"):
        from .runpod import find_key

        return find_key(start=credentials.env_root)
    if reference is None or reference in WORDS:
        return None
    return credentials.resolve(reference)


def local(context: Context) -> AllocationPort:
    """Folders on this computer."""
    from .local import LocalProvider

    return LocalProvider(context.machines or context.folder, context.store)


def runpod(context: Context) -> AllocationPort:
    """Pods on Runpod."""
    from .runpod import RunpodProvider, find_key

    found = context.secret("ambient")
    key = find_key(start=context.credentials.env_root) if found == "ambient" else found
    return RunpodProvider(key, context.folder, **context.options)


def ssh(context: Context) -> AllocationPort:
    """Machines the person already owns."""
    from .ssh import SshProvider

    return SshProvider(_login(context), context.folder, **context.options)


def _login(context: Context) -> str | None:
    credential = context.credential
    if credential and credential.partition(":")[0] in ("env", "keychain", "command"):
        # The value is the private key itself, as `coordinator up` carries it.
        identity = context.folder / "identity"
        write_atomic(identity, context.secret("").strip().encode() + b"\n", mode=0o600)
        credential = f"file:{identity}"
    return credential


def fly(context: Context) -> AllocationPort:
    """Processor-only machines on Fly.io."""
    from .fly import FlyProvider

    return FlyProvider(context.secret("env:FLY_API_TOKEN"), context.folder, **context.options)


def aws(context: Context) -> AllocationPort:
    """Machines on Amazon EC2."""
    from ..aws.keys import key_source
    from .aws import AwsProvider

    keys = key_source(context.secret("ambient"))
    return AwsProvider(keys, context.folder, region=context.region, **context.options)


def slurm(context: Context) -> AllocationPort:
    """Jobs in a Slurm queue."""
    from .slurm import SlurmProvider

    return SlurmProvider(_login(context), context.folder, **context.options)


def kubernetes(context: Context) -> AllocationPort:
    """Pods in a Kubernetes cluster."""
    from .kubernetes import KubernetesProvider

    return KubernetesProvider(context.folder, **context.options)
