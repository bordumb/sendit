"""Finding a tracker by name, built in or installed as a plugin."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points

from ...ports.trackers import TrackerPort

GROUP = "sendit.trackers"
BUILT_IN = {
    "files": "sendit.adapters.trackers.files:Files",
    "mlflow": "sendit.adapters.trackers.mlflow:Mlflow",
    "wandb": "sendit.adapters.trackers.wandb:Wandb",
}


def open_tracker(name: str, options: Mapping[str, str]) -> TrackerPort:
    """Create a tracker with its options.

    Raises:
        ValueError: If the name or an option is unknown.
    """
    factory: Callable[..., TrackerPort]
    if name in BUILT_IN:
        module, _, attribute = BUILT_IN[name].partition(":")
        factory = getattr(importlib.import_module(module), attribute)
    else:
        found = [entry for entry in entry_points(group=GROUP) if entry.name == name]
        if not found:
            raise ValueError(f"there is no tracker {name!r}. Known: {', '.join(BUILT_IN)}")
        factory = found[0].load()
    try:
        return factory(**options)
    except TypeError as exc:
        raise ValueError(f"{name} does not take these options: {', '.join(options)}") from exc
