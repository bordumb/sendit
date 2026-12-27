"""The files `sendit init` and `sendit new` create."""

from __future__ import annotations

import keyword
import re
import sys
from collections.abc import Mapping
from pathlib import Path

from ..config import FILE

_STUDY = """\
[study]
name = "{name}"
description = "What are you trying to find out?"
entrypoint = "{package}.runner:run_stage"

[code]
root = "src"
include = ["{package}"]

[params]
steps = 200
lr = 0.1

[practice]
seeds = [1]
params = {{ steps = 5 }}

[matrix]
seeds = [1, 2, 3]

[[stages]]
name = "train"
outputs = [{{ name = "weights", path = "weights.json" }}]
resources = {{ cpus = 1 }}
timeout = "10m"
checkpoint_every = "1m"

[[stages]]
name = "evaluate"
inputs = ["train.weights"]
resources = {{ cpus = 1 }}
timeout = "5m"
"""

_RUNNER = '''\
"""A tiny experiment: fit one number by gradient descent."""

import json
import random


def run_stage(ctx):
    """Run one job. Return a small dictionary of results."""
    if ctx["task"] == "train":
        return train(ctx)
    with open(ctx["inputs"]["train"]["weights"]) as file:
        weight = json.load(file)["weight"]
    return {"error": abs(weight - 3.0)}


def train(ctx):
    """Train, saving a checkpoint whenever one is due."""
    noise = random.Random(ctx["seeds"]["init"])
    state = {"step": 0, "weight": noise.uniform(-1, 1)}
    if ctx["resume_from"]:
        with open(ctx["resume_from"]) as file:
            state = json.load(file)
    for step in range(state["step"], ctx["params"]["steps"]):
        loss = (state["weight"] - 3.0) ** 2
        state = {"step": step + 1, "weight": state["weight"] - ctx["params"]["lr"] * 2 *
                 (state["weight"] - 3.0 + noise.gauss(0, 0.01))}
        ctx["log"]({"loss": loss}, step=step)
        if ctx["checkpoint_due"]():
            with open("checkpoint.json", "w") as file:
                json.dump(state, file)
            ctx["save_checkpoint"]("checkpoint.json", step=step + 1)
    with open("weights.json", "w") as file:
        json.dump(state, file)
    return {"loss": (state["weight"] - 3.0) ** 2}
'''

RUNPOD = """\
# Six GPUs in whichever shape is in stock: six small machines, or one big one.
backend = "runpod"
total_gpus = 6
shapes = ["6x1", "2x3", "1x6"]
retries = 1

[node]
gpu = "RTX4090"

[lease]
length = "3h"
max_budget_usd = 20.00
max_hourly_usd_per_gpu = 0.90
"""


SETTINGS = """\
# Settings for every study in this folder. Credentials are references, never values.

# Keep a second copy of results and history outside this computer:
# [store]
# url = "s3://my-bucket/sendit"
# credential = "keychain:sendit-store"

# [providers.runpod]
# credential = "env:RUNPOD_API_KEY"
"""


def slug(text: str) -> str:
    """Return a name in lowercase words joined by dashes. It may be empty."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def package_name(label: str) -> str:
    """Return a Python package name that hides no built-in module."""
    name = re.sub(r"^(\d)", r"_\1", label.replace("-", "_"))
    taken = keyword.iskeyword(name) or name in sys.stdlib_module_names
    return f"{name}_study" if taken else name


def files(name: str, package: str) -> dict[str, str]:
    """Return the path and text of each file of a small study."""
    return {
        "study.toml": _STUDY.format(name=name, package=package),
        f"src/{package}/__init__.py": "",
        f"src/{package}/runner.py": _RUNNER,
    }


def write(folder: Path, texts: Mapping[str, str]) -> list[Path]:
    """Write files, or none of them if one is already there.

    Raises:
        FileExistsError: If any of the files is already there.
    """
    paths = {folder / path: text for path, text in texts.items()}
    if there := [str(path) for path in paths if path.exists()]:
        raise FileExistsError(f"already there: {', '.join(there)}. Nothing was changed")
    for path, text in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return list(paths)


def create(folder: Path, name: str | None) -> list[Path]:
    """Write a working study that stands alone, leaving existing files alone.

    Raises:
        FileExistsError: If any of the files is already there.
    """
    label = slug(name or folder.resolve().name) or "study"
    texts = {**files(label, package_name(label)), "targets/runpod.toml": RUNPOD}
    # Without its own settings file, a folder inside a repository would not find its targets.
    if not (folder / FILE).exists():
        texts[FILE] = SETTINGS
    return write(folder, texts)
