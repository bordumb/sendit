"""One folder for many experiments, which share settings, targets, history and results."""

from __future__ import annotations

import os
import sqlite3
import tomllib
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ..config import FILE, find_project
from . import comparison, templates

FOLDER = "experiments"
_RESERVED = ("data", "targets")
_IGNORED = "/data/\nexports/\n.venv/\n__pycache__/\n"
# Empty folders that every experiment starts with.
_EMPTY = ("docs/papers", "docs/notes", "docs/figures", "exports")
_README = """\
# {name}

**Question:**

**Status:** started

**What I learned:**

## Steps

```bash
{steps}```
"""


class Template(StrEnum):
    """What a new experiment starts from."""

    BASIC = "basic"
    COMPARE = "compare"


@dataclass(frozen=True)
class Made:
    """What was created."""

    name: str
    folder: Path
    workspace: Path
    files: list[Path]


def find_workspace(start: Path) -> Path:
    """Return the workspace for this folder, whether or not it exists yet."""
    start = start.resolve()
    project = find_project(start)
    for folder in (start, *start.parents):
        if (folder / FOLDER / FILE).is_file():
            return folder / FOLDER
        if folder.name == FOLDER or (folder / FILE).is_file():
            return folder
        if folder == project:
            break
    return project / FOLDER


def add(name: str, template: Template, workspace: Path) -> Made:
    """Create an experiment, and the workspace too if this is its first one.

    Raises:
        ValueError: If the name cannot be used.
        FileExistsError: If the folder or the study name is taken.
    """
    parts = [templates.slug(part) for part in name.split("/")]
    if not all(parts) or len(parts[-1]) > 100:
        raise ValueError(f"{name!r} is not a usable name. Try one like slot-vs-lfu")
    if parts[0] in _RESERVED:
        raise ValueError(f"{parts[0]!r} is a shared folder in {workspace}. Choose another name")
    label, folder = parts[-1], workspace.joinpath(*parts)
    if folder.exists():
        raise FileExistsError(f"already there: {folder}. Nothing was changed")
    for parent in folder.relative_to(workspace).parents:
        if (workspace / parent / "study.toml").is_file():
            raise ValueError(f"{workspace / parent} is an experiment, so it cannot hold others")
    _check_unused(label, workspace)
    package = templates.package_name(label)
    if template is Template.COMPARE:
        texts, steps = comparison.files(label, package), comparison.STEPS
    else:
        texts = templates.files(label, package)
        steps = "sendit run study.toml --practice\nsendit run study.toml\n"
    texts["README.md"] = _README.format(name=label, steps=steps)
    made = _prepare(workspace)
    made += templates.write(folder, texts)
    for path in _EMPTY:
        (folder / path).mkdir(parents=True)
    return Made(label, folder, workspace, made)


def _check_unused(label: str, workspace: Path) -> None:
    """Refuse a name that is or was in use, because its history would be shared."""
    for path in workspace.rglob("study.toml"):
        if any(part.startswith(".") for part in path.relative_to(workspace).parts):
            continue
        try:
            taken = tomllib.loads(path.read_text())["study"]["name"] == label
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if taken:
            raise FileExistsError(f"{path} already uses the study name {label!r}")
    home = Path(os.environ.get("SENDIT_HOME") or workspace / ".sendit").expanduser()
    ledger = home / "ledger.db"
    if not ledger.is_file():
        return
    with closing(sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=ro", uri=True)) as db:
        try:
            found = db.execute("SELECT 1 FROM entries WHERE study = ? LIMIT 1", (label,)).fetchone()
        except sqlite3.OperationalError:
            return
    if found:
        raise FileExistsError(
            f"{label!r} already has runs in this workspace's history. Choose another name"
        )


def _prepare(workspace: Path) -> list[Path]:
    """Create the shared files that are missing."""
    shared = {FILE: templates.SETTINGS, ".gitignore": _IGNORED}
    if not (workspace / "targets").exists():
        shared["targets/runpod.toml"] = templates.RUNPOD
    missing = {path: text for path, text in shared.items() if not (workspace / path).exists()}
    made = templates.write(workspace, missing)
    (workspace / "data").mkdir(exist_ok=True)
    return made
