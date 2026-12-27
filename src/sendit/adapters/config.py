"""Reading `sendit.toml`, study files and target files."""

from __future__ import annotations

import getpass
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..application.operations import explain
from ..domain.settings import SenditSettings
from ..domain.study import StudyDocument
from ..domain.target import Target
from .dotenv import load_dotenv
from .secrets import check_reference, owner_name

FILE = "sendit.toml"


class ConfigError(ValueError):
    """A file is missing or wrong. The message names the file and the fix."""


def read_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file.

    Raises:
        ConfigError: If it is missing or not valid TOML.
    """
    try:
        return tomllib.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"{path} does not exist") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_study(path: Path) -> StudyDocument:
    """Read a study file."""
    raw = read_toml(path)
    try:
        return StudyDocument.parse(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {explain(exc)}") from exc


def load_target(path: Path) -> Target:
    """Read a target file."""
    raw = read_toml(path)
    try:
        return Target.parse(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {explain(exc)}") from exc


def load_targets(folder: Path) -> dict[str, Target]:
    """Read every target file in a folder, by file name."""
    if not folder.is_dir():
        return {}
    return {path.stem: load_target(path) for path in sorted(folder.glob("*.toml"))}


@dataclass(frozen=True)
class Settings:
    """The merged settings, and the project folder they apply to."""

    values: SenditSettings
    project: Path

    @property
    def owner(self) -> str:
        """Who machines are named after."""
        return owner_name(self.values.owner or getpass.getuser())


def find_project(start: Path) -> Path:
    """Return the nearest folder above `start` that has a settings file or a git repository."""
    for folder in (start, *start.parents):
        if (folder / FILE).is_file() or (folder / ".git").exists():
            return folder
    return start


def load_settings(start: Path) -> Settings:
    """Read the user's settings, then let the project's file replace whole tables.

    Also populates missing environment variables from `.env` files up to the repository root
    without overriding variables already set in the process environment.

    Raises:
        ConfigError: If a file is wrong, or holds a credential instead of a reference.
    """
    resolved = start.resolve()
    load_dotenv(resolved)
    project = find_project(resolved)
    base = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
    merged: dict[str, Any] = {}
    for path in (base / "sendit" / FILE, project / FILE):
        if path.is_file():
            raw = read_toml(path)
            _check_credentials(raw, path)
            providers = {**merged.get("providers", {}), **raw.get("providers", {})}
            merged = {**merged, **raw}
            if providers:
                merged["providers"] = providers
    try:
        return Settings(SenditSettings.parse(merged), project)
    except ValidationError as exc:
        raise ConfigError(f"{FILE}: {explain(exc)}") from exc


def _check_credentials(raw: Mapping[str, Any], path: Path, where: str = "") -> None:
    for name, value in raw.items():
        here = f"{where}.{name}" if where else name
        if isinstance(value, Mapping):
            _check_credentials(value, path, here)
        elif name == "credential":
            try:
                check_reference(str(value))
            except ValueError as exc:
                raise ConfigError(f"{path}: {here}: {exc}") from exc
