"""Reading `.env` files up to the repository root without overriding process variables."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path

from ..domain.primitives import canonical_digest
from ..domain.settings import SenditSettings

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}

# Ambient provider variables checked even when `sendit.toml` leaves `[providers.*]` implicit.
AMBIENT_PROVIDER_VARS = (
    "RUNPOD_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "FLY_API_TOKEN",
)


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse `KEY=VALUE` lines from a `.env` file without evaluating shell commands."""
    found: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _NAME.match(key):
            continue
        found[key] = _parse_value(rest.lstrip())
    return found


def _parse_value(raw: str) -> str:
    if not raw:
        return ""
    if raw[0] == "'":
        end = raw.find("'", 1)
        return raw[1:end] if end != -1 else raw[1:]
    if raw[0] == '"':
        chars: list[str] = []
        idx = 1
        while idx < len(raw):
            ch = raw[idx]
            if ch == "\\" and idx + 1 < len(raw):
                nxt = raw[idx + 1]
                chars.append(_ESCAPES.get(nxt, nxt))
                idx += 2
                continue
            if ch == '"':
                break
            chars.append(ch)
            idx += 1
        return "".join(chars)
    # Strip inline `# comment` only when preceded by whitespace.
    for idx, ch in enumerate(raw):
        if ch == "#" and idx > 0 and raw[idx - 1].isspace():
            return raw[:idx].rstrip()
    return raw.rstrip()


def find_dotenv_files(start: Path) -> list[Path]:
    """Return `.env` files from `start` up to the repository root (nearest first)."""
    here = start.resolve()
    if here.is_file():
        here = here.parent
    chain = (here, *here.parents)
    git_root = next((folder for folder in chain if (folder / ".git").exists()), None)
    stop_at = git_root
    if stop_at is None:
        stop_at = next((folder for folder in chain if (folder / "sendit.toml").is_file()), here)

    found: list[Path] = []
    for folder in chain:
        candidate = folder / ".env"
        if candidate.is_file():
            found.append(candidate)
        if folder == stop_at:
            break
    return found


def read_dotenv(start: Path) -> dict[str, str]:
    """Read merged `.env` values from `start` up to the repository root (nearest wins)."""
    merged: dict[str, str] = {}
    for path in reversed(find_dotenv_files(start)):
        try:
            merged.update(parse_dotenv(path.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue
    return merged


def load_dotenv(start: Path, environ: dict[str, str] | None = None) -> list[str]:
    """Load missing variables from `.env` files into `environ` without overriding existing ones.

    Returns the sorted names of variables that were populated (never their values).
    """
    target = os.environ if environ is None else environ
    loaded: list[str] = []
    for name, value in read_dotenv(start).items():
        if name not in target:
            target[name] = value
            loaded.append(name)
    return sorted(loaded)


def referenced_env_vars(settings: SenditSettings) -> tuple[str, ...]:
    """Return environment variable names that the coordinator needs for stores and providers."""
    names: set[str] = set(AMBIENT_PROVIDER_VARS)
    refs: list[str | None] = []
    if settings.store is not None:
        refs.append(settings.store.credential)
    for provider in settings.providers.values():
        refs.append(provider.credential)
    for ref in refs:
        if ref and ref.startswith("env:"):
            var = ref.removeprefix("env:").strip()
            if var:
                names.add(var)
    return tuple(sorted(names))


def relevant_env(
    settings: SenditSettings,
    start: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Collect current values of coordinator-relevant env vars (process env wins over `.env`)."""
    env_map = os.environ if environ is None else environ
    from_file = read_dotenv(start) if start is not None else {}
    found: dict[str, str] = {}
    for name in referenced_env_vars(settings):
        if name in env_map and env_map[name].strip():
            found[name] = env_map[name].strip()
        elif name in from_file and from_file[name].strip():
            found[name] = from_file[name].strip()
    return found


def env_fingerprint(
    settings: SenditSettings,
    start: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return a double-hashed digest of coordinator-relevant env values (never plaintext)."""
    values = relevant_env(settings, start=start, environ=environ)
    hashed = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sorted(values.items())}
    return canonical_digest(hashed)
