"""One folder for many experiments, which share settings, targets, history and results."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import sqlite3
import tomllib
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ..config import FILE, find_project
from . import comparison, templates

FOLDER = "experiments"
_NUMBERED = re.compile(r"(\d{5,})_")
_TAG_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_VERSION_REF = re.compile(r"^v([1-9]\d*)$")
_IGNORED = "/data/\nexports/\n.venv/\n__pycache__/\n"
# Empty folders that every experiment starts with.
_EMPTY = ("docs/papers", "docs/notes", "docs/figures", "exports")
_SKIP_COPY = {".git", ".sendit", ".venv", "__pycache__", "docs", "exports", "README.md"}
_README = """\
# {name}
{meta}
**Question:**

**Status:** started

**What I learned:**

## When speeding up a run

- Define the reference, expected identities, full workload and numerical tolerances first.
- Document smoke coverage and conservative resource bounds before shrinking the smoke.
- Keep all main observations. Compare exact decisions, measured time and cost after release.
- Check failures and reversibility. Record any unverified assumption in the conclusion.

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
    tags: tuple[str, ...] = ()
    follows: str | None = None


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


def normalize_tags(raw: Sequence[str] | None) -> tuple[str, ...]:
    """Split, validate, and deduplicate `--tag` values."""
    if not raw:
        return ()
    found: list[str] = []
    for item in raw:
        for piece in item.split(","):
            text = piece.strip().lower()
            if not text:
                continue
            if not _TAG_OK.match(text):
                raise ValueError(
                    f"tag {piece!r} is not usable. Use lowercase letters, digits, '.', '_' or '-'"
                )
            if text not in found:
                found.append(text)
    return tuple(found)


def resolve_experiment(ref: str, workspace: Path) -> Path:
    """Find an experiment folder in `workspace` by folder name, number, or slug.

    Raises:
        ValueError: If no experiment matches or several match ambiguously.
    """
    text = ref.strip()
    if not text:
        raise ValueError("experiment reference cannot be empty")
    if not workspace.is_dir():
        raise ValueError(f"workspace {workspace} does not exist yet")
    candidates = [
        path
        for path in sorted(workspace.iterdir())
        if path.is_dir() and _NUMBERED.match(path.name)
    ]
    exact = [path for path in candidates if path.name == text]
    if len(exact) == 1:
        return exact[0]
    if text.isdigit():
        num = int(text)
        by_num = [
            path
            for path in candidates
            if (m := _NUMBERED.match(path.name)) and int(m[1]) == num
        ]
        if len(by_num) == 1:
            return by_num[0]
    slug = templates.slug(text)
    by_slug = [
        path
        for path in candidates
        if (m := _NUMBERED.match(path.name)) and path.name[m.end() :] == slug
    ]
    if len(by_slug) == 1:
        return by_slug[0]
    if len(by_slug) > 1:
        names = ", ".join(path.name for path in by_slug)
        raise ValueError(f"{ref!r} matches several experiments: {names}")
    raise ValueError(f"no experiment called {ref!r} in {workspace}")


def _parse_from(follows: str, workspace: Path) -> tuple[Path, str, int | None]:
    base, sep, ver_text = follows.strip().partition("@")
    version_num: int | None = None
    if sep:
        match = _VERSION_REF.match(ver_text)
        if not match:
            raise ValueError(
                f"invalid version in --from {follows!r}. Use @v1, @v2, and so on"
            )
        version_num = int(match[1])
    source = resolve_experiment(base, workspace)
    canonical = f"{source.name}@v{version_num}" if version_num is not None else source.name
    return source, canonical, version_num


def _rewrite_study_header(
    text: str, *, name: str, tags: tuple[str, ...], follows: str | None
) -> str:
    """Update `name`, `tags`, and `follows` in the `[study]` table of `study.toml`."""
    lines = text.splitlines(keepends=True)
    study_start: int | None = None
    study_end = len(lines)
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "[study]":
            study_start = idx
        elif study_start is not None and stripped.startswith("[") and stripped.endswith("]"):
            study_end = idx
            break
    if study_start is None:
        raise ValueError("source study.toml has no [study] section")
    header = lines[study_start:study_end]
    cleaned: list[str] = []
    name_written = False
    for line in header:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key == "name":
            cleaned.append(f"name = {json.dumps(name)}\n")
            name_written = True
        elif key in ("tags", "follows"):
            continue
        else:
            cleaned.append(line)
    if not name_written:
        cleaned.insert(1, f"name = {json.dumps(name)}\n")
    insert_at = next(
        (i + 1 for i, line in enumerate(cleaned) if line.startswith("name =")),
        1,
    )
    extra: list[str] = []
    if tags:
        extra.append(f"tags = {json.dumps(list(tags))}\n")
    if follows:
        extra.append(f"follows = {json.dumps(follows)}\n")
    cleaned[insert_at:insert_at] = extra
    return "".join([*lines[:study_start], *cleaned, *lines[study_end:]])


def _copy_experiment_setup(
    source: Path, dest: Path, *, label: str, tags: tuple[str, ...], follows: str
) -> list[Path]:
    """Copy code, data, lockfiles, and study.toml from `source` to `dest`."""
    study_file = source / "study.toml"
    if not study_file.is_file():
        raise ValueError(f"{source} has no study.toml to copy from")
    raw_study = study_file.read_text()
    parsed = tomllib.loads(raw_study)
    inherited_tags = tuple(parsed.get("study", {}).get("tags") or ())
    effective_tags = tags or inherited_tags
    rewritten = _rewrite_study_header(raw_study, name=label, tags=effective_tags, follows=follows)

    created: list[Path] = []
    for entry in sorted(source.iterdir()):
        if entry.name in _SKIP_COPY or entry.name.endswith(".frozen.json"):
            continue
        target = dest / entry.name
        if entry.name == "study.toml":
            target.write_text(rewritten)
            created.append(target)
        elif entry.is_dir():
            shutil.copytree(
                entry,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".sendit"),
            )
            created.extend(sorted(p for p in target.rglob("*") if p.is_file()))
        elif entry.is_file():
            shutil.copy2(entry, target)
            created.append(target)
    return created


def _readme_meta(tags: tuple[str, ...], follows: str | None) -> str:
    lines: list[str] = []
    if follows:
        lines.append(f"**Follows:** `{follows}`")
    if tags:
        lines.append(f"**Tags:** {', '.join(tags)}")
    return ("\n" + "\n\n".join(lines) + "\n") if lines else ""


def add(
    name: str,
    template: Template,
    workspace: Path,
    *,
    tags: Sequence[str] = (),
    follows: str | None = None,
) -> Made:
    """Create the next numbered experiment, and the workspace too if this is its first one.

    Raises:
        ValueError: If the name, tags, or `--from` reference cannot be used.
        FileExistsError: If another experiment has this name.
    """
    slug = templates.slug(name)
    if not slug or len(slug) > 100 or "/" in name:
        raise ValueError(f"{name!r} is not a usable name. Try one like slot-vs-lfu")
    if _NUMBERED.match(name):
        raise ValueError(f"leave out the number in {name!r}. sendit adds the next one")
    clean_tags = normalize_tags(tags)
    source: Path | None = None
    follows_ref: str | None = None
    if follows is not None:
        source, follows_ref, version_num = _parse_from(follows, workspace)
        if version_num is not None:
            _check_version_exists(workspace, source.name, version_num)
    if workspace.is_dir():
        _check_unused(slug, workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    with _alone(workspace):
        made = _prepare(workspace)
        # Checked again, because somebody else may have added one in the meantime.
        _check_unused(slug, workspace)
        label = f"{_next_number(workspace):05d}_{slug}"
        folder = workspace / label
        folder.mkdir()

    if source is not None and follows_ref is not None:
        made += _copy_experiment_setup(
            source, folder, label=label, tags=clean_tags, follows=follows_ref
        )
        effective_tags = tuple(
            tomllib.loads((folder / "study.toml").read_text()).get("study", {}).get("tags") or ()
        )
        steps = "sendit run --practice\nsendit run\n"
        readme = _README.format(
            name=label, meta=_readme_meta(effective_tags, follows_ref), steps=steps
        )
        made += templates.write(folder, {"README.md": readme})
        clean_tags = effective_tags
    else:
        package = templates.package_name(slug)
        if template is Template.COMPARE:
            texts, steps = comparison.files(label, package), comparison.STEPS
        else:
            texts = templates.files(label, package)
            steps = "sendit run --practice\nsendit run\n"
        if clean_tags:
            texts["study.toml"] = _rewrite_study_header(
                texts["study.toml"], name=label, tags=clean_tags, follows=None
            )
        texts["README.md"] = _README.format(
            name=label, meta=_readme_meta(clean_tags, None), steps=steps
        )
        made += templates.write(folder, texts)

    for path in _EMPTY:
        (folder / path).mkdir(parents=True)
    return Made(label, folder, workspace, made, tags=clean_tags, follows=follows_ref)


def _check_version_exists(workspace: Path, study: str, version_num: int) -> None:
    """Verify `@vN` exists in the workspace ledger when the study has recorded versions."""
    from ...application.versions import study_versions_from_entries
    from ..ledger.sqlite import SqliteLedger

    home = Path(os.environ.get("SENDIT_HOME") or workspace / ".sendit").expanduser()
    ledger_path = home / "ledger.db"
    if not ledger_path.is_file():
        raise ValueError(f"{study} has no recorded versions yet (cannot reference @v{version_num})")
    ledger = SqliteLedger(ledger_path)
    try:
        versions = study_versions_from_entries(study, list(ledger.entries()))
    finally:
        ledger.close()
    known = [item.label for item in versions]
    if f"v{version_num}" not in known:
        have = ", ".join(known) if known else "none"
        raise ValueError(f"{study} has no version v{version_num} (available: {have})")


@contextmanager
def _alone(workspace: Path) -> Generator[None]:
    """Let one process at a time choose a number."""
    handle = os.open(workspace, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


def _check_unused(slug: str, workspace: Path) -> None:
    for path in workspace.iterdir():
        found = _NUMBERED.match(path.name)
        if found and path.name[found.end() :] == slug:
            raise FileExistsError(f"already there: {path}. Nothing was changed")


def _next_number(workspace: Path) -> int:
    """Count on from the highest number in the folder or the history, so none is used twice."""
    names = [path.name for path in workspace.iterdir()] + _studies(workspace)
    return max((int(m[1]) for name in names if (m := _NUMBERED.match(name))), default=0) + 1


def _studies(workspace: Path) -> list[str]:
    """Return every study that ever ran here, including those whose folder is gone."""
    home = Path(os.environ.get("SENDIT_HOME") or workspace / ".sendit").expanduser()
    ledger = home / "ledger.db"
    if not ledger.is_file():
        return []
    with closing(sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=ro", uri=True)) as db:
        try:
            return [name for (name,) in db.execute("SELECT DISTINCT study FROM entries")]
        except sqlite3.OperationalError:
            return []


def _prepare(workspace: Path) -> list[Path]:
    """Create the shared files that are missing."""
    shared = {FILE: templates.SETTINGS, ".gitignore": _IGNORED}
    if not (workspace / "targets").exists():
        shared["targets/runpod.toml"] = templates.RUNPOD
    missing = {path: text for path, text in shared.items() if not (workspace / path).exists()}
    made = templates.write(workspace, missing)
    (workspace / "data").mkdir(exist_ok=True)
    return made
