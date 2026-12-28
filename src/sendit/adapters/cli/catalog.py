"""Workspace experiment catalog, version inspection, and auto-generated `INDEX.md`."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...application.versions import VersionIndex
from ...domain.ledger import Entry
from ..config import FILE
from ..files import write_atomic
from ..ledger.sqlite import SqliteLedger
from .workspace import FOLDER, find_workspace, resolve_experiment

INDEX_FILE = "INDEX.md"
_NUMBERED = re.compile(r"^(\d{5,})_(.+)$")


def _ledger_entries(workspace: Path) -> list[Entry]:
    home = Path(os.environ.get("SENDIT_HOME") or workspace / ".sendit").expanduser()
    path = home / "ledger.db"
    if not path.is_file():
        return []
    ledger = SqliteLedger(path)
    try:
        return list(ledger.entries())
    finally:
        ledger.close()


def _disk_metadata(workspace: Path) -> dict[str, dict[str, Any]]:
    """Read `[study]` metadata from every numbered experiment folder in `workspace`."""
    found: dict[str, dict[str, Any]] = {}
    if not workspace.is_dir():
        return found
    for path in sorted(workspace.iterdir()):
        if not path.is_dir() or not _NUMBERED.match(path.name):
            continue
        study_file = path / "study.toml"
        meta: dict[str, Any] = {
            "study": path.name,
            "folder": path,
            "tags": [],
            "follows": None,
            "description": "",
        }
        if study_file.is_file():
            try:
                raw = tomllib.loads(study_file.read_text()).get("study", {})
                meta["study"] = str(raw.get("name") or path.name)
                meta["tags"] = list(raw.get("tags") or ())
                meta["follows"] = raw.get("follows")
                meta["description"] = str(raw.get("description") or "")
            except (OSError, ValueError):
                pass
        found[meta["study"]] = meta
    return found


def _split_study_name(study: str) -> tuple[str, str]:
    if match := _NUMBERED.match(study):
        return match[1], match[2]
    return "-", study


def collect_catalog(workspace: Path, *, tag: str | None = None) -> list[dict[str, Any]]:
    """Build the full experiment catalog by merging disk folders with the ledger."""
    entries = _ledger_entries(workspace)
    disk = _disk_metadata(workspace)
    index = VersionIndex(entries, disk)
    follows_override = {
        name: meta["follows"] for name, meta in disk.items() if meta.get("follows")
    }

    rows: list[dict[str, Any]] = []
    for study, history in index.histories.items():
        versions = index.versions(study)
        latest_ver = versions[-1] if versions else None
        latest_run = next(reversed(history.runs.values()), None)
        meta = disk.get(study, {})

        tags = list(
            meta.get("tags")
            or (latest_run.document.study.tags if latest_run else ())
        )
        follows = meta.get("follows") or (
            latest_run.document.study.follows if latest_run else None
        )

        touches = index.touches(study, follows_override)
        number, short_name = _split_study_name(study)
        if latest_ver is not None:
            status = latest_ver.status
            version = latest_ver.label
            kind = latest_ver.kind
            result = latest_ver.result_summary
        elif latest_run is not None:
            status = "practice" if latest_run.mode.value == "practice" else (
                "running" if latest_run.active else (latest_run.outcome or "done")
            )
            version = "-"
            kind = "-"
            result = ""
        else:
            status = "new"
            version = "-"
            kind = "-"
            result = ""

        rows.append(
            {
                "number": number,
                "study": study,
                "name": short_name,
                "version": version,
                "kind": kind,
                "status": status,
                "test_touches": touches,
                "result": result,
                "runs": sum(len(v.runs) for v in versions),
                "total_runs": len(history.runs),
                "tags": tags,
                "follows": follows or "",
                "hardware_mixed": bool(latest_ver and latest_ver.hardware.mixed),
            }
        )
    return filter_rows(rows, tag)


def filter_rows(rows: list[dict[str, Any]], tag: str | None) -> list[dict[str, Any]]:
    """Select display rows without narrowing the workspace index."""
    if tag is None:
        return rows
    key = tag.strip().lower()
    return [row for row in rows if any(t.lower() == key for t in row["tags"])]


def format_touches(touches: dict[str, Any]) -> str:
    """Format total test touches, noting inherited touches when present."""
    total = int(touches.get("total", 0))
    inherited = int(touches.get("inherited", 0))
    own = int(touches.get("own", 0))
    if inherited:
        return f"{total} ({own}+{inherited})"
    return str(total)


def render_index(rows: Sequence[dict[str, Any]]) -> str:
    """Render `experiments/INDEX.md` as a plain Markdown table."""
    lines = [
        "<!-- Auto-generated by sendit. Do not edit by hand; run `sendit list` to refresh. -->",
        "",
        "# Experiments",
        "",
        "| # | Name | Version | Kind | Status | Test Touches | Result | Runs | Tags | Follows |",
        "| --- | --- | --- | --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for row in rows:
        name = row["name"]
        study = row["study"]
        linked = f"[{name}]({study}/README.md)" if row["number"] != "-" else name
        cells = [
            row["number"],
            linked,
            row["version"],
            row["kind"],
            row["status"],
            format_touches(row["test_touches"]),
            row["result"] or "-",
            str(row["runs"]),
            ", ".join(row["tags"]) if row["tags"] else "-",
            row["follows"] or "-",
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    if not rows:
        lines.append("| - | _No experiments yet_ | - | - | - | 0 | - | 0 | - | - |")
    return "\n".join(lines) + "\n"


def write_index(workspace: Path, rows: list[dict[str, Any]] | None = None) -> Path:
    """Regenerate `experiments/INDEX.md` atomically from the workspace and ledger."""
    if rows is None:
        rows = collect_catalog(workspace)
    target = workspace / INDEX_FILE
    write_atomic(target, render_index(rows).encode())
    return target


def refresh_index(start: Path) -> Path | None:
    """Refresh `INDEX.md` if `start` belongs to an existing experiments workspace."""
    workspace = find_workspace(start)
    if not workspace.is_dir():
        return None
    has_marker = (workspace / FILE).is_file() or workspace.name == FOLDER
    if not has_marker:
        return None
    has_numbered = any(
        path.is_dir() and _NUMBERED.match(path.name) for path in workspace.iterdir()
    )
    if not has_numbered and not (workspace / INDEX_FILE).is_file():
        return None
    return write_index(workspace)


def inspect_versions(
    experiment: str | None, *, cwd: Path, workspace: Path | None = None
) -> dict[str, Any]:
    """Inspect immutable versions and test-set touches for one experiment."""
    ws = (workspace or find_workspace(cwd)).resolve()
    disk = _disk_metadata(ws)
    follows_override = {
        name: meta["follows"] for name, meta in disk.items() if meta.get("follows")
    }
    entries = _ledger_entries(ws)

    study: str
    tags: list[str] = []
    follows: str | None = None
    if experiment is None:
        study_file = cwd / "study.toml"
        if not study_file.is_file():
            raise ValueError(
                "pass an experiment name (e.g. sendit versions 00001_slot) or run inside an experiment folder"
            )
        raw = tomllib.loads(study_file.read_text()).get("study", {})
        study = str(raw["name"])
        tags = list(raw.get("tags") or ())
        follows = raw.get("follows")
    else:
        try:
            folder = resolve_experiment(experiment, ws)
            meta = disk.get(folder.name) or next(
                (m for m in disk.values() if m["folder"] == folder), {}
            )
            study = str(meta.get("study") or folder.name)
            tags = list(meta.get("tags") or ())
            follows = meta.get("follows")
        except ValueError:
            known = {entry.study for entry in entries if entry.study}
            if experiment in known:
                study = experiment
            else:
                raise

    index = VersionIndex(entries, [study])
    versions = index.versions(study)
    history = index.histories[study]
    latest_run = next(reversed(history.runs.values()), None)
    if not tags and latest_run is not None:
        tags = list(latest_run.document.study.tags)
    if not follows and latest_run is not None:
        follows = latest_run.document.study.follows
    if follows:
        follows_override[study] = follows
    touches = index.touches(study, follows_override)
    return {
        "study": study,
        "tags": tags,
        "follows": follows,
        "test_touches": touches,
        "versions": [item.view() for item in versions],
    }
