"""Run optional local work alongside a pipeline and assemble a verified review packet."""

import json
import os
import re
import signal
import subprocess
import time
import tomllib
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...application.bundling import file_sha256
from ...domain.primitives import canonical_digest, sha256_bytes
from ..client import NotReadyError
from ..files import write_atomic
from .evidence import _validate, hook_identity, unique_fields


class Tasks(BaseModel):
    """Explicit local commands, never sourced from a pipeline receipt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    workers: int = Field(default=2, ge=1, le=8)
    timeout: int = Field(default=300, ge=1, le=86400)
    prepare: dict[str, list[str]] = {}
    analysis: dict[str, list[str]] = {}
    review: dict[str, list[str]] = {}
    critic: dict[str, list[str]] = {}

    @field_validator("prepare", "analysis", "review", "critic")
    @classmethod
    def safe_names(cls, items: dict[str, list[str]]) -> dict[str, list[str]]:
        """Use one output folder per name and require a real command."""
        for name, argv in items.items():
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", name):
                raise ValueError("invalid local task name")
            if not argv or not argv[0].strip() or any("\0" in x for x in argv):
                raise ValueError("empty or invalid command")
        return items


def _read(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_fields)
    if (
        not isinstance(data, dict)
        or data.get("receipt") != str(path)
        or not isinstance(data.get("phases"), list)
        or not isinstance(data.get("runs"), dict)
        or not all(
            isinstance(p, dict) and all(isinstance(p.get(key), str) for key in ("name", "status"))
            for p in data["phases"]
        )
    ):
        raise ValueError("wrong workflow receipt")
    if any(p.get("status") == "failed" for p in data["phases"]):
        raise NotReadyError(["workflow failed; no review packet"])
    return data, sha256_bytes(raw)


def _ready(data: dict[str, Any]) -> bool:
    run = data["runs"].get("main")
    if not run:
        return False
    if not isinstance(run, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        raise ValueError("invalid main run")
    phases = [p for p in data["phases"] if p.get("run") == run]
    if not phases or phases[-1]["name"] != "review" or phases[-1]["status"] == "running":
        return False
    required = ["main", "completion", "release", "export", "replay", "analyze", "review"]
    checks = [p for p in phases if p["name"] in required]
    if (
        [p["name"] for p in checks] != required
        or any(p["status"] != "passed" for p in checks[:-1])
        or checks[-1]["status"] not in ("unassessed", "passed")
    ):
        raise NotReadyError(["need a released main with successful replay and analysis"])
    return checks[-1]["status"] == "unassessed" or data.get("decision") == "review gate passed"


def _verify(path: Path, data: dict[str, Any]) -> Path:
    run = data["runs"]["main"]
    event = next(p for p in data["phases"] if p.get("run") == run and p["name"] == "export")
    hashes = event.get("artifacts")
    if (
        not isinstance(hashes, dict)
        or not hashes
        or canonical_digest(hashes) != event.get("manifest")
    ):
        raise ValueError("missing or invalid main manifest")
    directory = path.parent / run
    _validate(directory, hashes)
    return directory


def _batch(
    folder: Path, stage: str, tasks: Tasks, values: dict[str, str], record: dict[str, Any]
) -> None:
    pending = list(getattr(tasks, stage).items())
    if not pending:
        return
    active: dict[str, tuple[subprocess.Popen[bytes], float]] = {}
    jobs = record["tasks"]
    try:
        while pending or active:
            while pending and len(active) < tasks.workers:
                name, command = pending.pop(0)
                out = folder / stage / name
                out.mkdir(parents=True, mode=0o700)
                args = [str(out) if x == "{out}" else values.get(x, x) for x in command]
                key = stage + "/" + name
                identity = canonical_digest(hook_identity(command, "1"))
                if identity != record["commands"][key]:
                    raise ValueError(f"{key} command changed before launch")
                jobs[key] = {
                    "started": time.time(),
                    "identity": identity,
                }
                with (out / "task.log").open("xb") as log:
                    proc = subprocess.Popen(
                        args,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                active[key] = (proc, time.monotonic())
            for key, (proc, started) in list(active.items()):
                elapsed = time.monotonic() - started
                if proc.poll() is not None:
                    jobs[key].update(seconds=elapsed, exit_code=proc.returncode)
                    del active[key]
                    if proc.returncode:
                        raise NotReadyError([f"{key} failed, see {folder / key / 'task.log'}"])
                elif elapsed >= tasks.timeout:
                    raise NotReadyError([f"{key} exceeded {tasks.timeout}s"])
            if active:
                time.sleep(0.05)
    finally:
        for proc, _ in active.values():
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def handoff(root: Path, receipt: Path, config: Path, wait: int = 0) -> dict[str, Any]:
    """Keep preparation blind, fan out independent tasks and run objections last."""
    root = root.resolve()
    path = receipt.resolve(strict=True)
    if path.name != "receipt.json" or path.parent.parent != root / "exports/workflows":
        raise ValueError("choose an original receipt within this study")
    settings = config.read_bytes()
    tasks = Tasks.model_validate(tomllib.loads(settings.decode()))
    if any(x in ("{artifacts}", "{run}", "{work}") for cmd in tasks.prepare.values() for x in cmd):
        raise ValueError("preparation may only use {out}")
    data, _ = _read(path)
    if wait <= 0 and not _ready(data):
        raise NotReadyError(["pipeline incomplete; pass --wait-seconds to prepare while waiting"])
    folder = root / "exports/handoffs" / uuid.uuid4().hex
    if not folder.resolve().is_relative_to(root):
        raise ValueError("invalid handoff location")
    folder.mkdir(parents=True, mode=0o700)
    started = time.monotonic()
    record: dict[str, Any] = {
        "folder": str(folder),
        "config_sha256": sha256_bytes(settings),
        "receipt": str(path),
        "commands": {
            f"{stage}/{name}": canonical_digest(hook_identity(cmd, "1"))
            for stage in ("prepare", "analysis", "review", "critic")
            for name, cmd in getattr(tasks, stage).items()
        },
        "tasks": {},
        "status": "failed",
        "started": time.time(),
    }
    try:
        _batch(folder, "prepare", tasks, {}, record)
        while True:
            data, digest = _read(path)
            if _ready(data):
                break
            if time.monotonic() - started >= wait:
                raise NotReadyError(
                    ["workflow not ready before wait expired; pipeline was left alone"]
                )
            time.sleep(0.5)
        if file_sha256(config) != record["config_sha256"]:
            raise ValueError("task configuration changed while waiting")
        directory = _verify(path, data)
        record.update(
            run=directory.name,
            receipt_sha256=digest,
            ready_after_s=time.monotonic() - started,
        )
        values = {"{artifacts}": str(directory), "{run}": directory.name, "{work}": str(folder)}
        for stage in ("analysis", "review", "critic"):
            if getattr(tasks, stage):
                _batch(folder, stage, tasks, values, record)
                _verify(path, data)
                if file_sha256(config) != record["config_sha256"] or file_sha256(path) != digest:
                    raise ValueError("configuration or receipt changed during review")
        if file_sha256(config) != record["config_sha256"] or file_sha256(path) != digest:
            raise ValueError("configuration or receipt changed during handoff")
        record["status"] = "ready"
        return record
    finally:
        record["elapsed_s"] = time.monotonic() - started
        write_atomic(
            folder / "handoff.json",
            json.dumps(record, indent=2, allow_nan=False).encode(),
            mode=0o600,
        )
