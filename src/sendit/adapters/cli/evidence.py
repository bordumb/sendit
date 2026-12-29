"""Local workflow evidence. Hooks never receive a path into the blob store."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import tomllib
import uuid
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator, model_validator

from ...application.bundling import file_sha256
from ...application.timing import sanitize_spans
from ...domain.primitives import canonical_digest
from ..client import Client, NotReadyError
from ..files import write_atomic
from . import show


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON in local evidence before checking its identity."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate fields")
    return obj


class Checks(BaseModel):
    """Explicitly trusted commands. Each must exit zero before the next can start."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    version: str = Field(default="1", min_length=1)
    timeout: PositiveFloat = 3600
    smoke_usd: PositiveFloat | None = None
    auto_size: bool = False
    reduced_smoke: bool = False
    max_output_bytes: int | None = Field(default=None, gt=0, strict=True)
    verify: list[str] | None = None
    smoke_gate: list[str] | None = None
    replay: list[str] | None = None
    analyze: list[str] | None = None
    review: list[str] | None = None

    @field_validator("verify", "smoke_gate", "replay", "analyze", "review")
    @classmethod
    def valid_command(cls, value: list[str] | None) -> list[str] | None:
        """Reject empty or malformed commands before launching anything."""
        if value is not None and (
            not value or not value[0].strip() or any("\x00" in x for x in value)
        ):
            raise ValueError("hooks require an executable and valid arguments")
        return value

    @model_validator(mode="after")
    def _requires_evidence(self) -> Self:
        if self.reduced_smoke and not (self.verify and self.smoke_gate):
            raise ValueError("reduced_smoke requires verify and smoke_gate")
        if self.max_output_bytes and not self.reduced_smoke:
            raise ValueError("max_output_bytes requires reduced_smoke")
        return self

    @classmethod
    def load(cls, path: Path | None) -> Checks:
        """Never discover or execute a hook file implicitly."""
        return cls.model_validate(tomllib.loads(path.read_text())) if path else cls()


class Journal:
    """One durable, private receipt per invocation, including partial failures."""

    def __init__(self, root: Path) -> None:
        """Create a fresh directory so retries never replace old evidence."""
        self.folder = root / "exports" / "workflows" / uuid.uuid4().hex
        if not self.folder.resolve().is_relative_to(root.resolve()):
            raise ValueError("workflow output escapes the study")
        self.folder.mkdir(parents=True, mode=0o700)
        self.path = self.folder / "receipt.json"
        self.started = time.monotonic()
        self.data: dict[str, Any] = {
            "receipt": str(self.path),
            "timing_version": 1,
            "runs": {},
            "phases": [],
            "decision": "unassessed",
        }
        self.save()
        show.say(f"Workflow receipt {self.path}")

    def save(self) -> None:
        """Publish a complete snapshot on every transition."""
        write_atomic(
            self.path, json.dumps(self.data, indent=2, allow_nan=False).encode(), mode=0o600
        )

    @contextmanager
    def phase(self, name: str, **fields: Any) -> Generator[dict[str, Any]]:
        """Record timing, including failed and interrupted attempts."""
        item = {"name": name, "started": time.time(), "status": "running", **fields}
        self.data["phases"].append(item)
        self.save()
        start = time.monotonic()
        show.say(name)
        try:
            yield item
        except BaseException as exc:
            item.update(status="failed", error=type(exc).__name__)
            if name in {"recover", "resource_request", "replan"} and isinstance(exc, NotReadyError):
                item["reason"] = str(exc)
            raise
        else:
            if item["status"] == "running":
                item["status"] = "passed"
        finally:
            item["seconds"] = time.monotonic() - start
            self.data["wall_seconds"] = time.monotonic() - self.started
            self.save()


def _safe(text: str) -> PurePosixPath:
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe artifact path {text!r}")
    return path


def _validate(folder: Path, expected: dict[str, str]) -> None:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("export directory replaced")
    actual = {}
    for file in folder.rglob("*"):
        if file.is_symlink():
            raise ValueError("symlink in export")
        if file.is_file():
            actual[file.relative_to(folder).as_posix()] = file_sha256(file)
    if actual != expected:
        raise ValueError("export contents differ from recorded hashes")


def export(
    client: Client, journal: Journal, run: str, *, jobs: set[str] | None = None
) -> tuple[Path, dict[str, str]]:
    """Download exactly one run and verify all file identities, even for a single job."""
    with journal.phase("export", run=run) as event:
        response = client.call("files", run=run, job=None)
        if response["run"] != run:
            raise ValueError("wrong run returned by files")
        directory = journal.folder / _safe(run)
        directory.mkdir()
        items = response["files"]
        exported = {item["job"] for item in items}
        if jobs is not None and jobs != exported:
            raise NotReadyError(["smoke export does not cover exactly the planned jobs"])
        several = len(exported) > 1
        hashes: dict[str, str] = {}
        event["artifacts"] = hashes
        if not items:
            raise ValueError("no run artifacts available to verify")
        for item in items:
            if not item["stored"]:
                raise ValueError(f"missing artifact {item['path']}")
            relative = _safe(item["path"])
            if several:
                relative = _safe(item["job"]) / relative
            name = str(relative)
            dest = directory / relative
            if name in hashes or dest.exists():
                raise ValueError(f"duplicate export path {name}")
            client.connection.files.fetch(item["sha256"], dest)
            dest.chmod(0o400)
            hashes[name] = item["sha256"]
        _validate(directory, hashes)
        event["manifest"] = canonical_digest(hashes)
        for directory_entry in directory.rglob("*"):
            if directory_entry.is_dir():
                directory_entry.chmod(0o500)
        directory.chmod(0o500)
        return directory, hashes


def hook_identity(command: list[str], version: str) -> dict[str, Any]:
    """Fingerprint the executable, arguments and explicit input files of a trusted hook."""
    binary = shutil.which(command[0])
    inputs = [Path(binary)] if binary else []
    inputs.extend(Path(x) for x in command[1:] if Path(x).is_file())
    return {
        "argv": command,
        "version": version,
        "files": [file_sha256(p) for p in inputs],
    }


def check(
    name: str, checks: Checks, journal: Journal, run: str, directory: Path, hashes: dict[str, str]
) -> bool:
    """Run one local verifier, record its identity and check for input mutation."""
    command: list[str] | None = getattr(checks, name)
    with journal.phase(name, run=run, version=checks.version) as event:
        if not command:
            event["status"] = "unassessed"
            return False
        values = {"{run}": run, "{artifacts}": str(directory), "{work}": str(journal.folder)}
        argv = [values.get(arg, arg) for arg in command]
        identity = hook_identity(command, checks.version)
        log = journal.folder / f"{name}.log"
        event.update(
            verifier=canonical_digest(identity),
            log=log.name,
            key=canonical_digest([run, hashes, identity]),
        )
        journal.save()
        _validate(directory, hashes)
        timers = journal.folder / f".{name}-{uuid.uuid4().hex}.jsonl"
        origin = time.monotonic()
        with log.open("xb") as stream:
            try:
                with subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={
                        **os.environ,
                        "SENDIT_RUN_ID": run,
                        "SENDIT_PHASE_FILE": str(timers),
                        "SENDIT_PHASE_ZERO": str(origin),
                    },
                ) as result:
                    try:
                        result.wait(timeout=checks.timeout)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        # A hook may be a wrapper around another long-running process.
                        if result.poll() is None:
                            with suppress(ProcessLookupError):
                                os.killpg(result.pid, signal.SIGKILL)
                        raise
            except subprocess.TimeoutExpired as exc:
                raise NotReadyError([f"{name} timed out, see {log}"]) from exc
            finally:
                if timers.exists():
                    try:
                        if (
                            timers.is_symlink()
                            or not timers.is_file()
                            or timers.stat().st_size > 512 * 1024
                        ):
                            raise ValueError("invalid timing file")
                        rows = [json.loads(line) for line in timers.read_bytes().splitlines()]
                        event["intervals"], event["timing_incomplete"] = sanitize_spans(
                            rows, time.monotonic() - origin
                        )
                    except (OSError, ValueError, RecursionError):
                        event["timing_incomplete"] = True
                _validate(directory, hashes)
        event["exit_code"] = result.returncode
        if result.returncode:
            raise NotReadyError([f"{name} exited {result.returncode}, see {log}"])
        return True
