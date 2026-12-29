"""Recover a released pipeline smoke without trusting a receipt to supply code or plans."""

from __future__ import annotations

import fcntl
import json
import math
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...domain.primitives import canonical_digest, sha256_bytes
from ...domain.study import Mode
from ..client import Client, NotReadyError, Report
from . import resources
from .evidence import Checks, Journal, hook_identity, unique_fields


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise NotReadyError([reason])


def _plan(report: Report) -> str:
    # Max spend is checked separately. Prices and stock must be refreshed on recovery.
    return canonical_digest(
        [
            report.submission.model_dump(mode="json", exclude={"request_id", "max_usd"}),
            resources.environment_id(report),
            report.paid,
        ]
    )


def _hooks(checks: Checks) -> dict[str, Any]:
    # Never store command text or load a command from a receipt.
    other = checks.model_dump(exclude={"verify", "version"})
    for name in ("smoke_gate", "replay", "analyze", "review"):
        if command := other[name]:
            other[name] = hook_identity(command, "")
    return {
        "policy": canonical_digest(other),
        "version": checks.version,
        "verifier": canonical_digest(hook_identity(checks.verify, checks.version))
        if checks.verify
        else None,
    }


def binding(
    journal: Journal, checks: Checks, practice: Report, test: Report, main: Report, no_cache: bool
) -> dict[str, Any]:
    """Commit to the planned work and checks in the coordinator's smoke request ID."""
    return {
        "schema": 1,
        "workflow": journal.folder.name,
        "practice_run": journal.data["runs"]["practice"],
        "practice_request": practice.submission.request_id,
        "practice": _plan(practice),
        "smoke": _plan(test),
        "main": _plan(main),
        "no_cache": no_cache,
        "budget": journal.data["budget"],
        **_hooks(checks),
    }


def request_id(report: Report, request: str) -> None:
    """Use the coordinator's durable idempotency key, even across lost submit replies."""
    report.submission = report.submission.model_copy(update={"request_id": request})


def snapshot(status: dict[str, Any]) -> str:
    """Identify the coordinator evidence that was available at release."""
    fields = (
        "run",
        "request_id",
        "study",
        "mode",
        "purpose",
        "outcome",
        "spent_usd",
        "target",
        "environment",
        "submitted_at",
        "finished_at",
    )
    data = {k: status.get(k) for k in fields}
    # Live counters disappear when a local coordinator restarts between workflows.
    for rows in ("machines", "job_list"):
        data[rows] = [{k: v for k, v in row.items() if k != "live"} for row in status.get(rows, ())]
    return canonical_digest(data)


@contextmanager
def exclusive(journal: Journal, source: Path | None) -> Generator[Path | None]:
    """Serialize the original and all local recoveries without editing prior evidence."""
    path = journal.path if source is None else source.resolve(strict=True)
    _require(
        path.name == "receipt.json"
        and path.parent.parent == journal.folder.parent.resolve()
        and path.is_file(),
        "choose the original pipeline receipt from this study's exports/workflows",
    )
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise NotReadyError(["the original workflow or a recovery is still running"]) from exc
        yield path if source is not None else None
    finally:
        os.close(fd)


@dataclass
class Previous:
    """A past receipt is a reference to evidence, never authority to spend."""

    path: Path
    digest: str
    binding: dict[str, Any]
    run: str
    release: dict[str, Any]
    manifest: str | None

    @classmethod
    def read(cls, path: Path) -> Previous:
        """Require an original completed release stopped before any main attempt."""
        raw = path.read_bytes()
        try:
            data = json.loads(raw, object_pairs_hook=unique_fields)
            b = data["smoke_binding"]
            amounts = b["budget"]
            _require(
                set(amounts) == {"limit", "smoke", "main"}
                and all(
                    value is None
                    or (type(value) in (int, float) and math.isfinite(value) and value > 0)
                    for value in amounts.values()
                ),
                "invalid original budget",
            )
            phases = data["phases"]
            run = data["runs"]["smoke"]
            prefix = [
                "practice",
                "completion",
                "release",
                "doctor",
                "plan",
                "smoke",
                "completion",
                "release",
            ]
            _require(
                data["receipt"] == str(path)
                and b["workflow"] == path.parent.name
                and {"practice", "smoke", "main", "policy", "no_cache", "version", "verifier"}
                <= b.keys()
                and b["schema"] == 1
                and b["budget"] == data["budget"]
                and data["runs"] == {"practice": b["practice_run"], "smoke": run}
                and isinstance(run, str)
                and bool(run)
                and [p["name"] for p in phases[:8]] == prefix
                and all(p["status"] == "passed" for p in phases[:8])
                and all(p["run"] == b["practice_run"] for p in phases[:3])
                and phases[0]["request_id"] == b["practice_request"]
                and all(p["run"] == run for p in phases[5:8])
                and phases[5]["request_id"] == canonical_digest(b)
                and phases[7]["evidence"]
                and "spent_usd" in phases[7],
                "missing or mismatched practice, smoke or release evidence",
            )
            manifest = None
            steps = ["export", "verify", "resource_request", "smoke_gate", "approval", "replan"]
            for i, event in enumerate(phases[8:], start=8):
                name = event["name"]
                _require(
                    name in steps and (i >= 10 or name == steps[0]),
                    "main already attempted or unexpected workflow phase",
                )
                steps = steps[steps.index(name) + 1 :]
                if event["status"] not in ("passed", "unassessed"):
                    _require(
                        i == len(phases) - 1
                        and (
                            event["status"] == "running"
                            or event.get("error") == "KeyboardInterrupt"
                            or (name == "verify" and event["status"] == "failed")
                        ),
                        "only an interruption or local verify failure can be recovered",
                    )
                if name == "export" and event["status"] == "passed":
                    manifest = event["manifest"]
                    _require(
                        event["run"] == run and manifest == canonical_digest(event["artifacts"]),
                        "invalid prior export manifest",
                    )
                if name == "verify":
                    _require(
                        event["run"] == run
                        and bool(manifest)
                        and event.get("verifier", b["verifier"]) == b["verifier"],
                        "prior verification identity changed during the workflow",
                    )
            return cls(path, sha256_bytes(raw), b, run, phases[7], manifest)
        except (
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            RecursionError,
            json.JSONDecodeError,
            OverflowError,
        ) as exc:
            raise NotReadyError(["incomplete or legacy receipt, start a fresh pipeline"]) from exc

    def limit(self, requested: float | None) -> float | None:
        """Keep the original allocation even when a larger limit is offered."""
        old = self.binding["budget"]["limit"]
        return requested if old is None or requested is None else min(requested, old)

    def validate(
        self,
        journal: Journal,
        checks: Checks,
        practice: Report,
        test: Report,
        main: Report,
        no_cache: bool,
        allow_verifier_change: bool,
    ) -> None:
        """Recompile all inputs locally, including main-only work absent from smoke."""
        b = self.binding
        current = _hooks(checks)
        _require(
            b["practice"] == _plan(practice)
            and b["smoke"] == _plan(test)
            and b["main"] == _plan(main)
            and b["no_cache"] == no_cache
            and resources.environment_id(test) == resources.environment_id(main),
            "practice, smoke, main, target or environment changed since the original plan",
        )
        _require(
            bool(b["verifier"]) and bool(checks.verify) and current["policy"] == b["policy"],
            "resume requires the original check policy and a trusted verify command",
        )
        changed = current["verifier"] != b["verifier"]
        _require(
            not changed or allow_verifier_change,
            "verifier changed, inspect the fix before using --allow-verifier-change",
        )
        journal.data["recovery"].update(
            original_verifier=b["verifier"],
            original_version=b["version"],
            verifier_changed=changed,
            allow_verifier_change=allow_verifier_change,
            **current,
        )
        request_id(test, canonical_digest(b))

    def check_live(self, client: Client, test: Report, main: Report) -> dict[str, Any]:
        """Check fresh jobs, complete release and the absence of intervening runs."""
        sub = test.submission
        study = sub.document.study.name
        recent = client.call("runs", study=study, limit=2)
        _require(
            [r["run"] for r in recent] == [self.run, self.binding["practice_run"]]
            and recent[0]["request_id"] == sub.request_id
            and recent[1]["request_id"] == self.binding["practice_request"]
            and recent[1]["mode"] == Mode.PRACTICE
            and recent[1]["outcome"] == "done"
            and not client.call("runs", study=study, status="running", limit=1)
            and not main.done,
            "smoke superseded, active study run or main work already submitted",
        )
        status = client.status(self.run)
        _require(
            status["run"] == self.run
            and status["study"] == study
            and status["request_id"] == sub.request_id
            and status["purpose"] == "smoke"
            and status["mode"] == Mode.PRACTICE
            and status["outcome"] == "done"
            and not status["active"]
            and not status["scores_hidden"]
            and status["finished_at"] is not None
            and status["target"] == sub.target.model_dump(mode="json", exclude_defaults=True),
            "coordinator could not confirm the original completed smoke",
        )
        jobs = status["job_list"]
        _require(
            bool(jobs)
            and not test.done
            and not status["reused"]
            and sorted(j["id"] for j in jobs) == sorted(sub.plan.by_id)
            and all(
                j["status"] == "done"
                and j["reused"] is False
                and type(j["attempt"]) is int
                and j["attempt"] == 1
                and j["resumed_from"] is None
                and not j.get("from_run")
                and j["usage"]
                and j["usage"].get("seconds") is not None
                for j in jobs
            ),
            "smoke requires fresh first-attempt results for exactly the planned jobs",
        )
        machines = status["machines"]
        _require(
            bool(machines)
            and all(
                m["status"] == "released"
                and m["released_at"] is not None
                and m["ready_at"] is not None
                for m in machines
            ),
            "smoke lacks complete machine release evidence",
        )
        resources.check_runtime(test, machines, require_known=True)
        spent = status["spent_usd"]
        _require(
            type(spent) in (int, float)
            and math.isfinite(spent)
            and 0 <= spent <= (sub.max_usd or 0)
            and self.release["spent_usd"] == spent,
            "invalid smoke spending or allocation exceeded",
        )
        _require(snapshot(status) == self.release["evidence"], "coordinator smoke evidence changed")
        _require(sha256_bytes(self.path.read_bytes()) == self.digest, "original receipt changed")
        if main.paid:
            lease = main.submission.target.lease
            _require(
                bool(
                    lease
                    and not main.offers["problem"]
                    and any(
                        o["stock"] != "none"
                        and o["gpus"] == main.forecast.gpus
                        and o["hourly_usd"] is not None
                        and 0 < o["hourly_usd"] <= lease.hourly(o["gpus"])
                        for o in main.offers["offers"]
                    )
                ),
                "recovery requires a live in-budget main price",
            )
        return status

    def recheck(
        self, client: Client, journal: Journal, checks: Checks, test: Report, final: Report
    ) -> None:
        """Close the window while the local verifier and gate ran."""
        current = _hooks(checks)
        verify = next(p for p in journal.data["phases"] if p["name"] == "verify")
        _require(
            current["policy"] == self.binding["policy"]
            and verify["status"] == "passed"
            and current["verifier"] == verify["verifier"] == journal.data["recovery"]["verifier"]
            and resources.environment_id(test) == resources.environment_id(final),
            "checks or environment changed during recovery",
        )
        self.check_live(client, test, final)
