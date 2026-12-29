"""Combine coordinator machine time with private local workflow receipts."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ...application.profiling import empty_phases
from ...application.timing import reconcile, sanitize_spans
from ..client import Client
from ..files import write_atomic
from . import show

_LOCAL = {
    "doctor": "bookkeeping",
    "plan": "bookkeeping",
    "replan": "bookkeeping",
    "catalog": "bookkeeping",
    "resource_request": "bookkeeping",
    "export": "artifact_transfer",
    "verify": "verification",
    "replay": "verification",
    "analyze": "analysis",
    "review": "review",
    "smoke_gate": "review",
}


def record_time(root: Path, run: str, name: str, start: float) -> None:
    """Record standalone CLI overhead in a study without altering the run or its exports."""
    seconds = time.monotonic() - start
    folder = root / "exports/workflows/timings"
    try:
        if not (root / "study.toml").is_file() or not folder.resolve().is_relative_to(
            root.resolve()
        ):
            return
        event = {"run": run, "name": name, "seconds": seconds, "status": "passed"}
        raw = json.dumps({"runs": {}, "phases": [event]}).encode()
        write_atomic(folder / f"{uuid.uuid4().hex}.json", raw, mode=0o600)
    except OSError:
        show.warn("Could not save optional workflow timing")


def _receipts(project: Path) -> Iterable[Path]:
    roots = {project, Path.cwd().resolve()}
    roots.update(p.parent for p in project.glob("*/study.toml"))
    for root in roots:
        yield from root.glob("exports/workflows/*/receipt.json")
        yield from root.glob("exports/workflows/timings/*.json")


def add_local(rows: list[dict[str, Any]], paths: Iterable[Path]) -> int:
    """Count each completed local operation once, including failed checks and manual replays."""
    selected = {r["run"]: r for r in rows}
    ignored = 0
    for path in set(paths):
        try:
            doc = json.loads(path.read_text())
            runs = doc["runs"]
            for event in doc["phases"]:
                run_id = event.get("run")
                if event["name"] in ("smoke", "main", "practice") and run_id in selected:
                    plan = event.get("environment") or {}
                    for machine in selected[run_id].get("startup", []):
                        if plan.get("lock_sha256") != machine["lock"]:
                            continue
                        machine["registry_verified"] = (
                            plan["verified"] == machine["chosen_digest"]
                            if plan.get("verified")
                            else None
                        )
                        machine["base_digest"] = plan.get("base_digest")
                        machine["platform"] = plan.get("platform")
                        machine["build_identity"] = plan.get("env_hash")
                        machine["matching_locks"] = plan.get("matching_locks")
                        machine["candidate_count"] = plan.get("candidate_count")
                        machine["selection_reason"] = plan.get("reason")

                phase = _LOCAL.get(event["name"])
                run = event.get("run") or runs.get("smoke") or runs.get("practice")
                if not phase or run not in selected or event["status"] not in ("passed", "failed"):
                    continue
                seconds = float(event["seconds"])
                if not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("invalid duration")
                row = selected[run]
                spans, bad = sanitize_spans(event.get("intervals", []), seconds)
                if row.get("counters_hidden"):
                    spans = []
                _, nested = reconcile(spans, seconds)
                row.setdefault("hooks", []).append(
                    dict(
                        name=event["name"],
                        status=event["status"],
                        seconds=seconds,
                        intervals=spans,
                        incomplete=bad or bool(event.get("timing_incomplete")),
                        **nested,
                    )
                )
                record = selected[run]["phases"][phase]
                record["seconds"] += seconds
                record["samples"] += 1
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            ignored += 1
    return ignored


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Group comparable startup observations by environment and configuration."""
    phases = empty_phases()
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        for phase, totals in phases.items():
            for field in totals:
                totals[field] += row["phases"].get(phase, {}).get(field, 0)
        for node in row["startup"]:
            fields = ("backend", "gpu", "gpus", "lock", "python", "base", "baked", "volume")
            fields += (
                "source",
                "verified_hit",
                "chosen_digest",
                "fallback",
                "base_digest",
                "platform",
                "build_identity",
                "registry_verified",
            )
            key = tuple(node.get(k) for k in fields)
            group = groups.setdefault(
                key, {**{k: node.get(k) for k in fields}, "machines": 0, "seconds": 0.0, "usd": 0.0}
            )
            group["machines"] += 1
            group["seconds"] += node["seconds"]
            group["usd"] += node["usd"]
    for group in groups.values():
        group["mean_seconds"] = group["seconds"] / group["machines"]
        group["mean_usd"] = group["usd"] / group["machines"]
    return {
        "runs": rows,
        "phases": phases,
        "spent_usd": sum(r["spent_usd"] for r in rows),
        "startup_groups": list(groups.values()),
        "machine_seconds": sum(r.get("machine_seconds", 0.0) for r in rows),
        "local_seconds": sum(e["seconds"] for r in rows for e in r.get("hooks", [])),
        "accounting": (
            "Machine seconds include retries. Concurrent attempts split a machine evenly. "
            "Installation includes preparation. Provisioning includes image pull unless separately observed. "
            "Worker offsets use one clock per machine. Their placement within the coordinator window is approximate. "
            "Nested phases count toward the child, simultaneous phases toward overlap. "
            "Uninstrumented stages use stage names for evaluation, otherwise training. Artifact transfer includes "
            "measured output publication and local downloads. Unclassified includes idle "
            "time and gaps. Local seconds come from receipts and carry no cloud charge. "
            "Zero samples means unmeasured. Dollar estimates use recorded machine rates. "
            "Only verified worker locks count as hits. Unknown source means no runtime measurement."
        ),
    }


def profile(client: Client, limit: int) -> dict[str, Any]:
    """Combine local receipts with a single bounded read from the coordinator."""
    rows = client.call("profile", limit=limit)
    ignored = add_local(rows, _receipts(client.settings.project))
    return {**summarize(rows), "invalid_receipts": ignored}


def display(report: dict[str, Any]) -> None:
    """Show missing values separately from measured zero dollars."""

    def phases(data: dict[str, Any]) -> list[tuple[str, ...]]:
        return [
            (name, f"{p['seconds']:.3f}", f"${p['usd']:.5f}") if p["samples"] else (name, "—", "—")
            for name, p in data.items()
        ]

    show.say(f"{len(report['runs'])} runs · ${report['spent_usd']:.5f} estimated")
    show.table(("Phase", "Seconds", "Est. USD"), phases(report["phases"]))
    for row in report["runs"]:
        show.say(
            f"{row['run']} {row['study']} · {row['outcome']} · {row['wall_seconds']:.2f}s wall · ${row['spent_usd']:.5f}"
        )
        show.say(
            "  "
            + " · ".join(f"{p} {s}s {cost}" for p, s, cost in phases(row["phases"]) if s != "—")
        )
        measured = [t for a in row.get("attempts", []) for t in a["transfers"]]
        if measured:
            size = sum(t["bytes"] or 0 for t in measured)
            work = sum(t["seconds"] for t in measured)
            modes = ", ".join(sorted({t["mode"] for t in measured}))
            show.say(
                f"  {modes} · {len(measured)} transfers · {size:,.0f} observed bytes · {work:.2f}s combined"
            )
    if report["startup_groups"]:
        show.table(
            (
                "Backend",
                "GPU",
                "Lock",
                "Python",
                "Base",
                "Baked",
                "Volume",
                "Runtime",
                "N",
                "Mean s",
                "Mean USD",
            ),
            [
                (
                    g["backend"],
                    f"{g['gpus']}×{g['gpu'] or 'CPU'}",
                    g["lock"][:10],
                    g["python"],
                    g["base"] or "default",
                    str(g["baked"]),
                    str(g["volume"]),
                    str(g.get("source") or "unknown"),
                    str(g["machines"]),
                    f"{g['mean_seconds']:.2f}",
                    f"${g['mean_usd']:.4f}",
                )
                for g in report["startup_groups"]
            ],
        )
    show.say(report["accounting"])
    if report["invalid_receipts"]:
        show.warn(f"{report['invalid_receipts']} incomplete or invalid local receipts")
