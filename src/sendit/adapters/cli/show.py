"""Printing for people, or as JSON for programs."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterable, Sequence
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

from ...domain.primitives import format_duration

out = Console(highlight=False, soft_wrap=True)
err = Console(stderr=True, highlight=False, soft_wrap=True)

_COLORS = {
    "done": "green",
    "running": "cyan",
    "ready": "green",
    "failed": "red",
    "missing": "red",
    "stopped": "yellow",
    "cancelled": "yellow",
    "retired": "yellow",
}


class Mode:
    """Whether to print JSON. Set once, from `--json`."""

    json = False


def data(value: Any) -> None:
    """Print a value as one JSON document."""
    sys.stdout.write(json.dumps(value, indent=2, default=str) + "\n")


def say(text: str = "", style: str | None = None) -> None:
    """Print one line for people."""
    if not Mode.json:
        out.print(Text(text, style=style or ""))


def warn(text: str) -> None:
    """Print a warning where it cannot mix with results."""
    err.print(Text(f"Warning: {text}", style="yellow"))


def labelled(lines: Iterable[tuple[str, str]]) -> None:
    """Print short labelled lines in two columns."""
    lines = list(lines)
    width = max((len(name) for name, _ in lines), default=0) + 2
    for name, text in lines:
        out.print(Text(name.ljust(width), style="bold"), Text(text), sep="")


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    """Print a plain table."""
    grid = Table(box=None, pad_edge=False, header_style="bold", padding=(0, 2, 0, 0))
    for name in headers:
        grid.add_column(name, overflow="fold")
    for row in rows:
        cells = ["" if cell is None else str(cell) for cell in row]
        grid.add_row(*(Text(cell, style=_COLORS.get(cell, "")) for cell in cells))
    out.print(grid)


def since(start: float | None, end: float | None = None) -> str:
    """Return how long something took, or has taken so far."""
    if start is None:
        return ""
    return format_duration(max(0.0, (time.time() if end is None else end) - start))


def run_line(run: dict[str, Any]) -> str:
    """Say where a run stands in one sentence."""
    jobs = run["jobs"]
    parts = [f"{jobs.get('done', 0)} of {jobs['total']} jobs done"]
    parts += [f"{jobs[k]} {k}" for k in ("running", "waiting", "failed", "missing") if k in jobs]
    if run["budget_usd"] is not None:
        parts.append(f"${run['spent_usd']:.2f} of ${run['budget_usd']:.2f} spent")
    if run["note"]:
        parts.append(run["note"])
    return " · ".join(parts)


def run_status(run: dict[str, Any]) -> None:
    """Print one run with its jobs and machines."""
    state = "running" if run["active"] else run["outcome"]
    ends = run["finished_at"]
    head = (
        f"{run['run']}  {run['study']}  {run['mode']}  {state}  {since(run['submitted_at'], ends)}"
    )
    out.print(Text(head, style="bold"))
    say(run_line(run))
    if run["reason"]:
        say(f"Reason: {run['reason']}")
    if run["scores_hidden"]:
        say("Scores stay hidden until every job is done. Use --peek to look early")
    if startup := _startup_line(run):
        say(f"Startup   {startup}", "dim")
    say()
    table(
        ("Job", "Status", "Try", "Time", "Where", "Detail"),
        [
            (
                job["key"],
                job["status"],
                job["attempt"] or "",
                "reused" if job["reused"] else since(job["started_at"], job["ended_at"]),
                " ".join(job["nodes"]),
                _detail(job),
            )
            for job in run["job_list"]
        ],
    )
    live = [node for node in run["machines"] if node["status"] != "released"]
    if live:
        say()
        table(
            ("Machine", "Status", "GPUs", "$/hour", "Detail"),
            [
                (n["name"], n["status"], _gpus(n), f"{n['hourly_usd']:.2f}", n["reason"])
                for n in live
            ],
        )


def _startup_line(run: dict[str, Any]) -> str:
    measured = [
        m
        for m in run.get("machines", ())
        if not m.get("local")
        and (m.get("boot_seconds") is not None or m.get("prepare_seconds") is not None)
    ]
    if not measured:
        return ""
    boot = max((float(m.get("boot_seconds") or 0.0) for m in measured), default=0.0)
    prep = max((float(m.get("prepare_seconds") or 0.0) for m in measured), default=0.0)
    total = boot + prep
    if total < 1.0:
        return ""
    rate = sum(float(m.get("hourly_usd") or 0.0) for m in measured)
    cost = f", ${rate * total / 3600:.2f}" if rate > 0 else ""
    return f"boot {boot:.0f}s · install {prep:.0f}s ({total:.0f}s before first job{cost})"


def _gpus(node: dict[str, Any]) -> str:
    return f"{node['gpus']} × {node['gpu_model'] or 'GPU'}" if node["gpus"] else ""


def _detail(job: dict[str, Any]) -> str:
    notes: list[str] = []
    if failure := job["failure"]:
        text = failure.get("message") or failure.get("reason") or ""
        if text.strip():
            notes.append(text.strip().splitlines()[0][:120])
    elif job["values"]:
        notes.append("  ".join(f"{k}={v:.6g}" for k, v in list(job["values"].items())[:3]))
    elif job["checkpoint_step"]:
        phase = job.get("checkpoint_phase")
        if phase:
            notes.append(f"checkpoint {phase} step {job['checkpoint_step']}")
        else:
            notes.append(f"checkpoint at step {job['checkpoint_step']}")
    if bad := job.get("non_finite"):
        notes.append("non-finite: " + ", ".join(f"{k}={v}" for k, v in sorted(bad.items())[:3]))
    if logged := job.get("non_finite_logged"):
        notes.append(
            "NaN/Inf logged: " + ", ".join(f"{k}×{n}" for k, n in sorted(logged.items())[:3])
        )
    return " · ".join(notes)


def failures(run: dict[str, Any]) -> None:
    """Print the full reason for every job that failed."""
    for job in run["job_list"]:
        failure = job["failure"]
        if job["status"] == "failed" and failure:
            say()
            say(f"{job['key']} failed: {failure.get('message') or failure.get('reason')}", "red")
            if failure.get("traceback"):
                say(failure["traceback"].rstrip())
