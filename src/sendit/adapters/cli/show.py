"""Printing for people, or as JSON for programs."""

from __future__ import annotations

import csv
import io
import json
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.table import Table
from rich.text import Text

from ...application.live import sparkline as render_sparkline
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

_PREFERRED_METRICS = (
    "loss",
    "train_loss",
    "val_loss",
    "acc",
    "val_acc",
    "score",
    "grad_norm",
    "gnorm",
)

_TREND_ARROWS = {"up": "↑", "down": "↓", "flat": "—"}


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


def _build_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> Table:
    grid = Table(box=None, pad_edge=False, header_style="bold", padding=(0, 2, 0, 0))
    for name in headers:
        grid.add_column(name, overflow="fold")
    for row in rows:
        cells = ["" if cell is None else str(cell) for cell in row]
        grid.add_row(*(Text(cell, style=_COLORS.get(cell, "")) for cell in cells))
    return grid


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    """Print a plain table."""
    out.print(_build_table(headers, rows))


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
    if run.get("active"):
        burn = float(run.get("burn_rate_usd_hr") or 0.0)
        if burn > 0:
            parts.append(f"${burn:.2f}/h")
        est_s = run.get("est_remaining_seconds")
        if isinstance(est_s, int | float) and est_s > 0:
            est_usd = run.get("est_remaining_usd")
            usd_note = f" (~${float(est_usd):.2f})" if isinstance(est_usd, int | float) and est_usd > 0 else ""
            parts.append(f"ETA ~{format_duration(float(est_s))}{usd_note}")
    if run["note"]:
        parts.append(run["note"])
    return " · ".join(parts)


def render_status(run: dict[str, Any]) -> Group:
    """Build a Rich renderable for one run (reused by one-shot `status` and `--watch`)."""
    blocks: list[RenderableType] = []
    state = "running" if run["active"] else run["outcome"]
    ends = run["finished_at"]
    head = (
        f"{run['run']}  {run['study']}  {run['mode']}  {state}  {since(run['submitted_at'], ends)}"
    )
    blocks.append(Text(head, style="bold"))
    blocks.append(Text(run_line(run)))
    if run["reason"]:
        blocks.append(Text(f"Reason: {run['reason']}"))
    if run["scores_hidden"]:
        blocks.append(Text("Scores stay hidden until every job is done. Use --peek to look early"))
    if startup := _startup_line(run):
        blocks.append(Text(f"Startup   {startup}", style="dim"))
    blocks.append(Text(""))
    specs: Mapping[str, Mapping[str, Any]] = run.get("metrics") or {}
    blocks.append(
        _build_table(
            ("Job", "Status", "Try", "Time", "Where", "Detail"),
            [
                (
                    job["key"],
                    job["status"],
                    job["attempt"] or "",
                    "reused" if job["reused"] else since(job["started_at"], job["ended_at"]),
                    " ".join(job["nodes"]),
                    _detail(job, specs),
                )
                for job in run["job_list"]
            ],
        )
    )
    live = [node for node in run["machines"] if node["status"] != "released"]
    if live:
        blocks.append(Text(""))
        blocks.append(
            _build_table(
                ("Machine", "Status", "GPUs", "$/hour", "Live load"),
                [
                    (
                        n["name"],
                        n["status"],
                        _gpus(n),
                        f"{n['hourly_usd']:.2f}",
                        _machine_detail(n),
                    )
                    for n in live
                ],
            )
        )
    return Group(*blocks)


def run_status(run: dict[str, Any]) -> None:
    """Print one run with its jobs and machines."""
    out.print(render_status(run))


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
    if not node["gpus"]:
        return ""
    vram = f" {node['vram_gb']:.0f}G" if node.get("vram_gb") else ""
    return f"{node['gpus']} × {node['gpu_model'] or 'GPU'}{vram}"


def _machine_detail(node: dict[str, Any]) -> str:
    live = node.get("live") or {}
    parts: list[str] = []
    if isinstance(live.get("gpu_percent"), int | float):
        parts.append(f"GPU {float(live['gpu_percent']):.0f}%")
    if isinstance(live.get("vram_gb"), int | float):
        total = live.get("vram_total_gb") or node.get("vram_gb")
        if isinstance(total, int | float) and total > 0:
            parts.append(f"VRAM {float(live['vram_gb']):.1f}/{float(total):.0f}G")
        else:
            parts.append(f"VRAM {float(live['vram_gb']):.1f}G")
    if isinstance(live.get("cpu_percent"), int | float):
        parts.append(f"CPU {float(live['cpu_percent']):.0f}%")
    if isinstance(live.get("running"), int) and live["running"] > 0:
        n = live["running"]
        parts.append(f"{n} job{'s' if n != 1 else ''}")
    if parts:
        return " · ".join(parts)
    return str(node.get("reason") or "")


def _fmt_value(value: float, spec: Mapping[str, Any] | None) -> str:
    if spec and spec.get("format"):
        try:
            return format(value, str(spec["format"]))
        except (TypeError, ValueError):
            pass
    return f"{value:.4g}"


def _pick_headline_keys(
    values: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]], limit: int = 3
) -> list[str]:
    available = list(values.keys())
    if not available:
        return []
    headlines = [k for k in specs if specs[k].get("headline") and k in values]
    if headlines:
        return headlines[:limit]
    preferred = [k for k in _PREFERRED_METRICS if k in values]
    rest = [k for k in available if k not in preferred and "/" not in k]
    chosen = (preferred + rest)[:limit]
    return chosen or available[:limit]


def _format_live_ticker(
    live: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    parts: list[str] = []
    progress = live.get("progress") or {}
    phase = str(progress.get("phase") or "")
    step = progress.get("step")
    total = progress.get("total")
    if step is not None and total:
        pct = min(100, max(0, int(round(100.0 * int(step) / int(total)))))
        prefix = f"{phase} " if phase else ""
        parts.append(f"{prefix}{step}/{total} ({pct}%)")
    elif step is not None:
        prefix = f"{phase} " if phase else "step "
        parts.append(f"{prefix}{step}")
    elif phase:
        parts.append(phase)

    latest = live.get("latest") or {}
    summary = live.get("summary") or {}
    warnings = live.get("warnings") or {}
    keys = _pick_headline_keys(latest, specs, limit=3)
    # Also surface any metric currently firing a warning even if not headline.
    for warn_key in warnings:
        if warn_key not in keys and warn_key in latest:
            keys.append(warn_key)
    for key in keys[:4]:
        spec = specs.get(key)
        label = str((spec or {}).get("label") or key)
        val_text = _fmt_value(float(latest[key]), spec)
        stat = summary.get(key) or {}
        arrow = _TREND_ARROWS.get(str(stat.get("trend") or ""), "") if int(stat.get("count") or 0) > 1 else ""
        badge = "⚠" if key in warnings else ""
        parts.append(f"{label} {val_text}{arrow}{badge}")

    if stalled := live.get("stalled_seconds"):
        parts.append(f"stalled? ({format_duration(float(stalled))} no step)")
    elif isinstance(progress.get("eta_seconds"), int | float) and float(progress["eta_seconds"]) > 0:
        parts.append(f"ETA {format_duration(float(progress['eta_seconds']))}")
    return parts


def _detail(job: dict[str, Any], specs: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    specs = specs or {}
    notes: list[str] = []
    if failure := job["failure"]:
        text = failure.get("message") or failure.get("reason") or ""
        if text.strip():
            notes.append(text.strip().splitlines()[0][:120])
    elif job["status"] == "running" and (live := job.get("live")):
        notes.extend(_format_live_ticker(live, specs))
    elif job["values"]:
        keys = _pick_headline_keys(job["values"], specs, limit=3)
        formatted = []
        for key in keys:
            spec = specs.get(key)
            label = str((spec or {}).get("label") or key)
            val = job["values"][key]
            val_text = _fmt_value(float(val), spec) if isinstance(val, int | float) else str(val)
            formatted.append(f"{label}={val_text}")
        notes.append("  ".join(formatted))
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


def _metric_label(
    metric: str, specs: Mapping[str, Mapping[str, Any]]
) -> tuple[Mapping[str, Any] | None, str]:
    spec = specs.get(metric)
    return spec, str((spec or {}).get("label") or metric)


def _csv_point_rows(series: Sequence[Mapping[str, Any]]) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for row in series:
        for pt in row.get("points") or ():
            rows.append(
                (
                    row["job"],
                    row["arm"] or "",
                    row["seed"],
                    row["stage"],
                    row["status"],
                    row["metric"],
                    "" if pt.get("step") is None else pt["step"],
                    "" if pt.get("time") is None else pt["time"],
                    pt["value"],
                )
            )
    return rows


def _csv_summary_rows(series: Sequence[Mapping[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (
            row["job"],
            row["arm"] or "",
            row["seed"],
            row["stage"],
            row["status"],
            row["metric"],
            row["last"],
            row["min"],
            row["max"],
            row["count"],
        )
        for row in series
    ]


def _write_metrics_csv(series: Sequence[Mapping[str, Any]]) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf)
    if any("points" in row for row in series):
        writer.writerow(("job", "arm", "seed", "stage", "status", "metric", "step", "time", "value"))
        writer.writerows(_csv_point_rows(series))
    else:
        writer.writerow(
            ("job", "arm", "seed", "stage", "status", "metric", "last", "min", "max", "count")
        )
        writer.writerows(_csv_summary_rows(series))
    sys.stdout.write(buf.getvalue())


def _render_sparkline_table(
    series: Sequence[Mapping[str, Any]], specs: Mapping[str, Mapping[str, Any]]
) -> None:
    rows = []
    for row in series:
        spec, label = _metric_label(row["metric"], specs)
        warn_mark = " ⚠" if row.get("warning") else ""
        rows.append(
            (
                row["job"],
                label,
                _fmt_value(float(row["last"]), spec) + warn_mark,
                _fmt_value(float(row["min"]), spec),
                _fmt_value(float(row["max"]), spec),
                render_sparkline(row.get("spark") or ()),
            )
        )
    table(("Job", "Metric", "Last", "Min", "Max", "Trend"), rows)


def _render_by_arm_table(
    by_arm: Sequence[Mapping[str, Any]], specs: Mapping[str, Mapping[str, Any]]
) -> None:
    rows = []
    for row in by_arm:
        spec, label = _metric_label(row["metric"], specs)
        rows.append(
            (
                row["arm"],
                label,
                str(row["n"]),
                _fmt_value(float(row["mean"]), spec),
                _fmt_value(float(row["min"]), spec),
                _fmt_value(float(row["max"]), spec),
            )
        )
    table(("Arm", "Metric", "N", "Mean", "Min", "Max"), rows)


def _render_job_metrics_table(
    series: Sequence[Mapping[str, Any]], specs: Mapping[str, Mapping[str, Any]]
) -> None:
    rows = []
    for row in series:
        spec, label = _metric_label(row["metric"], specs)
        warn_mark = " ⚠" if row.get("warning") else ""
        rows.append(
            (
                row["job"],
                row["status"],
                label,
                _fmt_value(float(row["last"]), spec) + warn_mark,
                _fmt_value(float(row["min"]), spec),
                _fmt_value(float(row["max"]), spec),
            )
        )
    table(("Job", "Status", "Metric", "Last", "Min", "Max"), rows)


def metrics_table(
    found: dict[str, Any], *, sparkline_flag: bool = False, format_name: str = "text"
) -> None:
    """Render `sendit metrics` in text, sparkline, CSV, or JSON format."""
    if format_name == "json" or Mode.json:
        data(found)
        return
    series: list[dict[str, Any]] = found.get("series") or []
    specs: Mapping[str, Mapping[str, Any]] = found.get("specs") or {}
    if format_name == "csv":
        _write_metrics_csv(series)
        return

    if found.get("scores_hidden"):
        say("Claim metrics stay hidden until every job finishes. Use --peek to look early", "dim")
    if not series:
        say("No visible metrics recorded yet.")
        return
    if sparkline_flag:
        _render_sparkline_table(series, specs)
        return

    by_arm = found.get("by_arm") or []
    if by_arm and any(row.get("arm") != "(default)" for row in by_arm):
        _render_by_arm_table(by_arm, specs)
        return
    _render_job_metrics_table(series, specs)


def failures(run: dict[str, Any]) -> None:
    """Print the full reason for every job that failed."""
    for job in run["job_list"]:
        failure = job["failure"]
        if job["status"] == "failed" and failure:
            say()
            say(f"{job['key']} failed: {failure.get('message') or failure.get('reason')}", "red")
            if failure.get("traceback"):
                say(failure["traceback"].rstrip())


__all__ = [
    "Mode",
    "data",
    "err",
    "failures",
    "labelled",
    "metrics_table",
    "out",
    "render_status",
    "run_line",
    "run_status",
    "say",
    "since",
    "table",
    "warn",
]
