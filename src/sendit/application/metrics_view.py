"""Metric series aggregation and full-resolution metric reads with anti-peeking."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from statistics import fmean
from typing import TYPE_CHECKING, Any

from ..domain.ledger import EntryType
from .live import downsample_points
from .views import metric_hidden, scores_hidden, visible_live, visible_values

if TYPE_CHECKING:
    from ..ports.ledger import LedgerPort
    from ..ports.storage import BlobStorePort
    from .state import JobState, RunState

__all__ = ["build_metrics_view", "metric_group", "read_full_metrics"]


def metric_group(name: str, specs: Mapping[str, Any]) -> str | None:
    """Return the display group for a metric name, from its spec or slash prefix."""
    spec = specs.get(name)
    if spec is not None and spec.group:
        return str(spec.group)
    if "/" in name:
        return name.split("/", 1)[0]
    return None


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _read_blob_metric_points(blobs: BlobStorePort, state: JobState) -> list[dict[str, Any]]:
    if not state.metrics_log:
        return []
    sha = state.metrics_log.get("sha256")
    if not sha or not blobs.has(sha):
        return []
    try:
        text = blobs.read(sha).decode("utf-8", errors="replace")
        points: list[dict[str, Any]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                points.append(item)
        return points
    except (OSError, ValueError):
        return []


def _read_ledger_metric_points(
    ledger: LedgerPort, run_id: str, state: JobState
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for entry in ledger.entries(run=run_id, types=[EntryType.METRICS]):
        if (
            entry.data.get("job_id") != state.job.id
            or entry.data.get("attempt") != state.attempt
        ):
            continue
        raw_points = entry.data.get("points") or ()
        points.extend(pt for pt in raw_points if isinstance(pt, dict))
    return points


def _sanitize_metric_point(
    run: RunState, state: JobState, pt: Mapping[str, Any]
) -> dict[str, Any] | None:
    values = pt.get("values") or {}
    if not isinstance(values, Mapping):
        return None
    safe = {
        str(k): v
        for k, v in values.items()
        if not metric_hidden(run, state, str(k)) and _is_finite_number(v)
    }
    if not safe:
        return None
    return {
        "time": pt.get("time"),
        "step": pt.get("step"),
        "phase": pt.get("phase"),
        "values": safe,
    }


def read_full_metrics(
    run: RunState,
    state: JobState,
    blobs: BlobStorePort,
    ledger: LedgerPort,
) -> list[dict[str, Any]]:
    """Read full-resolution metric points for one job, enforcing confirm anti-peeking."""
    raw_points = _read_blob_metric_points(blobs, state)
    if not raw_points:
        raw_points = _read_ledger_metric_points(ledger, run.id, state)
    cleaned: list[dict[str, Any]] = []
    for pt in raw_points:
        item = _sanitize_metric_point(run, state, pt)
        if item is not None:
            cleaned.append(item)
    return cleaned


def _index_full_points(
    full_points: Sequence[Mapping[str, Any]], latest: dict[str, float]
) -> dict[str, list[dict[str, Any]]]:
    by_metric: dict[str, list[dict[str, Any]]] = {}
    for pt in full_points:
        for key, value in pt["values"].items():
            by_metric.setdefault(key, []).append(
                {"step": pt.get("step"), "time": pt.get("time"), "value": float(value)}
            )
            latest.setdefault(key, float(value))
    return by_metric


def _series_row(
    state: JobState,
    *,
    name: str,
    group: str | None,
    val: float,
    stat: Mapping[str, Any],
    spark_values: Sequence[float] | None,
    warning: dict[str, Any] | None,
    pts: list[dict[str, Any]] | None,
    full: bool,
    max_points: int | None = None,
) -> dict[str, Any]:
    spark = list(spark_values or ([p["value"] for p in pts] if pts else [val]))
    row: dict[str, Any] = {
        "job": state.job.key,
        "job_id": state.job.id,
        "stage": state.job.stage,
        "arm": state.job.arm,
        "seed": state.job.seed,
        "status": state.status.value,
        "metric": name,
        "group": group,
        "last": val,
        "min": float(stat.get("min", val)),
        "max": float(stat.get("max", val)),
        "count": int(stat.get("count", len(pts) if pts else 1)),
        "trend": str(stat.get("trend", "flat")),
        "spark": spark,
        "warning": warning,
    }
    if full:
        raw_series = pts or [{"step": None, "time": state.ended_at, "value": val}]
        row["points"] = (
            downsample_points(raw_series, max_points)
            if max_points is not None
            else raw_series
        )
    return row


def _job_metric_rows(
    run: RunState,
    state: JobState,
    *,
    blobs: BlobStorePort,
    ledger: LedgerPort,
    now: float,
    specs: Mapping[str, Any],
    wanted_metrics: AbstractSet[str],
    wanted_group: str | None,
    full: bool,
    max_points: int | None = None,
) -> list[dict[str, Any]]:
    live = visible_live(run, state, now)
    latest: dict[str, float] = dict(live.get("latest") or {})
    summary: dict[str, dict[str, Any]] = dict(live.get("summary") or {})
    spark_map: dict[str, list[float]] = dict(live.get("spark") or {})
    warn_map: dict[str, dict[str, Any]] = dict(live.get("warnings") or {})
    for name, val in visible_values(run, state).items():
        if _is_finite_number(val):
            latest.setdefault(name, float(val))
    full_points = read_full_metrics(run, state, blobs, ledger) if full else []
    full_by_metric = _index_full_points(full_points, latest) if full_points else {}
    rows: list[dict[str, Any]] = []
    for name in sorted(latest):
        grp = metric_group(name, specs)
        if wanted_metrics and name not in wanted_metrics:
            continue
        if wanted_group is not None and grp != wanted_group:
            continue
        rows.append(
            _series_row(
                state,
                name=name,
                group=grp,
                val=float(latest[name]),
                stat=summary.get(name) or {},
                spark_values=spark_map.get(name),
                warning=warn_map.get(name),
                pts=full_by_metric.get(name),
                full=full,
                max_points=max_points,
            )
        )
    return rows


def build_metrics_view(
    run: RunState,
    states: Sequence[JobState],
    *,
    blobs: BlobStorePort,
    ledger: LedgerPort,
    now: float,
    hidden: bool | None = None,
    wanted_metrics: AbstractSet[str] = frozenset(),
    wanted_group: str | None = None,
    full: bool = False,
    max_points: int | None = None,
) -> dict[str, Any]:
    """Build the `metrics` operation payload for a run's selected job states."""
    specs = run.document.metrics
    is_hidden = scores_hidden(run) if hidden is None else hidden
    series: list[dict[str, Any]] = []
    arm_buckets: dict[tuple[str, str], list[float]] = {}
    for state in states:
        rows = _job_metric_rows(
            run,
            state,
            blobs=blobs,
            ledger=ledger,
            now=now,
            specs=specs,
            wanted_metrics=wanted_metrics,
            wanted_group=wanted_group,
            full=full,
            max_points=max_points,
        )
        for row in rows:
            series.append(row)
            arm_key = row["arm"] or "(default)"
            arm_buckets.setdefault((arm_key, row["metric"]), []).append(row["last"])

    by_arm = [
        {
            "arm": arm_name,
            "metric": metric_name,
            "group": metric_group(metric_name, specs),
            "n": len(vals),
            "mean": round(fmean(vals), 6),
            "min": min(vals),
            "max": max(vals),
        }
        for (arm_name, metric_name), vals in sorted(arm_buckets.items())
    ]
    return {
        "run": run.id,
        "study": run.document.study.name,
        "mode": run.mode.value,
        "active": run.active,
        "scores_hidden": is_hidden,
        "specs": {k: v.model_dump(mode="json") for k, v in specs.items()},
        "series": series,
        "by_arm": by_arm,
    }
