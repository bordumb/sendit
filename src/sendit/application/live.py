"""Bounded live metric summaries, progress/ETA math, sparklines, and hardware load."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..domain.study import MetricSpec

MAX_SPARK_POINTS = 32
_SPARK_COMPACT_AT = MAX_SPARK_POINTS * 2
MAX_EVENTS = 50
MAX_LIVE_METRICS = 64
_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"
_NON_FINITE_TEXT = frozenset({"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})


def is_non_finite_metric(value: Any) -> bool:
    """Return True if a logged metric value represents NaN or infinity."""
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, str):
        return value.strip().lower() in _NON_FINITE_TEXT
    return False


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _downsample_spark(series: list[float]) -> list[float]:
    """Compact a sparkline buffer in half while preserving endpoints."""
    if len(series) < _SPARK_COMPACT_AT:
        return series
    kept = [series[i] for i in range(0, len(series) - 1, 2)]
    if kept[-1] != series[-1]:
        kept.append(series[-1])
    return kept[-MAX_SPARK_POINTS:]


def _trend(prev: float | None, current: float) -> str:
    if prev is None:
        return "flat"
    scale = max(1.0, abs(prev), abs(current))
    if abs(current - prev) <= 1e-9 * scale:
        return "flat"
    return "up" if current > prev else "down"


def _update_progress(
    live: dict[str, Any],
    *,
    step: Any,
    total: Any,
    phase: Any,
    timestamp: float,
) -> None:
    progress: dict[str, Any] = dict(live.get("progress") or {})
    phase_text = str(phase).strip() if phase is not None and str(phase).strip() else ""
    prev_phase = str(progress.get("phase") or "")
    step_int = int(step) if isinstance(step, int) and not isinstance(step, bool) else None
    total_int = (
        int(total)
        if isinstance(total, int) and not isinstance(total, bool) and int(total) > 0
        else None
    )
    if phase_text and phase_text != prev_phase:
        progress["phase"] = phase_text
        progress["started_step"] = step_int
        progress["started_at"] = timestamp
        if total_int is not None:
            progress["total"] = total_int
        else:
            progress.pop("total", None)
    else:
        if phase_text:
            progress["phase"] = phase_text
        if total_int is not None:
            progress["total"] = total_int
    if step_int is not None:
        prev_step = progress.get("step")
        if progress.get("started_step") is None or (
            isinstance(prev_step, int) and step_int < prev_step
        ):
            progress["started_step"] = step_int
            progress["started_at"] = timestamp
        progress["step"] = step_int
        if prev_step != step_int or progress.get("updated_at") is None:
            progress["updated_at"] = timestamp
        started_step = progress.get("started_step")
        started_at = progress.get("started_at")
        if (
            isinstance(started_step, int)
            and isinstance(started_at, int | float)
            and step_int > started_step
            and timestamp > float(started_at)
        ):
            rate = (step_int - started_step) / (timestamp - float(started_at))
            progress["steps_per_sec"] = round(rate, 4)
            known_total = progress.get("total")
            if isinstance(known_total, int) and known_total >= step_int and rate > 0:
                progress["eta_seconds"] = round((known_total - step_int) / rate, 2)
            else:
                progress.pop("eta_seconds", None)
    elif progress.get("updated_at") is None:
        progress["updated_at"] = timestamp
    if progress:
        live["progress"] = progress


def update_live(
    live: dict[str, Any],
    points: Sequence[Mapping[str, Any]],
    specs: Mapping[str, MetricSpec],
    default_time: float,
) -> list[dict[str, Any]]:
    """Fold a batch of metric/progress/event points into bounded `JobState.live`.

    Returns a list of abort-guard violations observed in this batch (empty if healthy).
    """
    latest: dict[str, float] = dict(live.get("latest") or {})
    summary: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in (live.get("summary") or {}).items()
    }
    spark: dict[str, list[float]] = {k: list(v) for k, v in (live.get("spark") or {}).items()}
    warnings: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in (live.get("warnings") or {}).items()
    }
    events: list[dict[str, Any]] = list(live.get("events") or [])
    aborts: list[dict[str, Any]] = []

    for point in points:
        ts = float(point.get("time") or default_time)
        step = point.get("step")
        total = point.get("total")
        phase = point.get("phase")
        if step is not None or total is not None or phase:
            _update_progress(live, step=step, total=total, phase=phase, timestamp=ts)
        raw_event = point.get("event")
        if isinstance(raw_event, Mapping) and raw_event.get("name"):
            events.append(
                {
                    "time": ts,
                    "name": str(raw_event["name"]),
                    "data": dict(raw_event.get("data") or {}),
                }
            )
            if len(events) > MAX_EVENTS:
                events = events[-MAX_EVENTS:]
        values = point.get("values") or {}
        if not isinstance(values, Mapping):
            continue
        for raw_name, raw_val in values.items():
            name = str(raw_name)
            val = _finite_number(raw_val)
            if val is None:
                continue
            spec = specs.get(name)
            if name not in latest and len(latest) >= MAX_LIVE_METRICS:
                # Prefer configured metrics over excess undeclared metrics.
                if spec is None:
                    continue
                drop = next((k for k in latest if k not in specs), None)
                if drop is not None:
                    latest.pop(drop, None)
                    summary.pop(drop, None)
                    spark.pop(drop, None)
                    warnings.pop(drop, None)
            prev = latest.get(name)
            latest[name] = val
            stat = summary.get(name)
            if stat is None:
                summary[name] = {
                    "min": val,
                    "max": val,
                    "count": 1,
                    "first": val,
                    "prev": None,
                    "trend": "flat",
                }
            else:
                stat["min"] = min(float(stat["min"]), val)
                stat["max"] = max(float(stat["max"]), val)
                stat["count"] = int(stat["count"]) + 1
                stat["prev"] = prev
                stat["trend"] = _trend(prev, val)
            buf = spark.setdefault(name, [])
            buf.append(val)
            if len(buf) >= _SPARK_COMPACT_AT:
                spark[name] = _downsample_spark(buf)
            if spec is not None:
                if spec.warn_above is not None and val > spec.warn_above:
                    warnings[name] = {
                        "kind": "above",
                        "limit": spec.warn_above,
                        "value": val,
                        "step": step,
                    }
                elif spec.warn_below is not None and val < spec.warn_below:
                    warnings[name] = {
                        "kind": "below",
                        "limit": spec.warn_below,
                        "value": val,
                        "step": step,
                    }
                else:
                    warnings.pop(name, None)
                if spec.abort_above is not None and val > spec.abort_above:
                    aborts.append(
                        {
                            "metric": name,
                            "kind": "abort_above",
                            "limit": spec.abort_above,
                            "value": val,
                            "step": step,
                        }
                    )
                elif spec.abort_below is not None and val < spec.abort_below:
                    aborts.append(
                        {
                            "metric": name,
                            "kind": "abort_below",
                            "limit": spec.abort_below,
                            "value": val,
                            "step": step,
                        }
                    )

    if latest:
        live["latest"] = latest
    if summary:
        live["summary"] = summary
    if spark:
        live["spark"] = {k: v[-MAX_SPARK_POINTS:] for k, v in spark.items()}
    if warnings:
        live["warnings"] = warnings
    else:
        live.pop("warnings", None)
    if events:
        live["events"] = events
    live["updated_at"] = default_time
    return aborts


def node_live_from_heartbeat(heartbeat: Mapping[str, Any], now: float) -> dict[str, Any]:
    """Summarize an agent's heartbeat payload into compact `NodeInfo.live` stats."""
    if not heartbeat:
        return {}
    out: dict[str, Any] = {
        "running": int(heartbeat.get("running") or 0),
        "updated_at": float(heartbeat.get("heartbeat") or now),
    }
    gpus = heartbeat.get("gpus") or ()
    if isinstance(gpus, Sequence) and gpus:
        busy_vals = [
            float(g["busy"])
            for g in gpus
            if isinstance(g, Mapping) and isinstance(g.get("busy"), int | float)
        ]
        used_vals = [
            float(g["used_mib"])
            for g in gpus
            if isinstance(g, Mapping) and isinstance(g.get("used_mib"), int | float)
        ]
        total_vals = [
            float(g["total_mib"])
            for g in gpus
            if isinstance(g, Mapping) and isinstance(g.get("total_mib"), int | float)
        ]
        if busy_vals:
            out["gpu_percent"] = round(sum(busy_vals) / len(busy_vals), 1)
        if used_vals:
            out["vram_gb"] = round(sum(used_vals) / 1024.0, 2)
        if total_vals:
            out["vram_total_gb"] = round(sum(total_vals) / 1024.0, 1)
    if isinstance(heartbeat.get("cpu_percent"), int | float):
        out["cpu_percent"] = round(float(heartbeat["cpu_percent"]), 1)
    if isinstance(heartbeat.get("ram_gb"), int | float):
        out["ram_gb"] = round(float(heartbeat["ram_gb"]), 2)
    return out


def sparkline(values: Sequence[float]) -> str:
    """Render a sequence of finite floats as a compact Unicode sparkline."""
    nums = [float(v) for v in values if isinstance(v, int | float) and math.isfinite(v)]
    if not nums:
        return ""
    lo, hi = min(nums), max(nums)
    if hi - lo <= 1e-12:
        return _SPARK_BLOCKS[3] * len(nums)
    span = hi - lo
    last = len(_SPARK_BLOCKS) - 1
    return "".join(
        _SPARK_BLOCKS[min(last, max(0, int(round((v - lo) / span * last))))] for v in nums
    )


def format_metric(value: float, spec: MetricSpec | None = None) -> str:
    """Format a scalar metric using its optional `[metrics]` format spec."""
    if spec is not None and spec.format:
        try:
            return format(value, spec.format)
        except (TypeError, ValueError):
            pass
    return f"{value:.4g}"


def downsample_points(
    points: Sequence[Mapping[str, Any]], max_points: int = 500
) -> list[dict[str, Any]]:
    """Reduce a time series to at most `max_points` while preserving min/max spikes and endpoints."""
    items = [dict(pt) for pt in points]
    if max_points <= 0 or len(items) <= max_points:
        return items
    if max_points <= 2:
        return [items[0], items[-1]] if max_points == 2 else [items[-1]]
    interior = items[1:-1]
    buckets = max(1, (max_points - 2) // 2)
    out: list[dict[str, Any]] = [items[0]]
    n = len(interior)
    for b in range(buckets):
        lo_idx = (b * n) // buckets
        hi_idx = ((b + 1) * n) // buckets
        chunk = interior[lo_idx:hi_idx]
        if not chunk:
            continue
        min_i = 0
        max_i = 0
        min_v = float(chunk[0]["value"])
        max_v = min_v
        for idx, pt in enumerate(chunk[1:], start=1):
            val = float(pt["value"])
            if val < min_v:
                min_v, min_i = val, idx
            if val > max_v:
                max_v, max_i = val, idx
        if min_i == max_i:
            out.append(chunk[min_i])
        elif min_i < max_i:
            out.append(chunk[min_i])
            out.append(chunk[max_i])
        else:
            out.append(chunk[max_i])
            out.append(chunk[min_i])
    out.append(items[-1])
    return out[:max_points]
