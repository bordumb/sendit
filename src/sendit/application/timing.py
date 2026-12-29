"""Bound and reconcile timing evidence independently of score and artifact data."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

NAMES = frozenset(
    {
        "training",
        "evaluation",
        "warmup",
        "encoding",
        "verification",
        "analysis",
        "wait",
        "finalization",
        "artifact_transfer",
    }
)
Span = tuple[float, float, str]


def number(value: Any) -> float | None:
    """Accept only bounded finite counters and times."""
    if type(value) not in (int, float) or not 0 <= value <= 2**64:
        return None
    return float(value) if math.isfinite(value) else None


def transfer(sample: dict[str, Any]) -> dict[str, Any] | None:
    """Strip transport payloads, opaque identifiers, links and paths."""
    mode = sample.get("mode")
    if mode not in ("direct", "serial", "pipelined"):
        return None
    seconds = number(sample.get("seconds"))
    if seconds is None:
        return None
    size = number(sample.get("bytes"))
    return {
        "mode": mode,
        "direction": "put" if sample.get("direction") == "put" else "get",
        "window": number(sample.get("window")),
        "bytes": size,
        "encoded_bytes": number(sample.get("encoded_bytes")),
        "compressed_chunks": number(sample.get("compressed_chunks")),
        "binary_chunks": number(sample.get("binary_chunks")),
        "seconds": seconds,
        "retry": number(sample.get("retry", sample.get("retries"))),
        "ok": sample.get("ok") is True,
        "bytes_per_second": size / seconds if size is not None and seconds > 0 else None,
    }


def reconcile(spans: list[dict[str, Any]], duration: float) -> tuple[list[Span], dict[str, Any]]:
    """Account once for each interval, preferring children and marking concurrency.

    Input is relative to a single machine or hook. Parent time includes children
    in the inclusive summary. Only leaf intervals compete for exclusive time.
    """
    events: dict[float, list[tuple[int, int]]] = defaultdict(list)
    inclusive: Counter[str] = Counter()
    for i, row in enumerate(spans):
        events[row["start"]].append((1, i))
        events[row["end"]].append((-1, i))
        inclusive[row["name"]] += row["end"] - row["start"]
    active: set[int] = set()
    point = wall = overlap = 0.0
    segments = []
    for end in sorted({*events, duration}):
        if end > point:
            parents = {(spans[i]["rank"], spans[i]["parent"]) for i in active}
            names = {
                spans[i]["name"]
                for i in active
                if (spans[i]["rank"], spans[i]["id"]) not in parents
            }
            if names:
                wall += end - point
            if len(names) > 1:
                overlap += end - point
                name = "overlap"
            else:
                name = next(iter(names), "unclassified")
            segments.append((point, end, name))
        for action, i in events[end]:
            if action == 1:
                active.add(i)
            else:
                active.discard(i)
        point = end
    return segments, {
        "work_seconds": dict(inclusive),
        "covered_seconds": wall,
        "overlap_seconds": overlap,
        "unclassified_seconds": max(0.0, duration - wall),
    }


def sanitize_spans(raw: Any, duration: float) -> tuple[list[dict[str, Any]], bool]:
    """Validate intervals and their nesting, ignoring corrupt optional diagnostics."""
    if not isinstance(raw, list):
        return [], True
    valid: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in raw[:1024]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("name"), str)
            or row["name"] not in NAMES
        ):
            continue
        start, end = number(row.get("start")), number(row.get("end"))
        rank, ident, parent = row.get("rank", 0), row.get("id"), row.get("parent")
        if not (
            type(rank) is int
            and type(ident) is int
            and 0 <= rank < 2**32
            and 0 <= ident < 2**32
            and (parent is None or type(parent) is int and 0 <= parent < ident)
            and start is not None
            and end is not None
            and start <= end <= duration
            and (rank, ident) not in seen
        ):
            continue
        seen.add((rank, ident))
        valid.append(
            dict(
                name=row["name"],
                start=start,
                end=end,
                rank=rank,
                id=ident,
                parent=parent,
                bytes=number(row.get("bytes")),
                items=number(row.get("items")),
                ok=row.get("ok") is True,
            )
        )
    index = {(r["rank"], r["id"]): r for r in valid}
    for r in valid:
        if r["parent"] is not None:
            p = index.get((r["rank"], r["parent"]))
            if not p or p["start"] > r["start"] or p["end"] < r["end"]:
                return [], True
    return valid, len(valid) != len(raw)


def details(usage: dict[str, Any], duration: float) -> tuple[list[Span], dict[str, Any]]:
    """Build a same-clock breakdown without comparing host wall timestamps."""
    raw = usage.get("telemetry")
    if not isinstance(raw, dict) or raw.get("version") != 1:
        return [], {"timing_version": None}
    observed = number(usage.get("seconds"))
    if observed is None:
        return [], {"timing_version": 1, "incomplete": True}
    spans, invalid = sanitize_spans(raw.get("spans"), observed)
    zero = number(usage.get("agent_zero"))
    staging = usage.get("staging", [])
    if not isinstance(staging, list):
        staging = []
        invalid = True
    for i, part in enumerate(staging):
        if not isinstance(part, dict):
            invalid = True
            continue
        a, b = number(part.get("start")), number(part.get("end"))
        if zero is None or a is None or b is None or not zero <= a <= b <= zero + observed + 1e-6:
            invalid = True
            continue
        spans.append(
            dict(
                name="artifact_transfer",
                start=min(observed, a - zero),
                end=min(observed, b - zero),
                parent=None,
                rank=-1,
                id=i,
                bytes=number(part.get("bytes")),
                ok=part.get("ok") is True,
            )
        )
    final = number(usage.get("artifact_seconds"))
    start = number(usage.get("artifact_start", observed - (final or 0)))
    if final and (start is None or start + final > observed + 1e-6):
        invalid = True
    elif final and start is not None:
        spans.append(
            dict(
                name="artifact_transfer",
                start=min(observed, start),
                end=min(observed, start + final),
                parent=None,
                rank=-2,
                id=0,
                bytes=None,
                ok=usage.get("artifact_ok", True) is True,
            )
        )
    segments, counts = reconcile(spans, observed)
    return segments, {
        **counts,
        "timing_version": 1,
        "incomplete": bool(raw.get("incomplete")) or invalid,
        "worker_seconds": observed,
        "clock_gap_seconds": duration - observed,
        "peak_gpu_gb": number(usage.get("peak_gpu_gb")),
        "compile_wait_seconds": number(usage.get("compile_wait")),
        "intervals": spans,
    }
