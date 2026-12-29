"""Compare matched GPU startup paths using an exported Sendit profile. No network access."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

_PIN = re.compile(r"[^@\s]+@sha256:[a-f0-9]{64}")
_DURATIONS = (
    "seconds",
    "boot_seconds",
    "prepare_seconds",
    "setup_seconds",
    "dispatch_to_training_seconds",
    "warmup_seconds",
    "first_training_seconds",
)


def _seconds(value):
    return type(value) in (int, float) and 0 <= value <= 2**64 and math.isfinite(value)


def _identity(row, m):
    base = m.get("base_digest") or m.get("base")
    if (
        not _PIN.fullmatch(base or "")
        or (m.get("base") and m["base"] != base)
        or not all(
            m.get(k) for k in ("backend", "gpu", "gpus", "python", "platform", "build_identity")
        )
        or not re.fullmatch("[a-f0-9]{64}", m.get("lock") or "")
        or type(m.get("verified_hit")) is not bool
        or not _seconds(m.get("seconds"))
    ):
        return None
    # Older summaries lack runtime details. Keep their boot + prepare comparison only.
    if "runtime" in m:
        runtime = m["runtime"]
        source = runtime.get("source")
        if (
            runtime.get("python") != m["python"]
            or runtime.get("lock_sha256") != m["lock"]
            or source not in ("installed", "cached", "baked")
            or (source in ("cached", "baked")) != m["verified_hit"]
            or (source == "cached" and not m.get("volume"))
            or (source == "baked" and not m.get("baked"))
            or (
                m.get("baked")
                and (
                    not _PIN.fullmatch(m.get("chosen_digest") or "")
                    or m.get("registry_verified") is not True
                )
            )
        ):
            return None
    return (
        m["backend"],
        m["gpu"],
        m["gpus"],
        m["lock"],
        m["python"],
        base,
        m["platform"],
        m["build_identity"],
        m.get("build_key"),
        m.get("region"),
        row.get("study"),
        m.get("purpose"),
    )


def _project(samples, investment, uses, *, fill_required):
    bins = {
        kind: [s["seconds"] for s in samples if s["kind"] == kind]
        for kind in ("cold", "hit", "miss", "fill")
    }
    steady = bins["hit"] + bins["miss"]
    cold = mean(bins["cold"]) if bins["cold"] else None
    fill = mean(bins["fill"]) if bins["fill"] else None
    saving = cold - mean(steady) if cold is not None and steady else None
    # A fill is one of the leases. It replaces one steady use.
    total = break_even = None
    if saving is not None and (not fill_required or fill is not None):
        overhead = investment + (fill - mean(steady) if fill is not None else 0)
        total = uses * mean(steady) + overhead
        if saving > 0:
            break_even = max(1, math.ceil(overhead / saving))
    fresh = cold * uses if cold is not None else None
    gain = fresh - total if total is not None else None
    return dict(
        seconds=bins,
        seconds_saved=saving,
        amortized_seconds_saved=None if gain is None else gain / uses,
        break_even_uses=break_even,
        fresh_seconds=fresh,
        reuse_seconds=total,
        total_seconds_saved=gain,
        percent_saved=100 * gain / fresh if fresh and gain is not None else None,
    )


def compare(profile, build_seconds, maintenance_seconds, uses, *, fill_runs=(), warm_volume=False):
    """Separate baked images and volumes, accounting for measured fills and later misses."""
    if (
        type(uses) is not int
        or uses < 1
        or not all(_seconds(t) for t in (build_seconds, maintenance_seconds))
    ):
        raise ValueError("invalid lease count or maintenance inputs")
    if warm_volume and fill_runs:
        raise ValueError("choose a measured fill or an already warm volume")
    groups = defaultdict(lambda: defaultdict(list))
    excluded = 0
    fills = set(fill_runs)
    for row in profile["runs"]:
        run = row.get("run")
        if run in fill_runs and len(row["startup"]) != 1:
            raise ValueError("each fill run must identify one volume installation")
        for m in row["startup"]:
            identity = _identity(row, m)
            if identity is None:
                excluded += 1
                continue
            volume, baked = bool(m.get("volume")), bool(m.get("baked"))
            path = (volume, baked, m.get("chosen_digest"), m.get("volume_key"))
            if run in fill_runs:
                if run not in fills or not volume or baked or m["verified_hit"]:
                    raise ValueError("each fill run must identify one volume installation")
                kind = "fill"
                fills.remove(run)
            elif not (volume or baked):
                kind = "cold"
            else:
                kind = "hit" if m["verified_hit"] else "miss"
            record = {k: m[k] for k in _DURATIONS if _seconds(m.get(k))}
            if "runtime" not in m:
                record.pop("first_training_seconds", None)
            groups[identity][path].append(
                dict(
                    run=run,
                    machine=m.get("machine"),
                    kind=kind,
                    source=m.get("source"),
                    fallback=m.get("fallback"),
                    **record,
                )
            )
    if fills:
        raise ValueError("missing or unmatched fill run")
    result = []
    for key, paths in groups.items():
        cold = paths.pop((False, False, None, None), [])
        for (volume, baked, digest, volume_key), reuse in (
            paths or {(False, False, None, None): []}
        ).items():
            samples = cold + reuse
            cost = build_seconds + maintenance_seconds
            need_fill = volume and not warm_volume
            startup = _project(samples, cost, uses, fill_required=need_fill)
            # A fast fallback only measures another installation. Keep it in
            # the cost estimate, but never infer a reuse benefit from misses alone.
            measured = any(s["kind"] == "hit" for s in reuse) and all(
                "first_training_seconds" in s
                and "setup_seconds" in s
                and "dispatch_to_training_seconds" in s
                for s in samples
            )
            training = (
                _project(
                    [dict(s, seconds=s["first_training_seconds"]) for s in samples],
                    cost,
                    uses,
                    fill_required=need_fill,
                )
                if measured
                else None
            )
            gain = training["total_seconds_saved"] if training else None
            result.append(
                dict(
                    identity=key,
                    volume=volume,
                    baked=baked,
                    chosen_digest=digest,
                    volume_key=volume_key,
                    samples=samples,
                    **startup,
                    through_first_training=training,
                    decision="insufficient evidence"
                    if gain is None
                    else "reuse"
                    if gain > 0
                    else "fresh",
                )
            )
    return dict(
        groups=result,
        unmatched=excluded,
        expected_uses=uses,
        build_seconds=build_seconds,
        maintenance_seconds=maintenance_seconds,
        warm_volume=warm_volume,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--build-seconds", required=True, type=float)
    parser.add_argument("--maintenance-seconds", required=True, type=float)
    parser.add_argument("--uses", required=True, type=int)
    volume = parser.add_mutually_exclusive_group()
    volume.add_argument(
        "--fill-run", action="append", default=[], help="One measured first fill run ID"
    )
    volume.add_argument(
        "--warm-volume", action="store_true", help="Volume already filled before the horizon"
    )
    args = parser.parse_args()
    try:
        result = compare(
            json.loads(args.profile.read_bytes()),
            args.build_seconds,
            args.maintenance_seconds,
            args.uses,
            fill_runs=args.fill_run,
            warm_volume=args.warm_volume,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
