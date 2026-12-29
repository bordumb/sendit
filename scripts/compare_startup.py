"""Summarize matched cold starts and worker-verified reuse from profile JSON."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


def compare(profile, build_seconds, maintenance_seconds, uses):
    """Require immutable identity and include fallback attempts in expected savings."""
    if uses < 1 or any(not math.isfinite(t) or t < 0 for t in (build_seconds, maintenance_seconds)):
        raise ValueError("invalid maintenance inputs")
    groups = defaultdict(lambda: {"cold": [], "hit": [], "miss": []})
    excluded = 0
    for row in profile["runs"]:
        for m in row["startup"]:
            base = m.get("base_digest") or m["base"]
            if (
                not base
                or not re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", base)
                or not m.get("build_identity")
                or not m.get("platform")
                or not m.get("lock")
                or m.get("verified_hit") is None
            ):
                excluded += 1
                continue
            key = (
                m["backend"],
                m["gpu"],
                m["gpus"],
                m["lock"],
                m["python"],
                base,
                m["platform"],
                m.get("build_identity"),
            )
            kind = (
                "hit"
                if m["verified_hit"]
                else "miss"
                if m.get("baked") or m.get("volume")
                else "cold"
            )
            groups[key][kind].append(m["seconds"])
    result = []
    for key, bins in groups.items():
        reuse = bins["hit"] + bins["miss"]
        saving = mean(bins["cold"]) - mean(reuse) if bins["cold"] and reuse else None
        investment = build_seconds + maintenance_seconds
        result.append(
            dict(
                identity=key,
                seconds=bins,
                seconds_saved=saving,
                amortized_seconds_saved=None if saving is None else saving - investment / uses,
                break_even_uses=math.ceil(investment / saving) if saving and saving > 0 else None,
            )
        )
    return dict(
        groups=result,
        unmatched=excluded,
        expected_uses=uses,
        build_seconds=build_seconds,
        maintenance_seconds=maintenance_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--build-seconds", required=True, type=float)
    parser.add_argument("--maintenance-seconds", required=True, type=float)
    parser.add_argument("--uses", required=True, type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.profile.read_bytes()),
                args.build_seconds,
                args.maintenance_seconds,
                args.uses,
            ),
            indent=2,
            allow_nan=False,
        )
    )
