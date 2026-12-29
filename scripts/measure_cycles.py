"""Measure observed time between verified results from explicitly listed studies."""

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import TypedDict


class Interval(TypedDict):
    """One interval between two successive verified results."""

    study: str
    total_s: float
    pipeline_s: float
    failed_s: float
    outside_s: float


def timestamp(value: object) -> float:
    """Reject missing, negative or non-finite elapsed times and timestamps."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (math.isfinite(value) and value >= 0)
    ):
        raise ValueError("expected a finite nonnegative timestamp or duration")
    return float(value)


def inspect(study: Path) -> list[tuple[float, float, bool, str]]:
    """Keep timed failed pipelines, exclude offline checks and reject unfinished attempts."""
    study = study.resolve()
    attempts = []
    for path in sorted((study / "exports/workflows").glob("*/receipt.json")):
        receipt = json.loads(path.read_bytes())
        runs = receipt["runs"]
        if "existing" in runs:
            continue
        phases = receipt["phases"]
        if not phases or phases[-1]["status"] == "running":
            raise ValueError(f"unfinished receipt {path}")
        if receipt.get("timing_version") != 1:
            raise ValueError(f"need a timed workflow {path}")
        first = timestamp(phases[0]["started"])
        wall = timestamp(receipt["wall_seconds"])
        # Calendar timestamps and monotonic durations can disagree after clock changes.
        end = timestamp(phases[-1]["started"]) + timestamp(phases[-1]["seconds"])
        # The journal starts before the first phase, so anchor to its final phase.
        start = end - wall
        if wall <= 0 or first < start - 0.1 or first > end:
            raise ValueError(f"inconsistent clocks {path}")
        main = runs.get("main")
        passed = [p["name"] for p in phases if p.get("run") == main and p["status"] == "passed"]
        required = ("main", "completion", "release", "export", "replay", "analyze")
        verified = bool(
            main
            and all(name in passed for name in required)
            and phases[-1]["name"] == "review"
            and phases[-1].get("run") == main
            and phases[-1]["status"] in ("passed", "unassessed")
            and not any(p["status"] == "failed" for p in phases)
        )
        if not verified and not any(p["status"] == "failed" for p in phases):
            raise ValueError(f"incomplete verified result {path}")
        attempts.append((start, end, verified, study.name))
    if not attempts:
        raise ValueError(f"no timed pipeline in {study}")
    return attempts


def measure(studies: list[Path]) -> dict:
    """Partition intervals ending at verified results into pipeline and outside time."""
    attempts = sorted(item for path in studies for item in inspect(path))
    last_end = previous = None
    rows: list[Interval] = []
    pipeline = failed = 0.0
    for start, end, verified, name in attempts:
        if last_end is not None and start < last_end:
            raise ValueError("overlapping attempts require separate timelines")
        last_end = end
        pipeline += end - start
        if not verified:
            failed += end - start
            continue
        if previous is not None:
            total = end - previous
            rows.append(
                Interval(
                    study=name,
                    total_s=total,
                    pipeline_s=pipeline,
                    failed_s=failed,
                    outside_s=total - pipeline,
                )
            )
        previous = end
        pipeline = failed = 0.0
    if not rows:
        raise ValueError("need two verified workflows to measure an interval")
    total_s = sum(r["total_s"] for r in rows)
    outside_s = sum(r["outside_s"] for r in rows)
    return dict(
        intervals=rows,
        total_s=total_s,
        outside_s=outside_s,
        median_s=statistics.median(r["total_s"] for r in rows),
        trailing_failed_s=failed,
    )


def breakdown(
    previous: Path, current: Path, practice: Path, targets: dict, *, split_worker=False
) -> dict:
    """Include failed attempts and recovery before a single verified pipeline."""
    current = current.resolve()
    before = sorted(inspect(previous))
    after = sorted(inspect(current))
    if not before[-1][2] or not after[-1][2] or any(r[2] for r in after[:-1]):
        raise ValueError("need exactly one verified result at the end of the current study")
    if any(left[1] > right[0] for left, right in zip(after, after[1:], strict=False)):
        raise ValueError("overlapping attempts require separate timelines")
    start, end, _, _ = after[-1]
    first = after[0][0]
    last = before[-1][1]
    record = json.loads(practice.read_bytes())
    submitted = timestamp(record["submitted_at"])
    if (
        record["study"] != current.name
        or record["mode"] != "practice"
        or not last <= submitted <= first
    ):
        raise ValueError("practice must belong to this study and lie within the gap")
    receipts = [
        json.loads(p.read_bytes()) for p in (current / "exports/workflows").glob("*/receipt.json")
    ]
    (receipt,) = [
        r
        for r in receipts
        if "existing" not in r["runs"] and not any(p["status"] == "failed" for p in r["phases"])
    ]
    phases = receipt["phases"]
    total = end - last
    buckets = {"before_practice": submitted - last, "practice_to_launch": first - submitted}
    failed = math.fsum(b - a for a, b, _, _ in after[:-1])
    if len(after) > 1:
        buckets["failed_attempts"] = failed
        buckets["recovery"] = max(0.0, start - first - failed)

    def phase(name, run):
        (p,) = [p for p in phases if p["name"] == name and p.get("run") == run]
        if p["status"] != "passed":
            raise ValueError("incomplete phase")
        return p

    for key in ("smoke", "main"):
        run = receipt["runs"][key]
        duration = timestamp(phase(key, run)["seconds"])
        (worker,) = phase("completion", run)["workers"]
        setup = timestamp(worker["setup_seconds"])
        if setup > duration:
            raise ValueError("invalid setup duration")
        buckets["environment"] = buckets.get("environment", 0.0) + setup
        if not split_worker:
            buckets[key + "_excluding_setup"] = duration - setup
            continue
        (timing,) = phase("completion", run)["timing"]
        if (
            timing.get("timing_version") != 1
            or timing.get("incomplete") is not False
            or timestamp(timing["overlap_seconds"]) != 0
        ):
            raise ValueError("worker split requires complete nonoverlapping timings")
        costs = {k: timestamp(v) for k, v in timing["work_seconds"].items()}
        covered = timestamp(timing["covered_seconds"])
        if not costs or not math.isclose(math.fsum(costs.values()), covered, abs_tol=1e-6):
            raise ValueError("worker timings do not reconcile")
        if covered > timestamp(timing["worker_seconds"]) + 1e-6 or covered > duration - setup:
            raise ValueError("worker timings exceed available time")
        for name, spent in costs.items():
            buckets[key + "_work_" + name] = spent
        buckets[key + "_remaining"] = duration - setup - covered
    for key, role in (("verify", "smoke"), ("replay", "main"), ("analyze", "main")):
        buckets[key] = timestamp(phase(key, receipt["runs"][role])["seconds"])
    other = total - sum(buckets.values())
    if other < -1e-6 or total <= 0:
        raise ValueError("phase durations do not reconcile")
    buckets["other"] = max(other, 0)
    if not isinstance(targets, dict) or targets.keys() - buckets.keys():
        raise ValueError("unknown target area")
    rows = []
    for key, seconds in buckets.items():
        target = timestamp(targets[key]) if key in targets else seconds
        saving = max(0.0, seconds - target)
        rows.append(
            dict(
                area=key,
                seconds=seconds,
                share_pct=100 * seconds / total,
                target_s=targets.get(key),
                potential_s=saving,
                reduction_pct=100 * saving / seconds if seconds else 0,
                cycle_reduction_pct=100 * saving / total,
            )
        )
    saved = math.fsum(row["potential_s"] for row in rows)
    return dict(
        study=current.name,
        total_s=total,
        pipeline_s=end - start + failed,
        potential_s=saved,
        potential_pct=100 * saved / total,
        projected_s=total - saved,
        rows=sorted(rows, key=lambda r: -r["potential_s"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, nargs="+")
    parser.add_argument(
        "--practice", type=Path, help="practice status JSON for two successive studies"
    )
    parser.add_argument("--targets", type=Path, help="JSON object mapping areas to target seconds")
    parser.add_argument(
        "--split-worker", action="store_true", help="break out nonoverlapping worker phases"
    )
    args = parser.parse_args()
    if args.practice:
        if len(args.studies) != 2:
            parser.error("provide exactly two studies for a breakdown")
        goals = json.loads(args.targets.read_bytes()) if args.targets else {}
        report = breakdown(
            args.studies[0], args.studies[1], args.practice, goals, split_worker=args.split_worker
        )
    elif args.targets or args.split_worker:
        parser.error("--targets and --split-worker require --practice")
    else:
        report = measure(args.studies)
    print(json.dumps(report, indent=2, allow_nan=False))
