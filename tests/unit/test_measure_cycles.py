"""Keep cycle time distinct from pipeline time, including failed attempts."""

import json
import runpy
from pathlib import Path

import pytest

measure = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/measure_cycles.py"))[
    "measure"
]


def receipt(study, start, end, *, status="unassessed", offline=False):
    folder = study / "exports/workflows" / str(start)
    folder.mkdir(parents=True)
    names = ["main", "completion", "release", "export", "replay", "analyze", "review"]
    events = [dict(name=k, run="r", status="passed", started=start + 1, seconds=0) for k in names]
    events[-1].update(started=end - 1, seconds=1, status=status)
    path = folder / "receipt.json"
    path.write_text(
        json.dumps(
            dict(
                timing_version=1,
                runs={"existing" if offline else "main": "r"},
                phases=events,
                wall_seconds=end - start,
            )
        )
    )
    return path


def test_time_partition(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    receipt(first, 10, 30)
    receipt(first, 40, 45, offline=True)
    receipt(second, 55, 65, status="failed")
    receipt(second, 80, 110)
    receipt(second, 140, 152, status="failed")
    r = measure([second, first])
    assert r["median_s"] == 80 and r["trailing_failed_s"] == 12
    assert r["intervals"] == [
        dict(study="second", total_s=80, pipeline_s=40, failed_s=10, outside_s=40)
    ]


@pytest.mark.parametrize(
    "mode", ["overlap", "unfinished", "missing", "legacy", "clock", "replay", "infinite"]
)
def test_reject_incomplete_timeline(tmp_path, mode):
    receipt(tmp_path, 10, 30)
    if mode != "missing":
        p = receipt(tmp_path, 25 if mode == "overlap" else 40, 70)
        r = json.loads(p.read_bytes())
        if mode == "unfinished":
            r["phases"][-1]["status"] = "running"
        if mode == "legacy":
            del r["timing_version"]
        if mode == "clock":
            r["phases"][-1]["started"] = 200
        if mode == "replay":
            r["phases"][4]["status"] = "unassessed"
        if mode == "infinite":
            r["wall_seconds"] = float("inf")
        p.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        measure([tmp_path])


breakdown = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/measure_cycles.py"))[
    "breakdown"
]


def sample(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    receipt(a, 1, 10)
    path = receipt(b, 50, 110)
    data = json.loads(path.read_bytes())
    data["runs"]["smoke"] = "s"
    events = data["phases"]
    extras = [
        dict(name=n, status="passed", started=51, seconds=t, run="s")
        for n, t in (("smoke", 10), ("completion", 0), ("verify", 3))
    ]
    for stages, duration in ((events, 30), (extras, 10)):
        stages[0]["seconds"] = duration
        stages[1]["workers"] = [dict(setup_seconds=4)]
    data["phases"] = extras + events
    path.write_text(json.dumps(data))
    p = tmp_path / "practice.json"
    p.write_text(json.dumps(dict(study="b", mode="practice", submitted_at=35)))
    return a, b, p


def test_breakdown(tmp_path):
    a, b, p = sample(tmp_path)
    report = breakdown(a, b, p, {"before_practice": 15, "environment": 2, "verify": 4})
    rows = {row["area"]: row for row in report["rows"]}
    assert rows["before_practice"]["share_pct"] == 25
    assert rows["before_practice"]["reduction_pct"] == 40
    assert rows["practice_to_launch"]["seconds"] == 15
    assert rows["smoke_excluding_setup"]["seconds"] == 6
    assert rows["main_excluding_setup"]["seconds"] == 26
    assert rows["verify"]["potential_s"] == 0
    assert report["projected_s"] == 84 and report["potential_pct"] == 16
    assert sum(row["share_pct"] for row in rows.values()) == pytest.approx(100)


@pytest.mark.parametrize("mode", ["overlap", "mismatch", "target", "unknown", "workers", "failed"])
def test_invalid_breakdown(tmp_path, mode):
    a, b, p = sample(tmp_path)
    targets = {}
    if mode in ("overlap", "mismatch"):
        data = json.loads(p.read_text())
        data["submitted_at" if mode == "overlap" else "study"] = 5
        p.write_text(json.dumps(data))
    if mode == "target":
        targets["verify"] = float("nan")
    if mode == "unknown":
        targets["bogus"] = 0
    if mode == "failed":
        receipt(b, 30, 40, status="failed")
    if mode == "workers":
        path = next(b.glob("exports/workflows/*/receipt.json"))
        data = json.loads(path.read_text())
        data["phases"][1]["workers"] *= 2
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        breakdown(a, b, p, targets)


@pytest.mark.parametrize(
    "case", ["good", "bad_sum", "overlap", "incomplete", "worker", "lease", "duplicate"]
)
def test_split_worker(tmp_path, case):
    a, b, p = sample(tmp_path)
    path = next(b.glob("exports/workflows/*/receipt.json"))
    r = json.loads(path.read_bytes())
    for part in r["phases"]:
        if part["name"] == "completion":
            amount = 8 if case == "lease" else 3
            timing = dict(
                timing_version=1,
                incomplete=case == "incomplete",
                overlap_seconds=int(case == "overlap"),
                worker_seconds=1 if case == "worker" else 9,
                covered_seconds=amount + int(case == "bad_sum"),
                work_seconds=dict(training=1, artifact_transfer=amount - 1),
            )
            part["timing"] = [timing] * (2 if case == "duplicate" else 1)
    path.write_text(json.dumps(r))
    if case != "good":
        with pytest.raises(ValueError):
            breakdown(a, b, p, {}, split_worker=True)
        return
    report = breakdown(a, b, p, {"main_work_artifact_transfer": 1}, split_worker=True)
    rows = {r["area"]: r["seconds"] for r in report["rows"]}
    assert rows["main_remaining"] == 23 and rows["smoke_remaining"] == 3
    assert report["potential_s"] == 1 and sum(rows.values()) == 100


def test_recoveries_partition_entire_interval(tmp_path):
    a, b, p = sample(tmp_path)
    receipt(b, 37, 40, status="failed")
    receipt(b, 42, 46, status="failed")
    receipt(b, 42.5, 44, offline=True)
    result = breakdown(a, b, p, {"recovery": 1})
    regular = measure([a, b])["intervals"][0]
    areas = {row["area"]: row["seconds"] for row in result["rows"]}
    assert result["total_s"] == regular["total_s"] == sum(areas.values()) == 100
    assert result["pipeline_s"] == regular["pipeline_s"] == 67
    assert areas["practice_to_launch"] == 2
    assert areas["failed_attempts"] == regular["failed_s"] == 7
    assert areas["recovery"] == 6 and result["potential_s"] == 5
    assert areas["environment"] == 8


@pytest.mark.parametrize("case", ["trailing", "overlap", "second_success"])
def test_ambiguous_recovery(tmp_path, case):
    a, b, p = sample(tmp_path)
    if case == "trailing":
        receipt(b, 120, 150, status="failed")
    elif case == "overlap":
        receipt(b, 40, 51, status="failed")
    else:
        receipt(b, 40, 45)
    with pytest.raises(ValueError):
        breakdown(a, b, p, {})


def test_current_directory_identifies_study(tmp_path, monkeypatch):
    previous, current, practice = sample(tmp_path)
    expected = breakdown(previous, current, practice, {})
    monkeypatch.chdir(current)
    assert breakdown(previous, Path("."), practice, {}) == expected
    assert measure([previous, Path(".")])["intervals"][0]["study"] == current.name
