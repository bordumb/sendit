"""Unit tests for Spec 0006 scaled read-only operations: downsampling, pagination, DAG links, log slicing."""

from __future__ import annotations

import sys
from pathlib import Path

from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.dashboard import (
    build_job_detail,
    build_machines,
    build_overview,
    slice_logs,
)
from sendit.application.live import downsample_points, update_live
from sendit.application.planning import Selection, build_submission
from sendit.application.state import JobStatus, NodeInfo, NodeStatus, RunState
from sendit.domain.ledger import Actor, Entry, EntryType
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target


def _entry(run_id: str, study: str, sub) -> Entry:
    return Entry(
        seq=1,
        time=100.0,
        run=run_id,
        study=study,
        type=EntryType.RUN_SUBMITTED,
        actor=Actor(name="tester"),
        data={"submission": sub.model_dump(mode="json")},
        prev="0" * 64,
        hash="0" * 64,
    )


def test_downsample_points_bounds_size_and_preserves_spikes():
    """Min/max bucketed downsampling caps length <= max_points and never drops an outlier spike."""
    points = [{"step": i, "time": float(i), "value": 1.0 + 0.0001 * i} for i in range(10_000)]
    points[4321]["value"] = 1e31  # 1-step gradient explosion
    points[7777]["value"] = -999.0  # 1-step negative spike

    reduced = downsample_points(points, max_points=500)
    assert len(reduced) <= 500
    assert reduced[0]["step"] == 0
    assert reduced[-1]["step"] == 9999
    vals = [pt["value"] for pt in reduced]
    assert 1e31 in vals
    assert -999.0 in vals
    # Chronological order preserved
    steps = [pt["step"] for pt in reduced]
    assert steps == sorted(steps)


def test_overview_pagination_filtering_alerts_and_confirm_hiding(tmp_path: Path):
    """Overview paginates jobs, computes fleet KPIs, flags alerts, and respects confirm hiding."""
    (tmp_path / "m.py").write_text("def f(ctx): return {}\n")
    doc = StudyDocument.parse(
        {
            "study": {"name": "00001_sweep", "entrypoint": "m:f"},
            "code": {"include": ["m.py"]},
            "matrix": {"seeds": list(range(1, 26))},
            "arms": [{"name": "a"}, {"name": "b"}],
            "claims": [
                {
                    "name": "c",
                    "question": "q?",
                    "metric": "test_acc",
                    "better": "higher",
                    "treatment": "b",
                    "baselines": ["a"],
                    "min_effect": 0.01,
                }
            ],
            "confirm": {"seeds": 25},
            "stages": [{"name": "train"}],
            "metrics": {"gnorm": {"warn_above": 100.0}},
        }
    )
    sub = build_submission(
        doc,
        tmp_path,
        Target(backend="local"),
        Selection(mode=Mode.CONFIRM, seeds=tuple(range(1, 26))),
        blobs=LocalBlobStore(tmp_path / "blobs"),
        python=(sys.executable,),
        actor=Actor(name="tester"),
        request_id="r-big",
    )
    run = RunState.begin(_entry("r-big", "00001_sweep", sub))
    run.nodes["pod-1"] = NodeInfo(
        "pod-1",
        90.0,
        2.19,
        status=NodeStatus.READY,
        gpus=1,
        boot_seconds=20.0,
        prepare_seconds=10.0,
        live={"gpu_percent": 92.0, "vram_gb": 22.0, "running": 1},
    )
    jobs = list(run.jobs.values())
    jobs[0].status = JobStatus.RUNNING
    jobs[0].started_at = 120.0
    update_live(
        jobs[0].live,
        [{"step": 10, "time": 130.0, "values": {"gnorm": 500.0, "test_acc": 0.99}}],
        doc.metrics,
        130.0,
    )
    jobs[1].status = JobStatus.FAILED
    jobs[1].failure = {"kind": "user_error", "message": "boom"}

    page1 = build_overview([run], lambda _: "", now=150.0, limit=10, offset=0)
    assert page1["kpis"]["active_runs"] == 1
    assert page1["kpis"]["running_jobs"] == 1
    assert page1["kpis"]["failed_jobs"] == 1
    assert page1["kpis"]["burn_rate_usd_hr"] == 2.19
    assert page1["kpis"]["avg_gpu_percent"] == 92.0
    assert page1["jobs"]["total"] == 50
    assert len(page1["jobs"]["items"]) == 10
    # Running job comes first; claim metric is stripped while active & unpeeked.
    first = page1["jobs"]["items"][0]
    assert first["status"] == "running"
    assert "test_acc" not in (first.get("live") or {}).get("latest", {})
    assert "gnorm" in (first.get("live") or {}).get("latest", {})

    alerts_view = build_overview([run], lambda _: "", now=150.0, alerts_only=True)
    assert alerts_view["jobs"]["total"] == 2

    fleet = build_machines([run], now=150.0, active_only=True)
    assert fleet["summary"]["active_count"] == 1
    assert fleet["summary"]["startup_waste_usd"] > 0


def test_job_detail_exposes_parent_and_child_stage_dag_links(tmp_path: Path):
    """Job detail resolves both upstream parent and downstream child stage job links."""
    (tmp_path / "m.py").write_text("def f(ctx): return {}\n")
    doc = StudyDocument.parse(
        {
            "study": {"name": "dag-study", "entrypoint": "m:f"},
            "code": {"include": ["m.py"]},
            "matrix": {"seeds": [1]},
            "stages": [
                {"name": "phase1", "outputs": [{"name": "theta", "path": "theta.json"}]},
                {
                    "name": "train",
                    "inputs": ["phase1.theta"],
                    "outputs": [{"name": "preds", "path": "preds.json"}],
                },
                {"name": "verify", "inputs": ["train.preds"]},
            ],
        }
    )
    sub = build_submission(
        doc,
        tmp_path,
        Target(backend="local"),
        Selection(),
        blobs=LocalBlobStore(tmp_path / "blobs"),
        python=(sys.executable,),
        actor=Actor(name="tester"),
        request_id="r-dag",
    )
    run = RunState.begin(_entry("r-dag", "dag-study", sub))
    train_state = next(s for s in run.jobs.values() if s.job.stage == "train")
    detail = build_job_detail(
        run, train_state, now=200.0, note="", series=[], files=[], files_hidden=False
    )
    assert [p["stage"] for p in detail["parents"]] == ["phase1"]
    assert [c["stage"] for c in detail["children"]] == ["verify"]


def test_slice_logs_paginates_tail_offset_and_redacts_confirm_scores(tmp_path: Path):
    """Log slicing returns tail/older pages bounded by max_bytes and honors confirm redaction."""
    (tmp_path / "m.py").write_text("def f(ctx): return {}\n")
    doc = StudyDocument.parse(
        {
            "study": {"name": "log-study", "entrypoint": "m:f"},
            "code": {"include": ["m.py"]},
            "arms": [{"name": "a"}, {"name": "b"}],
            "claims": [
                {
                    "name": "c",
                    "question": "q?",
                    "metric": "secret_acc",
                    "better": "higher",
                    "treatment": "b",
                    "baselines": ["a"],
                    "min_effect": 0.01,
                }
            ],
            "confirm": {"seeds": 2},
            "stages": [{"name": "train"}],
        }
    )
    sub = build_submission(
        doc,
        tmp_path,
        Target(backend="local"),
        Selection(mode=Mode.CONFIRM, seeds=(1, 2)),
        blobs=LocalBlobStore(tmp_path / "blobs"),
        python=(sys.executable,),
        actor=Actor(name="tester"),
        request_id="r-log",
    )
    run = RunState.begin(_entry("r-log", "log-study", sub))
    state = next(iter(run.jobs.values()))
    big_text = "\n".join(
        f"line {i} secret_acc=0.99" if i == 1199 else f"line {i} ok" for i in range(1200)
    )
    rows = [(1, state.job.id, 1, big_text)]
    tail_page = slice_logs(rows, run, {state.job.id: state}, tail=500, offset=None)
    assert tail_page["total_lines"] == 1200
    assert tail_page["start_line"] == 700
    assert tail_page["end_line"] == 1200
    assert tail_page["has_older"] is True
    assert "secret_acc" not in tail_page["log_lines"][-1]["text"]
    assert "hidden until the run finishes" in tail_page["log_lines"][-1]["text"]

    older_page = slice_logs(rows, run, {state.job.id: state}, tail=500, offset=200)
    assert older_page["start_line"] == 200
    assert older_page["end_line"] == 700
    assert older_page["has_older"] is True
    assert older_page["has_newer"] is True
