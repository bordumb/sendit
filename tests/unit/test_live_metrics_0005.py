"""Unit tests for Spec 0005: [metrics], bounded live state, ETA, anti-peeking, and UI helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sendit.adapters.cli import show
from sendit.application.live import (
    MAX_SPARK_POINTS,
    node_live_from_heartbeat,
    sparkline,
    update_live,
)
from sendit.application.planning import Selection, build_submission
from sendit.application.state import JobStatus, NodeInfo, NodeStatus, RunState
from sendit.application.versions import _settings_payload
from sendit.application.views import run_detail, visible_live
from sendit.domain.ledger import Actor, Entry, EntryType
from sendit.domain.primitives import canonical_digest, plain
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target


def _base_study(**extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "study": {"name": "obs", "entrypoint": "m:f"},
        "stages": [{"name": "train"}],
    }
    raw.update(extra)
    return raw


def test_metric_spec_validates_fields_and_rejects_typos():
    """[metrics.<name>] parses valid specs and rejects typos, bad formats, and inverted bounds."""
    doc = StudyDocument.parse(
        _base_study(
            metrics={
                "loss": {
                    "label": "Train loss",
                    "goal": "lower",
                    "format": ".3f",
                    "headline": True,
                    "group": "health",
                    "warn_above": 10.0,
                    "abort_above": 1e6,
                }
            }
        )
    )
    assert doc.metrics["loss"].label == "Train loss"
    assert doc.metrics["loss"].headline is True
    assert doc.metrics["loss"].abort_above == 1e6

    with pytest.raises(ValidationError):
        StudyDocument.parse(_base_study(metrics={"loss": {"warn_abov": 10.0}}))

    with pytest.raises(ValidationError):
        StudyDocument.parse(_base_study(metrics={"loss": {"format": "not-a-spec"}}))

    with pytest.raises(ValidationError):
        StudyDocument.parse(
            _base_study(metrics={"loss": {"warn_below": 5.0, "warn_above": 2.0}})
        )

    with pytest.raises(ValidationError):
        StudyDocument.parse(
            _base_study(metrics={"loss": {"abort_below": 5.0, "abort_above": 5.0}})
        )


def test_metric_display_metadata_does_not_change_version_fingerprint():
    """Changing display/warning fields leaves settings hash intact; changing abort guards bumps it."""
    doc_a = StudyDocument.parse(
        _base_study(
            metrics={
                "loss": {
                    "label": "loss",
                    "goal": "lower",
                    "format": ".3f",
                    "headline": True,
                    "group": "train",
                    "warn_above": 10.0,
                }
            }
        )
    )
    doc_b = StudyDocument.parse(
        _base_study(
            stages=[{"name": "train", "stall_warn": 60}],
            metrics={
                "loss": {
                    "label": "Cross-entropy",
                    "goal": "info",
                    "format": ".4g",
                    "headline": False,
                    "group": "other",
                    "warn_above": 50.0,
                }
            },
        )
    )
    doc_c = StudyDocument.parse(
        _base_study(
            metrics={
                "loss": {
                    "label": "loss",
                    "abort_above": 100.0,
                }
            }
        )
    )
    hash_a = canonical_digest(plain(_settings_payload(doc_a)))
    hash_b = canonical_digest(plain(_settings_payload(doc_b)))
    hash_c = canonical_digest(plain(_settings_payload(doc_c)))
    assert hash_a == hash_b
    assert hash_c != hash_a


def test_live_state_stays_bounded_with_accurate_eta_and_warnings():
    """2,000 metric updates stay < 8 KB, sparklines <= 32 points, and ETA/warnings stay exact."""
    doc = StudyDocument.parse(
        _base_study(
            metrics={
                "loss": {"goal": "lower", "warn_above": 5.0, "abort_above": 1000.0},
                "gnorm": {"warn_above": 10.0},
            }
        )
    )
    live: dict[str, Any] = {}
    t0 = 1000.0
    points = [
        {
            "step": i,
            "total": 4000,
            "phase": "t1",
            "time": t0 + i * 0.5,
            "values": {"loss": 10.0 / (1 + 0.01 * i), "gnorm": 12.0 if i == 1999 else 1.5},
        }
        for i in range(2000)
    ]
    aborts = update_live(live, points, doc.metrics, t0 + 1000.0)
    assert aborts == []
    assert len(live["spark"]["loss"]) <= MAX_SPARK_POINTS
    assert len(json.dumps(live).encode("utf-8")) < 8192
    assert live["summary"]["loss"]["count"] == 2000
    assert live["summary"]["loss"]["trend"] == "down"
    assert live["progress"]["phase"] == "t1"
    assert live["progress"]["step"] == 1999
    assert live["progress"]["total"] == 4000
    assert live["progress"]["steps_per_sec"] == pytest.approx(2.0, rel=1e-2)
    assert live["progress"]["eta_seconds"] == pytest.approx(1000.5, rel=1e-2)
    # Loss recovered below warn_above=5.0, while gnorm triggered warn_above=10.0.
    assert "loss" not in live.get("warnings", {})
    assert "gnorm" in live["warnings"]

    # Phase switch resets ETA baseline cleanly.
    update_live(
        live,
        [{"step": 0, "total": 100, "phase": "t2", "time": t0 + 1100.0, "values": {"loss": 2.0}}],
        doc.metrics,
        t0 + 1100.0,
    )
    update_live(
        live,
        [{"step": 25, "total": 100, "phase": "t2", "time": t0 + 1125.0, "values": {"loss": 1.5}}],
        doc.metrics,
        t0 + 1125.0,
    )
    assert live["progress"]["phase"] == "t2"
    assert live["progress"]["steps_per_sec"] == pytest.approx(1.0, rel=1e-2)
    assert live["progress"]["eta_seconds"] == pytest.approx(75.0, rel=1e-2)

    # Sparkline renders descending curve cleanly.
    bars = sparkline([10.0, 7.0, 4.0, 2.0, 1.0])
    assert len(bars) == 5 and bars[0] == "█" and bars[-1] == "▁"


def test_visible_live_enforces_confirm_anti_peeking_and_stall_detection(tmp_path: Path):
    """Active confirm runs keep progress & health visible while stripping claim metrics."""
    from sendit.adapters.storage.local import LocalBlobStore

    (tmp_path / "m.py").write_text("def f(ctx): return {}\n")
    doc = StudyDocument.parse(
        {
            "study": {"name": "rigor", "entrypoint": "m:f"},
            "code": {"include": ["m.py"]},
            "stages": [{"name": "train", "stall_warn": 120}],
            "arms": [{"name": "base"}, {"name": "treat"}],
            "claims": [
                {
                    "name": "acc_claim",
                    "question": "better?",
                    "metric": "test_acc",
                    "better": "higher",
                    "treatment": "treat",
                    "baselines": ["base"],
                    "min_effect": 0.01,
                }
            ],
            "confirm": {"seeds": 2},
            "metrics": {
                "train_loss": {"label": "loss", "headline": True},
                "test_acc": {"label": "Test acc", "headline": True, "format": ".1%"},
            },
        }
    )
    blobs = LocalBlobStore(tmp_path / "blobs")
    sub = build_submission(
        doc,
        tmp_path,
        Target(backend="local"),
        Selection(mode=Mode.CONFIRM, seeds=(1, 2)),
        blobs=blobs,
        python=(sys.executable,),
        actor=Actor(name="tester"),
        request_id="r-conf",
    )
    entry = Entry(
        seq=1,
        time=100.0,
        run="r-conf",
        study="rigor",
        type=EntryType.RUN_SUBMITTED,
        actor=Actor(name="tester"),
        data={"submission": sub.model_dump(mode="json")},
        prev="0" * 64,
        hash="0" * 64,
    )
    run = RunState.begin(entry)
    job_state = next(iter(run.jobs.values()))
    job_state.status = JobStatus.RUNNING
    job_state.started_at = 100.0
    update_live(
        job_state.live,
        [
            {
                "step": 50,
                "total": 100,
                "phase": "t1",
                "time": 150.0,
                "values": {"train_loss": 2.5, "test_acc": 0.91},
                "event": {"name": "eval", "data": {"test_acc": 0.91, "step": 50}},
            }
        ],
        doc.metrics,
        150.0,
    )
    # While active and unpeeked: progress and train_loss are visible; test_acc is stripped everywhere.
    hidden_view = visible_live(run, job_state, now=160.0)
    assert hidden_view["progress"]["step"] == 50
    assert hidden_view["latest"] == {"train_loss": 2.5}
    assert "test_acc" not in hidden_view.get("summary", {})
    assert "test_acc" not in hidden_view.get("spark", {})
    assert "test_acc" not in hidden_view["events"][0]["data"]
    assert "stalled_seconds" not in hidden_view

    # After 200s (> stall_warn=120s) with no step progress, stall warning activates.
    stalled_view = visible_live(run, job_state, now=350.0)
    assert stalled_view["stalled_seconds"] == pytest.approx(200.0)

    # Once peeked, test_acc becomes visible.
    run.peeked = True
    peeked_view = visible_live(run, job_state, now=160.0)
    assert peeked_view["latest"]["test_acc"] == 0.91


def test_node_heartbeat_and_cli_render_live_ticker(tmp_path: Path):
    """Heartbeat hardware readings aggregate cleanly and render in status ticker & machine table."""
    live = node_live_from_heartbeat(
        {
            "heartbeat": 200.0,
            "running": 4,
            "cpu_percent": 62.4,
            "ram_gb": 12.5,
            "gpus": [{"index": 0, "used_mib": 20582.4, "total_mib": 81920.0, "busy": 78.0}],
        },
        now=200.0,
    )
    assert live["gpu_percent"] == 78.0
    assert live["vram_gb"] == pytest.approx(20.1, abs=0.05)
    assert live["vram_total_gb"] == 80.0
    assert live["cpu_percent"] == 62.4
    assert live["running"] == 4

    node = NodeInfo("pod-1", 100.0, 2.19, status=NodeStatus.READY, gpus=1, live=live)
    from sendit.domain.placement import NodeShape

    node.shape = NodeShape(gpus=1, vram_gb=80.0, cpus=16, memory_gb=64.0, gpu_model="A100")
    machine_text = show._machine_detail({"vram_gb": 80.0, "live": live, "reason": ""})
    assert "GPU 78%" in machine_text
    assert "VRAM 20.1/80G" in machine_text
    assert "CPU 62%" in machine_text
    assert "4 jobs" in machine_text

    # Verify live detail ticker formatting with trend arrow, warning badge, and ETA.
    detail = show._detail(
        {
            "status": "running",
            "failure": None,
            "values": {},
            "checkpoint_step": None,
            "live": {
                "progress": {"phase": "t2", "step": 600, "total": 1000, "eta_seconds": 180.0},
                "latest": {"loss": 3.85, "gnorm": 1.6e31},
                "summary": {
                    "loss": {"count": 5, "trend": "down"},
                    "gnorm": {"count": 5, "trend": "up"},
                },
                "warnings": {"gnorm": {"kind": "above", "limit": 1000.0, "value": 1.6e31}},
            },
            "non_finite_logged": {"loss": 1},
        },
        {
            "loss": {"label": "loss", "format": ".2f", "headline": True},
            "gnorm": {"label": "gnorm", "format": ".2g", "headline": True},
        },
    )
    assert "t2 600/1000 (60%)" in detail
    assert "loss 3.85↓" in detail
    assert "gnorm 1.6e+31↑⚠" in detail
    assert "ETA 3m" in detail
    assert "NaN/Inf logged: loss×1" in detail

    # Ensure run_detail surfaces burn_rate and est_remaining cleanly.
    (tmp_path / "m.py").write_text("def f(ctx): return {}\n")
    from sendit.adapters.storage.local import LocalBlobStore

    sub = build_submission(
        StudyDocument.parse(
            {"study": {"name": "econ", "entrypoint": "m:f"}, "code": {"include": ["m.py"]}, "stages": [{"name": "train"}]}
        ),
        tmp_path,
        Target(backend="local"),
        Selection(),
        blobs=LocalBlobStore(tmp_path / "b"),
        python=(sys.executable,),
        actor=Actor(name="t"),
        request_id="r-e",
    )
    run = RunState.begin(
        Entry(
            seq=1,
            time=100.0,
            run="r-e",
            study="econ",
            type=EntryType.RUN_SUBMITTED,
            actor=Actor(name="t"),
            data={"submission": sub.model_dump(mode="json")},
            prev="0" * 64,
            hash="0" * 64,
        )
    )
    run.nodes["pod-1"] = node
    j = next(iter(run.jobs.values()))
    j.status = JobStatus.RUNNING
    j.live = {"progress": {"step": 50, "total": 100, "eta_seconds": 600.0}}
    view = run_detail(run, now=120.0)
    assert view["burn_rate_usd_hr"] == pytest.approx(2.19)
    assert view["est_remaining_seconds"] == pytest.approx(600.0)
    assert "$2.19/h" in show.run_line(view)
    assert "ETA ~10m" in show.run_line(view)
