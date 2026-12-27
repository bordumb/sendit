"""End-to-end drills for Spec 0005: live metrics, abort guards, anti-peeking, watch, and CLI."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import signal
import time
from pathlib import Path

import pytest
from fakes.aws import stop_agent

from sendit.adapters.cli.app import run as cli_run
from sendit.adapters.home import Home


@pytest.fixture
def env_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    home_dir = tmp_path / "home"
    monkeypatch.setenv("SENDIT_HOME", str(home_dir))
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    work = tmp_path / "study"
    work.mkdir()
    monkeypatch.chdir(work)
    yield work
    if home_dir.is_dir():
        if door := Home(home_dir).read_door():
            with contextlib.suppress(ProcessLookupError):
                os.kill(door["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 10
            while Home(home_dir).busy() and time.monotonic() < deadline:
                time.sleep(0.05)
        for folder in home_dir.glob("nodes/*"):
            stop_agent(folder)


def _write_study(root: Path, study_toml: str, runner_py: str) -> None:
    (root / "study.toml").write_text(study_toml)
    (root / "runner.py").write_text(runner_py)


def _ask(capsys, *words: str) -> tuple[int, str]:
    capsys.readouterr()
    code = cli_run(list(words))
    return code, capsys.readouterr().out


def test_live_metrics_end_to_end_cli_sparkline_csv_events_and_watch(
    env_dir: Path, capsys
):
    """Full pipeline: ctx['log']/progress/event -> metrics.jsonl -> metrics/files/logs/status --watch."""
    _write_study(
        env_dir,
        """
[study]
name = "live-demo"
entrypoint = "runner:run_stage"

[code]
include = ["runner.py"]

[matrix]
seeds = [1, 2]

[[arms]]
name = "fast"
params = { scale = 0.5 }

[[arms]]
name = "slow"
params = { scale = 1.0 }

[[stages]]
name = "train"

[metrics.loss]
label = "Train loss"
goal = "lower"
format = ".3f"
headline = true
group = "train"

[metrics.gnorm]
label = "gnorm"
goal = "info"
format = ".2g"
warn_above = 50.0
group = "health"
""",
        """
import time

def run_stage(ctx):
    scale = float(ctx["params"]["scale"])
    ctx["progress"](step=0, total=5, phase="t1")
    for step in range(1, 6):
        loss = scale * (6.0 - step)
        gnorm = 100.0 if (step == 5 and scale > 0.7) else 2.0
        ctx["log"](
            {"loss": loss, "gnorm": gnorm, "grad/layer0": 0.5 * step},
            step=step,
            total=5,
            phase="t1",
        )
        time.sleep(0.02)
    ctx["event"]("phase_done", {"phase": "t1", "final_loss": scale})
    return {"loss": scale}
""",
    )
    code, out = _ask(capsys, "run", "--json")
    assert code == 0, out
    run_id = json.loads(out)["run"]

    # 1. `sendit metrics --sparkline` shows Unicode sparklines and warning badge on gnorm.
    code, out = _ask(capsys, "metrics", run_id, "--metric", "loss", "--metric", "gnorm", "--sparkline")
    assert code == 0, out
    assert "Train loss" in out
    assert "⚠" in out
    assert any(ch in out for ch in "▁▂▃▄▅▆▇█")

    # 2. `sendit metrics --group grad --format csv --full` exports full-resolution namespaced points.
    code, out = _ask(
        capsys, "metrics", run_id, "--group", "grad", "--arm", "fast", "--full", "--format", "csv"
    )
    assert code == 0, out
    rows = list(csv.DictReader(io.StringIO(out)))
    assert len(rows) == 10  # 2 seeds × 5 steps for arm=fast
    assert all(row["metric"] == "grad/layer0" and row["arm"] == "fast" for row in rows)

    # 3. `sendit logs --events` displays discrete ctx["event"] milestones.
    code, out = _ask(capsys, "logs", run_id, "--events", "--json")
    assert code == 0, out
    events = json.loads(out)
    assert len(events) == 4
    assert all(ev["name"] == "phase_done" for ev in events)

    # 4. `sendit files` exposes full-resolution `metrics.jsonl` read-only.
    code, out = _ask(capsys, "files", run_id, "--json")
    assert code == 0, out
    file_items = json.loads(out)["files"]
    metrics_files = [f for f in file_items if f["path"] == "metrics.jsonl"]
    assert len(metrics_files) == 4 and all(f["stored"] for f in metrics_files)

    # 5. `sendit status --watch` in non-TTY falls back cleanly and exits when done.
    code, out = _ask(capsys, "status", run_id, "--watch", "--interval", "0.2")
    assert code == 0, out
    assert "4 of 4 jobs done" in out


def test_abort_above_guard_terminates_diverging_job_with_ledger_trail(
    env_dir: Path, capsys
):
    """A job exceeding [metrics.<name>].abort_above aborts early and logs exact step/value."""
    _write_study(
        env_dir,
        """
[study]
name = "abort-guard"
entrypoint = "runner:run_stage"

[code]
include = ["runner.py"]

[matrix]
seeds = [1]

[[stages]]
name = "train"

[metrics.gnorm]
warn_above = 100.0
abort_above = 1e6
""",
        """
import time

def run_stage(ctx):
    ctx["log"]({"gnorm": 2.0}, step=1)
    time.sleep(0.1)
    ctx["log"]({"gnorm": 5e9}, step=2)
    # Would hang for 30s if abort_above did not stop it early.
    time.sleep(30.0)
    return {"gnorm": 5e9}
""",
    )
    started = time.monotonic()
    code, out = _ask(capsys, "run", "--json")
    elapsed = time.monotonic() - started
    assert code == 1, out
    assert elapsed < 15.0, f"expected early abort, took {elapsed:.1f}s"
    status = json.loads(out)
    job = status["job_list"][0]
    assert job["status"] == "failed"
    msg = job["failure"]["message"]
    assert "gnorm" in msg and "abort_above" in msg and "step 2" in msg


def test_confirm_live_metrics_hide_claim_metric_until_peek_or_finish(
    env_dir: Path, capsys
):
    """During an active --confirm run, live status/metrics show progress & grad_norm but hide claim metric."""
    gate = env_dir / "release.flag"
    _write_study(
        env_dir,
        """
[study]
name = "confirm-live"
entrypoint = "runner:run_stage"

[code]
include = ["runner.py"]

[[arms]]
name = "base"
params = { bonus = 0.0 }

[[arms]]
name = "treat"
params = { bonus = 0.2 }

[[claims]]
name = "acc_gain"
question = "Does treat beat base?"
metric = "test_acc"
better = "higher"
treatment = "treat"
baselines = ["base"]
min_effect = 0.05

[confirm]
seeds = 2
seed_list = [1, 2]

[[stages]]
name = "train"

[metrics.grad_norm]
label = "gnorm"
headline = true

[metrics.test_acc]
label = "Test acc"
headline = true
format = ".1%"
""",
        f"""
import pathlib, time

def run_stage(ctx):
    bonus = float(ctx["params"]["bonus"])
    ctx["log"]({{"grad_norm": 1.25, "test_acc": 0.6 + bonus}}, step=1, total=2, phase="eval")
    gate = pathlib.Path({str(gate)!r})
    deadline = time.monotonic() + 20.0
    while not gate.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    return {{"test_acc": 0.6 + bonus, "grad_norm": 1.25}}
""",
    )
    code, out = _ask(capsys, "freeze", "--yes")
    assert code == 0, out

    code, out = _ask(capsys, "run", "--confirm", "--detach", "--json")
    assert code == 0, out
    run_id = json.loads(out)["run"]

    # Wait until live grad_norm shows up on at least one running job.
    deadline = time.monotonic() + 15.0
    metrics_payload: dict = {}
    while time.monotonic() < deadline:
        code, out = _ask(capsys, "metrics", run_id, "--json")
        assert code == 0, out
        metrics_payload = json.loads(out)
        if metrics_payload.get("series"):
            break
        time.sleep(0.1)

    assert metrics_payload["scores_hidden"] is True
    names = {row["metric"] for row in metrics_payload["series"]}
    assert "grad_norm" in names
    assert "test_acc" not in names

    # Check status --json also shows progress/grad_norm and strips test_acc.
    code, out = _ask(capsys, "status", run_id, "--json")
    assert code == 0, out
    st = json.loads(out)
    assert st["scores_hidden"] is True
    for job in st["job_list"]:
        live = job.get("live") or {}
        assert "test_acc" not in (live.get("latest") or {})
        assert "test_acc" not in (live.get("spark") or {})

    # Release the jobs and wait for completion; afterwards test_acc is revealed cleanly.
    gate.write_text("go")
    code, out = _ask(capsys, "attach", run_id, "--json")
    assert code == 0, out

    code, out = _ask(capsys, "metrics", run_id, "--json")
    assert code == 0, out
    after = json.loads(out)
    assert after["scores_hidden"] is False
    assert "test_acc" in {row["metric"] for row in after["series"]}
