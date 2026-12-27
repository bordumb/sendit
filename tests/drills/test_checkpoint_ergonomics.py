"""End-to-end drills for Spec 0003: ctx['checkpoint'], multi-phase resume, NaN guard, and check --checkpoint."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import time
from pathlib import Path

import pytest
from fakes.aws import stop_agent

from sendit.adapters.cli.app import run
from sendit.adapters.home import Home


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SENDIT_HOME", raising=False)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    monkeypatch.chdir(root)
    yield root
    home = root / "experiments/.sendit"
    if home.is_dir():
        if door := Home(home).read_door():
            with contextlib.suppress(ProcessLookupError):
                os.kill(door["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 10
            while Home(home).busy() and time.monotonic() < deadline:
                time.sleep(0.05)
        for folder in home.glob("nodes/*"):
            stop_agent(folder)


def ask(capsys, *words):
    code = run([*words, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_checkpoint_helper_nan_guard_and_check_checkpoint_parity_drill(
    repo: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end drill: 6-step uninterrupted vs 3+3 interrupted-and-resumed bit-for-bit parity + NaN guard."""
    code, made = ask(capsys, "new", "ckpt-drill")
    assert code == 0
    folder = Path(made["folder"])
    monkeypatch.chdir(folder)

    # Configure `[stages.checkpoint]` with every_steps = 3 and keep_last = 2.
    study_path = folder / "study.toml"
    study_path.write_text(
        """\
[study]
name = "00001_ckpt-drill"
entrypoint = "ckpt_drill.runner:run_stage"

[code]
root = "src"
include = ["ckpt_drill"]

[params]
steps = 6
forget_rng = false

[practice]
seeds = [1]
params = { steps = 6 }

[matrix]
seeds = [1]

[[stages]]
name = "train"
resources = { cpus = 1 }
timeout = "2m"

[stages.checkpoint]
every_steps = 3
every = "5m"
keep_last = 2
on_preempt = true
"""
    )

    # Write a 2-phase deterministic study using the 5-line `ctx["checkpoint"]` helper + NaN poison check.
    runner_py = folder / "src/ckpt_drill/runner.py"
    runner_py.write_text(
        """\
import random


def run_stage(ctx):
    ckpt = ctx["checkpoint"]
    rng = random.Random(ctx["seeds"]["init"])
    state = ckpt.load()
    if state is None:
        state = {"phase": "t1", "step": 0, "weight": 0.25, "rng_state": rng.getstate(), "nan_refused": False}
    else:
        if not ctx["params"].get("forget_rng"):
            rng.setstate(state["rng_state"])

    total = int(ctx["params"]["steps"])
    for step in range(state["step"] + 1, total + 1):
        phase = "t1" if step <= total // 2 else "t2"
        state["weight"] = state["weight"] * 0.9 + rng.uniform(-0.1, 0.2)
        state["step"] = step
        state["phase"] = phase
        state["rng_state"] = rng.getstate()

        # Verify NaN-poison guard refuses non-finite state without clobbering checkpoints.
        if step == 2 and not state["nan_refused"]:
            saved_bad = ckpt.save(step=step, phase=phase, state={"weight": float("nan")})
            assert saved_bad is False, "NaN-poisoned checkpoint must be refused!"
            state["nan_refused"] = True

        if ckpt.maybe_save(step=step, phase=phase, state=state):
            if ctx["stopping"]():
                return {"partial": 1.0}

    return {"final_weight": state["weight"], "steps_done": float(state["step"]), "nan_guard_ok": float(state["nan_refused"])}
"""
    )

    # 1) `sendit check --checkpoint --json` passes with exact bit-for-bit parity (diff == 0.0 <= 1e-12)!
    code, checks = ask(capsys, "check", "--checkpoint")
    assert code == 0, checks
    assert len(checks) == 1
    assert checks[0]["name"] == "checkpoint resume parity"
    assert checks[0]["ok"] is True
    assert "resumed from step 3" in checks[0]["detail"]

    # 2) Break RNG restoration (`forget_rng = true`) -> `sendit check --checkpoint` catches the silent divergence!
    study_path.write_text(study_path.read_text().replace("forget_rng = false", "forget_rng = true"))
    code_bad, checks_bad = ask(capsys, "check", "--checkpoint")
    assert code_bad == 1
    assert checks_bad[0]["ok"] is False
    assert "final_weight differed" in checks_bad[0]["detail"]
