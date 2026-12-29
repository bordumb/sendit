"""Exercise the local check runner in temporary directories with synthetic commands."""

import fcntl
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_checks import parse_config

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_checks.py"


def invoke(folder, config):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(config), "--out", "results"],
        cwd=folder,
        capture_output=True,
        timeout=15,
    )


def python(source, *args):
    return [sys.executable, "-c", source, *args]


def test_parallel_checks_inherit_cwd_and_respect_slots(tmp_path):
    # Both first checks must start before either can finish.
    source = """
import pathlib, sys, time
pathlib.Path(sys.argv[1]).touch()
while not pathlib.Path(sys.argv[2]).exists():
    time.sleep(.01)
print(sys.argv[3])
print("stderr", file=sys.stderr)
"""
    literal = "$(touch injected) *"
    commands = {
        "a": python(source, "a", "b", literal),
        "b": python(source, "b", "a", literal),
        "c": python("print('last')"),
    }
    config = tmp_path / "inputs/checks.toml"
    config.parent.mkdir()
    config.write_text(
        "workers=2\ntimeout=5\n[checks]\n"
        + "".join(f"{k}={json.dumps(v)}\n" for k, v in commands.items())
    )
    result = invoke(tmp_path, config)
    assert result.returncode == 0, result.stderr
    out = tmp_path / "results"
    assert (tmp_path / "a").exists() and (tmp_path / "b").exists()
    assert not (tmp_path / "injected").exists()
    for name in ("a", "b"):
        assert set((out / f"{name}.log").read_text().splitlines()) == {literal, "stderr"}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "passed"
    a, b, c = summary["checks"].values()
    ends = [row["start_s"] + row["elapsed_s"] for row in (a, b)]
    assert max(a["start_s"], b["start_s"]) < min(ends) <= c["start_s"] < summary["elapsed_s"]
    assert invoke(tmp_path, config).returncode == 2
    assert json.loads((out / "summary.json").read_text()) == summary


def test_failures_and_timeout_preserve_all_results(tmp_path):
    # A surviving grandchild would keep this lock held even after its parent exits.
    child = """
import fcntl, time
lock = open("lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
print("locked", flush=True)
time.sleep(10)
"""
    commands = {
        "bad": python("raise SystemExit(7)"),
        "missing": ["./missing"],
        "slow": python("import subprocess, sys; subprocess.run(sys.argv[1:])", *python(child)),
        "last": python("print('done')"),
    }
    config = tmp_path / "checks.json"
    config.write_text(json.dumps(dict(workers=1, timeout=1, checks=commands)))
    assert invoke(tmp_path, config).returncode == 1
    out = tmp_path / "results"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed"
    checks = summary["checks"]
    assert checks["bad"]["status"] == "failed" and checks["bad"]["exit_code"] == 7
    assert checks["missing"]["status"] == "launch_failed"
    assert "missing" in (out / "missing.log").read_text()
    assert checks["slow"]["status"] == "timed_out"
    assert (out / "slow.log").read_text().strip() == "locked"
    with (tmp_path / "lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert checks["last"]["status"] == "passed" and checks["last"]["exit_code"] == 0


@pytest.mark.parametrize(
    "invalid",
    [
        '{"checks":{}}',
        '{"checks":{"x":["true"],"x":["false"]}}',
        '{"checks":{"x":["true"],"X":["false"]}}',
        '{"checks":{"../x":["true"]}}',
        '{"checks":{"x":"true"}}',
        '{"checks":{"x":[]}}',
        '{"checks":{"x":["  "]}}',
        '{"checks":{"x":["true",1]}}',
        '{"checks":{"x":["true"]},"worker":2}',
        '{"checks":{"x":["true"]},"workers":9}',
        '{"checks":{"x":["true"]},"workers":true}',
        '{"checks":{"x":["true"]},"timeout":0}',
    ],
)
def test_reject_invalid_config(invalid):
    with pytest.raises(ValueError):
        parse_config(invalid.encode(), ".json")
