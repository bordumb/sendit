"""A slow SSH supervisor must publish its own identity before the first status poll."""

from types import SimpleNamespace

import pytest

from sendit.adapters.hosts import keeper


def test_start_waits_past_stale_pid_until_supervisor_is_visible(tmp_path, monkeypatch):
    pid = tmp_path / "keeper/pid"
    pid.parent.mkdir()
    pid.write_text("10")
    child = SimpleNamespace(pid=11, poll=lambda: None)
    monkeypatch.setattr(keeper.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(keeper.time, "sleep", lambda t: pid.write_text("11"))
    keeper.start(tmp_path)
    assert pid.read_text() == "11"


def test_start_surfaces_early_failure(tmp_path, monkeypatch):
    child = SimpleNamespace(pid=11, poll=lambda: 1)
    monkeypatch.setattr(keeper.subprocess, "Popen", lambda *a, **kw: child)
    with pytest.raises(SystemExit, match="exited before startup"):
        keeper.start(tmp_path)


def test_start_bounds_wait_for_missing_pid(tmp_path, monkeypatch):
    child = SimpleNamespace(pid=11, poll=lambda: None)
    clock = iter([0, 11])
    monkeypatch.setattr(keeper.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(keeper, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(SystemExit, match="publish its PID"):
        keeper.start(tmp_path)
