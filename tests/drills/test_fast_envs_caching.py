"""Local agent & CLI drills for Spec 0004: Layer A atomic cache, stale .tmp cleanup, and Layer B fallback."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from sendit.adapters.agent.binary import agent_binary
from sendit.adapters.agent.link import CommandLink, send_bytes
from sendit.adapters.cli.app import run as cli_run
from sendit.application.bundling import SourceFile, build_archive, file_sha256
from sendit.domain.primitives import canonical_digest


def _start_agent(folder: Path, name: str) -> CommandLink:
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [agent_binary(), "start", "--dir", str(folder), "--node", name, "--lease", "300"],
        check=True,
        capture_output=True,
    )
    return CommandLink((agent_binary(), "connect", "--dir", str(folder)), epoch=1, since=0)


def _stop_agent(folder: Path, link: CommandLink) -> None:
    link.close()
    res = subprocess.run(
        [agent_binary(), "status", "--dir", str(folder)], capture_output=True, text=True
    )
    if res.returncode == 0:
        pid = json.loads(res.stdout)["pid"]
        import contextlib
        import signal

        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)


def _wait_prepared(link: CommandLink, timeout: float = 30.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for ev in link.events():
            if ev.type == "prepared":
                return ev
        time.sleep(0.05)
    raise AssertionError("timed out waiting for prepared event")


def test_agent_layer_a_atomic_cache_reuses_venv_prunes_stale_tmp_and_layer_b_stale_falls_back(
    tmp_path: Path,
):
    """Proves Layer A cache `.complete` reuse + stale `.tmp.*` pruning + Layer B stale `.sendit-env.json` fallback."""
    cache_dir = tmp_path / "shared-cache"
    venvs_dir = cache_dir / "venvs"
    venvs_dir.mkdir(parents=True)

    # Plant a stale `.tmp.999` directory with old mtime (> 30m ago) to prove lazy pruning.
    stale_tmp = venvs_dir / "deadbeef.tmp.999"
    stale_tmp.mkdir()
    (stale_tmp / "partial").write_text("corrupt")
    old_time = time.time() - 3600
    os.utime(stale_tmp, (old_time, old_time))

    install_log = tmp_path / "install_count.txt"
    lock_file = tmp_path / "requirements.lock"
    lock_file.write_text("# empty test lock\n")
    lock_sha = file_sha256(lock_file)
    archive_bytes = build_archive([SourceFile("requirements.lock", lock_file, executable=False)])
    import hashlib

    archive_sha = hashlib.sha256(archive_bytes).hexdigest()
    archive_ref = {"sha256": archive_sha, "size": len(archive_bytes), "kind": "file"}
    script = (
        f'mkdir -p .venv/bin && ln -sf "{sys.executable}" .venv/bin/python '
        f'&& echo 1 >> "{install_log}"'
    )
    setup_key = canonical_digest([archive_sha, ["/bin/sh", "-c", script]])

    # Plant a STALE baked venv (wrong lock_sha256 in `.sendit-env.json`) to prove runtime fallback!
    stale_baked = tmp_path / "fake-baked-venv"
    (stale_baked / "bin").mkdir(parents=True)
    (stale_baked / "bin/python").symlink_to(sys.executable)
    (stale_baked / ".sendit-env.json").write_text(
        json.dumps({"lock_sha256": "0" * 64, "env_hash": "stale"})
    )

    dir1 = tmp_path / "agent1"
    link1 = _start_agent(dir1, "n1")
    try:
        send_bytes(link1, archive_sha, archive_bytes)
        setup = {
            "key": setup_key,
            "archive": archive_ref,
            "command": ["/bin/sh", "-c", script],
            "python": ".venv/bin/python",
            "lock_sha256": lock_sha,
            "cache_dir": str(cache_dir),
            "uv_cache": True,
            "baked_venv": str(stale_baked),
        }
        link1.call(
            "prepare", {"command": [], "timeout": 60, "python": [sys.executable], "setup": setup}
        )
        ev1 = _wait_prepared(link1)
        assert ev1.data["ok"] is True, ev1.data
        runtime = ev1.data["runtime"]
        assert runtime["source"] == "installed" and runtime["lock_sha256"] == lock_sha
        assert runtime["fallback"] is True
        assert not stale_tmp.exists(), "stale .tmp directory should be pruned lazily"
        assert (venvs_dir / setup_key / ".complete").read_text().strip() == lock_sha
        assert len(install_log.read_text().splitlines()) == 1

        # 2) Fresh second agent sharing the same cache_dir hits `.complete` -> ZERO re-installs!
        dir2 = tmp_path / "agent2"
        link2 = _start_agent(dir2, "n2")
        try:
            send_bytes(link2, archive_sha, archive_bytes)
            link2.call(
                "prepare",
                {"command": [], "timeout": 60, "python": [sys.executable], "setup": setup},
            )
            ev2 = _wait_prepared(link2)
            assert ev2.data["ok"] is True, ev2.data
            runtime = ev2.data["runtime"]
            assert runtime["source"] == "cached" and runtime["lock_sha256"] == lock_sha
            assert runtime["fallback"] is True
            assert len(install_log.read_text().splitlines()) == 1

            # 3) Matching Layer B baked_venv `.sendit-env.json` skips BOTH install AND Layer A cache!
            (stale_baked / ".sendit-env.json").write_text(
                json.dumps({"lock_sha256": lock_sha, "env_hash": "fresh"})
            )
            setup_fresh = {**setup, "cache_dir": None}
            link2.call(
                "prepare",
                {"command": [], "timeout": 60, "python": [sys.executable], "setup": setup_fresh},
            )
            ev3 = _wait_prepared(link2)
            assert ev3.data["ok"] is True, ev3.data
            runtime = ev3.data["runtime"]
            assert runtime["source"] == "baked" and runtime["lock_sha256"] == lock_sha
            assert runtime["fallback"] is False
            assert len(install_log.read_text().splitlines()) == 1
        finally:
            _stop_agent(dir2, link2)
    finally:
        _stop_agent(dir1, link1)


def test_image_bake_dry_run_and_list_cli(tmp_path: Path, capsys, monkeypatch):
    """`sendit image bake --dry-run --json` and `sendit image list --json` work end-to-end."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SENDIT_HOME", raising=False)
    root = tmp_path / "proj"
    (root / "src/pkg").mkdir(parents=True)
    (root / "src/pkg/__init__.py").write_text("")
    (root / "src/pkg/run.py").write_text("def run(ctx): return {'ok': 1.0}\n")
    (root / "requirements.lock").write_text("numpy==2.1.0\n")
    (root / "sendit.toml").write_text("")
    (root / "study.toml").write_text(
        f"""\
[study]
name = "img-cli"
entrypoint = "pkg.run:run"

[environment]
python = "3.12"
lock = "requirements.lock"
image = "runpod/pytorch@sha256:{"a" * 64}"

[code]
root = "src"
include = ["pkg"]

[matrix]
seeds = [1]

[[stages]]
name = "train"
resources = {{ cpus = 1 }}
"""
    )
    monkeypatch.chdir(root)
    code = cli_run(["image", "bake", "--registry", "ghcr.io/demo/envs", "--dry-run", "--json"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and len(out["env_hash"]) == 16
    assert "/opt/sendit-venv/.sendit-env.json" in out["dockerfile"]

    code2 = cli_run(["image", "list", "--json"])
    assert code2 == 0
    assert json.loads(capsys.readouterr().out) == []
