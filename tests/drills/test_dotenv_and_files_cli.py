"""End-to-end CLI drills for `.env` auto-loading, stale daemon env refresh, and `sendit files`."""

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
from sendit.adapters.client import Client
from sendit.adapters.home import Home


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SENDIT_HOME", raising=False)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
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


def test_stale_local_daemon_refreshes_env_from_repo_dotenv_without_leaking_secrets(
    repo: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    code, made = ask(capsys, "new", "env-check")
    assert code == 0
    folder = Path(made["folder"])
    monkeypatch.chdir(folder)

    # 1) Start a local --practice run WITHOUT RUNPOD_API_KEY set anywhere.
    code, status = ask(capsys, "run", "--practice")
    assert code == 0 and status["outcome"] == "done"

    home = Home(repo / "experiments/.sendit")
    first_door = home.read_door()
    assert first_door is not None
    first_pid = first_door["pid"]
    first_env_hash = first_door["env"]

    # 2) Add RUNPOD_API_KEY to repo/.env (above experiments/sendit.toml) while the daemon is idle.
    secret = "rp_test_secret_987654321"
    (repo / ".env").write_text(f"RUNPOD_API_KEY={secret}\n")

    # 3) Next client connection detects stale env on idle daemon, restarts it, and picks up key.
    with Client(folder) as client:
        hello = client.connection.hello
        assert hello["api"] == 1
        second_door = home.read_door()
        assert second_door is not None
        assert second_door["pid"] != first_pid
        assert second_door["env"] != first_env_hash

    # 4) Busy daemon: while an active run is executing, changing repo/.env refreshes
    #    the daemon in-place WITHOUT killing the active run or changing its PID.
    gate = folder / "release.flag"
    runner_py = folder / "src/env_check/runner.py"
    runner_py.write_text(
        runner_py.read_text()
        .replace("import random\n", "import os\nimport random\nimport time\n")
        .replace(
            'ctx["log"]({"loss": loss}, step=step)',
            'if step == 0:\n'
            '            end = time.monotonic() + 30\n'
            f'            while not os.path.exists({str(gate)!r}) and time.monotonic() < end:\n'
            '                time.sleep(0.02)\n'
            '        ctx["log"]({"loss": loss}, step=step)',
        )
    )
    code, started = ask(capsys, "run", "--practice", "--detach")
    assert code == 0
    busy_run_id = started["run"]
    busy_pid = second_door["pid"]

    secret2 = "rp_rotated_secret_112233"
    (repo / ".env").write_text(f"RUNPOD_API_KEY={secret2}\n")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)

    try:
        with Client(folder) as client:
            # Trigger connection: must keep the SAME daemon PID (didn't kill the active run)
            # AND refresh door["env"] in-place from the updated repo/.env.
            assert client.connection.hello["api"] == 1
            third_door = home.read_door()
            assert third_door is not None
            assert third_door["pid"] == busy_pid
            assert third_door["env"] != second_door["env"]
            # Direct refresh_env also rejects non-provider keys cleanly.
            secret3 = "rp_rotated_again_445566"
            updated = client.call("refresh_env", values={"RUNPOD_API_KEY": secret3, "IGNORED": "x"})
            assert updated == {"updated": ["RUNPOD_API_KEY"]}
            gate.write_text("go")
            finished = client.wait(busy_run_id, timeout=60)
            assert finished["outcome"] == "done"
    finally:
        gate.write_text("go")

    # 5) Secret values must NEVER appear anywhere on disk inside `.sendit/`.
    for path in home.root.rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            assert secret.encode() not in raw, f"secret leaked into {path}"
            assert secret2.encode() not in raw, f"rotated secret leaked into {path}"
            assert secret3.encode() not in raw, f"direct refresh secret leaked into {path}"


def test_files_cli_lists_cats_copies_and_enforces_confirm_hiding(
    repo: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    code, made = ask(capsys, "new", "inspect-files", "--template", "compare")
    assert code == 0
    folder = Path(made["folder"])
    monkeypatch.chdir(folder)

    # 1) Run practice so `predictions` output and `record.json` are stored.
    code, status = ask(capsys, "run", "--practice")
    assert code == 0 and status["outcome"] == "done"
    run_id = status["run"]

    # 2) `sendit files --json` lists records and predictions outputs without touching `.sendit/`.
    code, listed = ask(capsys, "files", run_id)
    assert code == 0 and listed["run"] == run_id
    paths = {(item["job"], item["output"], item["path"]) for item in listed["files"]}
    assert any(out == "predictions" for _, out, _ in paths)
    assert any(out == "record" and path == "record.json" for _, out, path in paths)

    # 3) `--cat` matches BOTH logical output name (`predictions`) AND declared filename (`predictions.json`).
    train_job = next(item["job"] for item in listed["files"] if item["output"] == "predictions")
    code = run(["files", run_id, "--job", train_job, "--cat", "predictions"])
    out = capsys.readouterr().out
    assert code == 0
    parsed = json.loads(out)
    assert isinstance(parsed, list) and len(parsed) == 300

    code_by_filename = run(["files", run_id, "--job", train_job, "--cat", "predictions.json"])
    out_by_filename = capsys.readouterr().out
    assert code_by_filename == 0
    assert json.loads(out_by_filename) == parsed

    # 4) `--out` copies saved files cleanly with their declared filenames into `exports/debug`.
    export_dir = folder / "exports/debug"
    code, copied = ask(capsys, "files", run_id, "--job", train_job, "--out", str(export_dir))
    assert code == 0 and len(copied["copied"]) >= 2
    assert (export_dir / "predictions.json").is_file()
    assert json.loads((export_dir / "record.json").read_text())["steps"] == 20

    # 5) Missing file gives actionable error.
    code, err = ask(capsys, "files", run_id, "--job", train_job, "--cat", "nonexistent")
    assert code == 2 and "Available:" in err["error"]["message"]

    # 6) Confirm anti-peeking: while a confirm run is active and unpeeked, `sendit files` is refused.
    study_toml = folder / "study.toml"
    study_toml.write_text(
        study_toml.read_text()
        .replace("steps = 500", "steps = 20")
        .replace("trials_per_arm = 3", "trials_per_arm = 1")
        .replace("seeds = [1, 2, 3]", "seeds = [1]")
        .replace("seeds = 6\nrepeat_jobs = 1", "seeds = 2\nrepeat_jobs = 0")
    )
    assert run(["data", "seal"]) == 0
    capsys.readouterr()
    assert run(["run", "--tune"]) == 0
    capsys.readouterr()
    # Hold confirm jobs on a gate file so we deterministically observe an active confirm run.
    gate = folder / "release.flag"
    method_py = folder / "src/inspect_files/method.py"
    method_py.write_text(
        method_py.read_text().replace(
            "import json\n",
            "import json\nimport os\nimport time\n",
        ).replace(
            'with open("predictions.json", "w") as file:',
            'if ctx["mode"] == "confirm":\n'
            '        end = time.monotonic() + 30\n'
            f'        while not os.path.exists({str(gate)!r}) and time.monotonic() < end:\n'
            '            time.sleep(0.02)\n'
            '    with open("predictions.json", "w") as file:',
        )
    )
    assert run(["freeze", "--yes"]) == 0
    capsys.readouterr()
    code, started = ask(capsys, "run", "--confirm", "--detach")
    assert code == 0
    confirm_id = started["run"]
    try:
        code, blocked = ask(capsys, "files", confirm_id)
        assert code == 3 and "stay hidden" in blocked["error"]["message"]
    finally:
        gate.write_text("go")

    # Once confirm finishes, `sendit files` works cleanly.
    with Client(folder) as client:
        done = client.wait(confirm_id, timeout=60)
        assert done["outcome"] == "done"
    code, after = ask(capsys, "files", confirm_id)
    assert code == 0 and after["files"]
