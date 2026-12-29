"""Exercise launch preparation with local synthetic evidence and no Sendit jobs."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.prepare_launch import load

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_launch.py"


def command(source):
    return [
        sys.executable,
        "-c",
        "import sys, time; from pathlib import Path; out = Path(sys.argv[1]); " + source,
        "{out}",
    ]


def invoke(folder, *options, out="results"):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "prepare.json", "--out", out, *options],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=15,
    )


def setup_manifest(folder, **changes):
    data = b"1 0 1"
    (folder / "practice").write_bytes(data)
    config = dict(
        inputs={"practice": hashlib.sha256(data).hexdigest()},
        workers=2,
        timeout=5,
        checks={
            "recount": command(
                "n = Path('practice').read_text().split().count('1'); "
                "assert n == int((out / 'score').read_text()); print(n)"
            ),
            "score": command(
                "n = sum(map(int, Path('practice').read_text().split())); "
                "(out / 'score').write_text(str(n))"
            ),
        },
        needs={"recount": ["score"]},
        outputs={"score": ["score"]},
    )
    config.update(changes)
    (folder / "prepare.json").write_text(json.dumps(config))
    return config


def packet(folder):
    return json.loads((folder / "results/packet.json").read_text())


def test_dependency_can_finish_before_unrelated_check(tmp_path):
    # An all-checks barrier would deadlock. Workers can meet at this rendezvous.
    config = setup_manifest(tmp_path)
    config["checks"]["audit"] = command(
        "(out / 'ready').touch()\nwhile not (out / 'done').exists(): time.sleep(.01)"
    )
    config["checks"]["recount"][2] += (
        "\nwhile not (out / 'ready').exists(): time.sleep(.01)\n(out / 'done').touch()"
    )
    (tmp_path / "prepare.json").write_text(json.dumps(config))
    result = invoke(tmp_path)
    assert result.returncode == 0, result.stderr
    summary = packet(tmp_path)
    assert summary["status"] == "passed" and summary["review"] == "unassessed"
    assert summary["inputs"] == config["inputs"]
    checks = summary["checks"]
    assert checks["recount"]["needs"] == ["score"]
    assert checks["score"]["sha256"]["score"] == hashlib.sha256(b"2").hexdigest()
    assert checks["recount"]["sha256"]["recount.log"] == hashlib.sha256(b"2\n").hexdigest()
    assert checks["score"]["start_s"] + checks["score"]["elapsed_s"] <= checks["recount"]["start_s"]
    assert checks["recount"]["start_s"] < summary["elapsed_s"]
    assert invoke(tmp_path, "--verify").returncode == 0
    assert invoke(tmp_path).returncode == 2
    assert packet(tmp_path) == summary


@pytest.mark.parametrize(
    "source,status",
    [
        ("raise SystemExit(7)", "failed"),
        ("pass", "invalid"),
        ("(out / 'score').symlink_to(Path('practice').absolute())", "invalid"),
        ("time.sleep(10)", "timed_out"),
    ],
)
def test_failed_prerequisite_blocks_descendants(tmp_path, source, status):
    config = setup_manifest(tmp_path, timeout=1)
    config["checks"]["score"] = command(source)
    config["checks"]["other"] = command("print('independent')")
    config["checks"]["last"] = command("raise AssertionError()")
    config["needs"]["last"] = ["other", "recount"]
    (tmp_path / "prepare.json").write_text(json.dumps(config))
    assert invoke(tmp_path).returncode == 1
    summary = packet(tmp_path)
    assert summary["status"] == "failed"
    checks = summary["checks"]
    assert checks["score"]["status"] == status
    assert checks["other"]["status"] == "passed"
    for name in ("recount", "last"):
        assert checks[name]["status"] == "blocked"
        assert not (tmp_path / f"results/{name}.log").exists()
    assert invoke(tmp_path, "--verify").returncode == 2


@pytest.mark.parametrize(
    "filename", ["prepare.json", "practice", "results/score", "results/score.log"]
)
def test_verify_rejects_changed_files_without_rerunning(tmp_path, filename):
    setup_manifest(tmp_path)
    assert invoke(tmp_path).returncode == 0
    before = packet(tmp_path)
    with (tmp_path / filename).open("a") as stream:
        stream.write(" ")
    assert invoke(tmp_path, "--verify").returncode == 2
    assert packet(tmp_path) == before


def test_missing_and_stale_inputs_prevent_execution(tmp_path):
    setup_manifest(tmp_path)
    practice = tmp_path / "practice"
    practice.unlink()
    assert invoke(tmp_path).returncode == 2
    practice.write_text("2")
    assert invoke(tmp_path).returncode == 2
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("path", ["Path('practice')", "out / 'score'", "Path('prepare.json')"])
def test_recheck_even_after_last_command(tmp_path, path):
    config = setup_manifest(tmp_path)
    config["checks"]["recount"][2] += f"; ({path}).write_text('changed')"
    (tmp_path / "prepare.json").write_text(json.dumps(config))
    assert invoke(tmp_path).returncode == 1
    assert packet(tmp_path)["status"] == "failed"
    assert "error" in packet(tmp_path)


def test_prior_command_cannot_supply_stale_output(tmp_path):
    config = setup_manifest(tmp_path)
    config["checks"]["prior"] = command("(out / 'score').write_text('2')")
    config["needs"]["score"] = ["prior"]
    (tmp_path / "prepare.json").write_text(json.dumps(config))
    assert invoke(tmp_path).returncode == 1
    checks = packet(tmp_path)["checks"]
    assert checks["score"]["status"] == "invalid" and checks["recount"]["status"] == "blocked"


@pytest.mark.parametrize(
    "changes",
    [
        {"needs": {"other": ["score"]}},
        {"needs": {"score": ["missing"]}},
        {"needs": {"score": ["recount"], "recount": ["score"]}},
        {"needs": {"recount": "score"}},
        {"inputs": {}},
        {"workers": 9},
        {"checks": {"test": ["uv", "run", "sendit", "smoke"]}, "needs": {}, "outputs": {}},
        {"outputs": {"missing": ["file"]}},
        {"outputs": {"score": ["../escape"]}},
        {"outputs": {"score": ["/absolute"]}},
        {"outputs": {"score": ["packet.json"]}},
        {"outputs": {"score": ["RECOUNT.log"]}},
        {"outputs": {"score": ["a/b"], "recount": ["a"]}},
        {"outputs": {"score": ["a"], "recount": ["A"]}},
    ],
)
def test_invalid_manifest(tmp_path, changes):
    setup_manifest(tmp_path, **changes)
    with pytest.raises(ValueError):
        load(tmp_path / "prepare.json")
