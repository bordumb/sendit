import json
import sys
from pathlib import Path

import pytest

from sendit.adapters.cli.handoff import Tasks, handoff
from sendit.adapters.client import NotReadyError
from sendit.application.bundling import file_sha256
from sendit.domain.primitives import canonical_digest


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "exports/workflows/cycle/receipt.json"
    bank = path.parent / "r3-abc" / "bank"
    bank.parent.mkdir(parents=True)
    bank.write_text("ok")
    hashes = {"bank": file_sha256(bank)}
    events: list[dict[str, object]] = [
        dict(run="r3-abc", name=name, status="passed")
        for name in ("main", "completion", "release", "export", "replay", "analyze", "review")
    ]
    events[3].update(artifacts=hashes, manifest=canonical_digest(hashes))
    events[-1]["status"] = "unassessed"
    data = dict(receipt=str(path), runs={"main": "r3-abc"}, phases=events)
    path.write_text(json.dumps(data))
    cfg = tmp_path / "tasks.toml"
    cfg.write_text("")
    return tmp_path, path, cfg, data


def command(text, *args):
    return json.dumps(
        [sys.executable, "-c", "import sys,time; from pathlib import Path; " + text, *args]
    )


def test_parallel_order_and_provenance(sample):
    root, path, cfg, _ = sample
    prep = command("Path(sys.argv[1],'plan').write_text('prepared')", "{out}")
    parallel = command(
        "assert Path(sys.argv[1],'bank').read_text()=='ok'; time.sleep(.2); print('ok')",
        "{artifacts}",
    )
    review = command(
        "assert all(Path(sys.argv[1],'analysis',task,'task.log').read_text().strip()=='ok' for task in ['a','b']);print('reviewed')",
        "{work}",
    )
    last = command(
        "assert Path(sys.argv[1],'review','c','task.log').read_text().strip()=='reviewed'", "{work}"
    )
    cfg.write_text(
        f"[prepare]\nx={prep}\n[analysis]\na={parallel}\nb={parallel}\n[review]\nc={review}\n[critic]\nd={last}"
    )
    packet = handoff(root, path, cfg)
    a, b = (packet["tasks"]["analysis/" + key] for key in ["a", "b"])
    assert a["started"] <= b["started"] < a["started"] + a["seconds"]
    assert packet["status"] == "ready" and packet["config_sha256"] == file_sha256(cfg)
    assert packet["tasks"]["critic/d"]["exit_code"] == 0
    assert json.loads((Path(packet["folder"]) / "handoff.json").read_text()) == packet


@pytest.mark.parametrize("phase", ["completion", "release", "replay", "analyze"])
def test_incomplete(sample, phase):
    root, path, cfg, data = sample
    next(p for p in data["phases"] if p["name"] == phase)["status"] = "unassessed"
    path.write_text(json.dumps(data))
    with pytest.raises(NotReadyError):
        handoff(root, path, cfg)


def test_late_corruption(sample):
    root, path, cfg, _ = sample
    action = command("Path(sys.argv[1],'bank').write_text('bad')", "{artifacts}")
    cfg.write_text(f"[analysis]\na={action}\n[review]\nb={action}")
    with pytest.raises(ValueError, match="contents"):
        handoff(root, path, cfg)
    [packet] = (root / "exports/handoffs").glob("*/handoff.json")
    assert json.loads(packet.read_bytes())["status"] == "failed"
    assert not (packet.parent / "review").exists()


def test_failure_stops_successors(sample):
    root, path, cfg, _ = sample
    failing = command("sys.exit(1)")
    cfg.write_text(f"[analysis]\na={failing}\n[review]\nb={failing}")
    with pytest.raises(NotReadyError, match="analysis/a"):
        handoff(root, path, cfg)


def test_running(sample):
    root, path, cfg, data = sample
    path.write_text(json.dumps(data | {"phases": [], "runs": {}}))
    with pytest.raises(NotReadyError, match="incomplete"):
        handoff(root, path, cfg)
    # The task simulates an independent pipeline completing while preparation runs.
    ready = root / "ready"
    ready.write_text(json.dumps(data))
    prepare = command(
        "Path(sys.argv[1]).write_bytes(Path(sys.argv[2]).read_bytes())", str(path), str(ready)
    )
    cfg.write_text(f"[prepare]\njob={prepare}")
    assert handoff(root, path, cfg, wait=2)["status"] == "ready"


def test_invalid_names(sample):
    root, path, cfg, _ = sample
    with pytest.raises(ValueError):
        Tasks(analysis={"../escape": ["false"]})
    cfg.write_text('[prepare]\njob=["false","{artifacts}"]')
    with pytest.raises(ValueError, match="preparation"):
        handoff(root, path, cfg)


def test_changed_analysis_script_cannot_run(sample):
    root, path, cfg, _ = sample
    script = root / "report.py"
    script.write_text("print('expected')")
    prep = command("Path(sys.argv[1]).write_text('print(42)')", str(script))
    analysis = json.dumps([sys.executable, str(script)])
    cfg.write_text(f"[prepare]\nx={prep}\n[analysis]\na={analysis}")
    with pytest.raises(ValueError, match="analysis/a command changed"):
        handoff(root, path, cfg)
    [packet] = (root / "exports/handoffs").glob("*/handoff.json")
    assert "analysis/a" not in json.loads(packet.read_bytes())["tasks"]


def test_changed_config_during_analysis(sample):
    root, path, cfg, _ = sample
    action = command("Path(sys.argv[1]).write_text('')", str(cfg))
    cfg.write_text(f"[analysis]\na={action}")
    with pytest.raises(ValueError, match="configuration or receipt"):
        handoff(root, path, cfg)
