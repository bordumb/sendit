"""End-to-end drills for tail-CPU local offload (releasing GPU pods early) and smoke GPU advisor."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fakes.runpod import FakeRunpod

from sendit.adapters.agent.link import CommandLinks, receive_file, send_file
from sendit.adapters.agent.remote import Installer
from sendit.adapters.cli.app import run as cli_run
from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.providers.local import LocalProvider
from sendit.adapters.providers.runpod import RunpodProvider
from sendit.adapters.secrets import MemoryVault, SealedFiles
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.compiler import Selection
from sendit.application.coordinator import Coordinator, Settings, Tools
from sendit.application.planning import build_submission
from sendit.domain.ledger import Actor, verify_chain
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target
from sendit.ports.nodes import NodeReport, NodeRequest, NodeState, Protections

ME = Actor(name="tester")

STUDY = """\
[study]
name = "gpu-then-cpu"
entrypoint = "pkg.run:run_stage"

[code]
root = "src"
include = ["pkg"]

[params]
verify_sleep = 1.2

[practice]
seeds = [1]

[matrix]
seeds = [1]

[[stages]]
name = "train"
outputs = [{ name = "bundle", path = "bundle.json" }]
resources = { cpus = 1, gpus = 1 }
timeout = "2m"

[[stages]]
name = "verify"
inputs = ["train.bundle"]
resources = { cpus = 1, gpus = 0 }
timeout = "2m"
"""

CODE = """\
import json
import time


def run_stage(ctx):
    if ctx["task"] == "train":
        with open("bundle.json", "w") as f:
            json.dump({"seed": ctx["seed"], "weight": 42.0}, f)
        return {"train_loss": 0.12}
    with open(ctx["inputs"]["train"]["bundle"]) as f:
        data = json.load(f)
    time.sleep(float(ctx["params"].get("verify_sleep", 0.0)))
    return {"verified_weight": data["weight"], "ok": 1.0}
"""


def _make_study(root: Path, study_text: str = STUDY) -> StudyDocument:
    (root / "src/pkg").mkdir(parents=True, exist_ok=True)
    (root / "src/pkg/__init__.py").write_text("")
    (root / "src/pkg/run.py").write_text(CODE)
    (root / "study.toml").write_text(study_text)
    import tomllib

    return StudyDocument.parse(tomllib.loads(study_text))


def _drive_to_done(coord: Coordinator, run_id: str, timeout: float = 40.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        coord.tick()
        if not coord.runs[run_id].active:
            return coord.runs[run_id]
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} did not finish within {timeout}s")


@pytest.fixture
def cloud_pair(tmp_path: Path):
    fake = FakeRunpod(tmp_path / "cloud", stock={1: 9}, price=1.39)
    runpod = RunpodProvider(
        "test-key",
        tmp_path / "rp-state",
        endpoint=fake.url,
        ssh=str(fake.ssh),
        installer=Installer(retry_every=0.2),
        patience=0.01,
    )
    local_store = tmp_path / "store"
    local = LocalProvider(tmp_path / "local-nodes", store=local_store)
    yield fake, runpod, local, local_store
    fake.close()


def test_gpu_pod_released_before_tail_cpu_stage_finishes_with_full_ledger_integrity(
    tmp_path: Path, cloud_pair
):
    """When GPU `train` finishes, GPU pod is released and tail `verify` runs on $0/h local CPU."""
    fake, runpod, local, store_dir = cloud_pair
    doc = _make_study(tmp_path / "exp")
    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(store_dir)

    def pick_provider(target: Target) -> Any:
        return local if target.backend == "local" else runpod

    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=CommandLinks(),
        relay=(send_file, receive_file),
        provider=pick_provider,
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    coord = Coordinator(
        tools,
        Settings(
            owner="test",
            poll_seconds=0.2,
            release_every=0.2,
            allow_local_cpu=True,
            local_python=(sys.executable,),
        ),
        epoch=1,
    )
    target = Target.parse(
        {
            "backend": "runpod",
            "nodes": 1,
            "node": {"gpu": "RTX5090", "gpus": 1},
            "lease": {"length": "1h", "max_budget_usd": 10.0, "max_hourly_usd_per_node": 2.0},
        }
    )
    sub = build_submission(
        doc,
        tmp_path / "exp",
        target,
        Selection(mode=Mode.EXPLORE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=ME,
        request_id="req-offload",
    )
    try:
        run_id = coord.submit(sub)
        run = _drive_to_done(coord, run_id)
    finally:
        coord.close()

    assert run.outcome == "done"
    assert not fake.running()
    verify_chain(ledger.entries())

    gpu_nodes = [n for n in run.nodes.values() if not n.local]
    local_nodes = [n for n in run.nodes.values() if n.local]
    assert len(gpu_nodes) == 1
    assert len(local_nodes) == 1
    assert local_nodes[0].hourly_usd == 0.0

    jobs = {s.job.stage: s for s in run.jobs.values()}
    assert jobs["train"].result is not None and jobs["verify"].result is not None
    assert jobs["train"].result["nodes"] == [gpu_nodes[0].name]
    assert jobs["verify"].result["nodes"] == [local_nodes[0].name]
    assert jobs["verify"].result["values"]["verified_weight"] == 42.0

    # GPU pod was released BEFORE the slow local verify stage finished!
    assert gpu_nodes[0].released_at is not None
    assert jobs["verify"].ended_at is not None
    assert gpu_nodes[0].released_at < jobs["verify"].ended_at

    # Second run where GPU `train` is reused: `verify` is forced fresh by changing nothing?
    # Better: edit verify sleep so verify has a new job ID while train is reused -> ZERO GPU pods rented!
    doc2 = _make_study(tmp_path / "exp2", STUDY.replace("verify_sleep = 1.2", "verify_sleep = 0.0"))
    # Keep train identical by giving train its own params (or verify param differs only in verify):
    # Actually `params` is shared, so just check `train` reuse directly by copying commit?
    # Even cleaner: run the same study again after deleting only verify's commit!
    from sendit.application.commits import CommitStore

    store_main = CommitStore(blobs, "main")
    (store_dir / "records" / store_main._name(jobs["verify"].job.id)).unlink()
    assert store_main.load(jobs["train"].job.id) is not None
    assert store_main.load(jobs["verify"].job.id) is None

    pods_before = len(fake.pods)
    coord2 = Coordinator(
        tools,
        Settings(
            owner="test",
            poll_seconds=0.2,
            release_every=0.2,
            allow_local_cpu=True,
            local_python=(sys.executable,),
        ),
        epoch=2,
    )
    sub2 = build_submission(
        doc,
        tmp_path / "exp",
        target,
        Selection(mode=Mode.EXPLORE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=ME,
        request_id="req-offload-reused",
    )
    try:
        run2_id = coord2.submit(sub2)
        run2 = _drive_to_done(coord2, run2_id)
    finally:
        coord2.close()
    del doc2
    assert run2.outcome == "done"
    assert len(fake.pods) == pods_before  # ZERO new GPU pods rented!
    assert run2.spent(time.time()) == 0.0


def test_cpu_offload_falls_back_cleanly_to_remote_when_local_worker_unavailable(
    tmp_path: Path, cloud_pair
):
    """If local CPU offload fails to start or cannot fit CPU/RAM, fall back cleanly to remote GPU pod."""
    fake, runpod, _local, store_dir = cloud_pair
    doc = _make_study(tmp_path / "exp", STUDY.replace("verify_sleep = 1.2", "verify_sleep = 0.0"))
    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(store_dir)

    class _FailingLocalProvider:
        def protections(self, target: Target) -> Protections:
            del target
            return Protections(paid=False, provider_timer=False, shared_store=True)

        def offers(self, target: Target):
            del target
            return ()

        def request(self, request: NodeRequest) -> None:
            del request
            raise RuntimeError("Linux-only CUDA wheel cannot install on macOS")

        def describe(self, names) -> dict[str, NodeReport]:
            return {name: NodeReport(name=name, state=NodeState.GONE) for name in names}

        def release(self, names) -> None:
            del names

        def list_owned(self, prefix: str) -> list[NodeReport]:
            del prefix
            return []

    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=CommandLinks(),
        relay=(send_file, receive_file),
        provider=lambda t: _FailingLocalProvider() if t.backend == "local" else runpod,
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    coord = Coordinator(
        tools,
        Settings(
            owner="test",
            poll_seconds=0.2,
            release_every=0.2,
            allow_local_cpu=True,
            local_python=(sys.executable,),
        ),
        epoch=1,
    )
    target = Target.parse(
        {
            "backend": "runpod",
            "nodes": 1,
            "node": {"gpu": "RTX5090", "gpus": 1},
            "lease": {"length": "1h", "max_budget_usd": 10.0, "max_hourly_usd_per_node": 2.0},
        }
    )
    sub = build_submission(
        doc,
        tmp_path / "exp",
        target,
        Selection(mode=Mode.EXPLORE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=ME,
        request_id="req-fallback",
    )
    try:
        run_id = coord.submit(sub)
        run = _drive_to_done(coord, run_id)
    finally:
        coord.close()

    assert run.outcome == "done"
    assert not fake.running()
    assert not run.preflight_failed
    jobs = {s.job.stage: s for s in run.jobs.values()}
    gpu_nodes = [n for n in run.nodes.values() if not n.local]
    assert len(gpu_nodes) == 1
    assert jobs["verify"].result is not None
    assert jobs["verify"].result["nodes"] == [gpu_nodes[0].name]


def test_cpu_stages_remote_keeps_all_stages_on_cloud_pod(tmp_path: Path, cloud_pair):
    """Setting `cpu_stages = 'remote'` keeps tail CPU stages on the remote target."""
    fake, runpod, local, store_dir = cloud_pair
    doc = _make_study(tmp_path / "exp", STUDY.replace("verify_sleep = 1.2", "verify_sleep = 0.0"))
    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(store_dir)
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=CommandLinks(),
        relay=(send_file, receive_file),
        provider=lambda t: local if t.backend == "local" else runpod,
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    coord = Coordinator(
        tools,
        Settings(
            owner="test",
            poll_seconds=0.2,
            release_every=0.2,
            allow_local_cpu=True,
            local_python=(sys.executable,),
        ),
        epoch=1,
    )
    target = Target.parse(
        {
            "backend": "runpod",
            "nodes": 1,
            "node": {"gpu": "RTX5090", "gpus": 1},
            "lease": {"length": "1h", "max_budget_usd": 10.0, "max_hourly_usd_per_node": 2.0},
            "cpu_stages": "remote",
        }
    )
    sub = build_submission(
        doc,
        tmp_path / "exp",
        target,
        Selection(mode=Mode.EXPLORE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=ME,
        request_id="req-remote-only",
    )
    try:
        run_id = coord.submit(sub)
        run = _drive_to_done(coord, run_id)
    finally:
        coord.close()

    assert run.outcome == "done"
    assert not any(n.local for n in run.nodes.values())
    assert len(fake.pods) == 1 and not fake.running()


def test_smoke_cli_recommends_cheaper_gpu_without_editing_target(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    """`sendit smoke` prints cheaper in-stock GPU options and never mutates the target file."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SENDIT_HOME", raising=False)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    monkeypatch.setenv("RUNPOD_API_KEY", "test-key")

    fake = FakeRunpod(tmp_path / "cloud", stock={1: 9}, price=1.89)
    orig_answer = fake.answer

    def priced_catalog(request, body):
        status, payload = orig_answer(request, body)
        if status == 200 and isinstance(payload, dict) and "availability" in payload:
            gpu_id = payload.get("id", "")
            if "L40S" in gpu_id:
                payload["price"] = {"secure": 0.86, "community": 0.70}
            elif "4090" in gpu_id:
                payload["price"] = {"secure": 0.59, "community": 0.44}
            elif "L4" in gpu_id:
                payload["price"] = {"secure": 0.39, "community": 0.30}
        return status, payload

    fake.answer = priced_catalog  # type: ignore[method-assign]
    orig_create = fake.create

    pid_file = tmp_path / "train.pid"

    def a100_create(body, key):
        status, pod = orig_create(body, key)
        if status == 201:
            smi = fake.home(pod) / "smi"
            # Report an 80 GB A100 using 4 GB VRAM for the training PID and 14% GPU utilization.
            smi.write_text(
                "#!/bin/sh\n"
                'case "$1" in\n'
                '  --query-gpu*) echo "0, NVIDIA A100-SXM4-80GB, 81920, 4096, 14, 1.0" ;;\n'
                f'  --query-compute-apps*) [ -f "{pid_file}" ] && echo "$(cat "{pid_file}"), 4096" ;;\n'
                "esac\n"
            )
            smi.chmod(0o755)
        return status, pod

    fake.create = a100_create  # type: ignore[method-assign]

    root = tmp_path / "proj"
    _make_study(root, STUDY.replace("verify_sleep = 1.2", "verify_sleep = 0.0"))
    (root / "src/pkg/run.py").write_text(
        f"""\
import json
import os
import time


def run_stage(ctx):
    if ctx["task"] == "train":
        with open({str(pid_file)!r}, "w") as pf:
            pf.write(str(os.getpid()))
        time.sleep(2.5)
        with open("bundle.json", "w") as f:
            json.dump({{"seed": ctx["seed"], "weight": 42.0}}, f)
        return {{"train_loss": 0.12}}
    with open(ctx["inputs"]["train"]["bundle"]) as f:
        data = json.load(f)
    return {{"verified_weight": data["weight"], "ok": 1.0}}
"""
    )
    (root / "sendit.toml").write_text(
        f'[providers.runpod]\ncredential = "env:RUNPOD_API_KEY"\n'
        f'[providers.runpod.options]\nendpoint = "{fake.url}"\nssh = "{fake.ssh}"\n'
    )
    (root / "targets").mkdir()
    target_path = root / "targets/a100.toml"
    target_text = (
        'backend = "runpod"\n'
        'cpu_stages = "remote"\n'
        "[node]\n"
        'gpu = "A100"\n'
        "gpus = 1\n"
        "[lease]\n"
        'length = "1h"\n'
        "max_budget_usd = 10.0\n"
        "max_hourly_usd_per_node = 2.5\n"
    )
    target_path.write_text(target_text)
    monkeypatch.chdir(root)
    try:
        code = cli_run(["smoke", "--target", "a100", "--max-usd", "2", "--yes", "--json"])
        out = json.loads(capsys.readouterr().out)
    finally:
        import contextlib
        import os
        import signal

        from sendit.adapters.home import Home

        home = Home(root / ".sendit")
        if door := home.read_door():
            with contextlib.suppress(ProcessLookupError):
                os.kill(door["pid"], signal.SIGTERM)
        fake.close()

    assert code == 0 and out["outcome"] == "done"
    # FakeRunpod reports 32 GB GPU with ~1 MB peak -> cheaper GPUs (L4, RTX4090, L40S) are recommended!
    alt_gpus = [item["gpu"] for item in out["gpu_alternatives"]]
    assert "L4" in alt_gpus and "RTX4090" in alt_gpus
    assert any("Cheaper in-stock GPUs" in line for line in out["advice"])
    # Target file was NEVER modified!
    assert target_path.read_text() == target_text
