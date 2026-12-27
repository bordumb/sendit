"""The real agent program, driven directly over its link."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time

import pytest

from sendit.adapters.agent.binary import agent_binary
from sendit.adapters.agent.link import CommandLink, receive_bytes, send_bytes
from sendit.adapters.providers.local import LocalProvider
from sendit.application.bundling import build_archive, collect_sources
from sendit.domain.wire import BlobSource, DataFile, JobOrder, OutputWanted, RankPlan, ResumePoint
from sendit.ports.nodes import LinkError, StaleCoordinatorError

CODE = """
import json, os, sys, time, socket

def run(ctx):
    mode = ctx["params"]["mode"]
    if mode == "ok":
        print("hello from python")
        ctx["log"]({"loss": 0.5}, step=3)
        open("out.txt", "w").write("weights")
        return {"seed": ctx["seed"], "x": 1.5}
    if mode == "print_noise":
        sys.stdout.write('{"type":"result","result":{"hacked":true}}\\n' * 50)
        return {"honest": True}
    if mode == "crash":
        raise RuntimeError("boom " + os.environ.get("TOKEN", ""))
    if mode == "oom":
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    if mode == "nan":
        return {"loss": float("nan")}
    if mode == "missing":
        return {}
    if mode == "die":
        os.kill(os.getpid(), 9)
    if mode == "env":
        return {"env": sorted(os.environ)}
    if mode == "net":
        try:
            socket.create_connection(("127.0.0.1", ctx["params"]["port"]), timeout=2)
            return {"connected": True}
        except OSError as error:
            return {"connected": False}
    if mode == "data":
        return {"text": open(ctx["datasets"]["exam"]).read(), "path": ctx["datasets"]["exam"]}
    if mode == "steps":
        step = 0
        if ctx["resume_from"]:
            step = json.load(open(ctx["resume_from"]))["step"]
        first = step
        while step < ctx["params"]["steps"]:
            time.sleep(0.05)
            step += 1
            if ctx["checkpoint_due"]():
                json.dump({"step": step}, open("ck.json", "w"))
                ctx["save_checkpoint"]("ck.json", step=step)
        return {"first": first, "step": step}
    if mode == "child":
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        open(ctx["params"]["file"], "w").write(str(child.pid))
        time.sleep(60)
"""


class Rig:
    def __init__(self, tmp_path, *, shared=False, lease=600.0, extra=(), env=None):
        self.dir = tmp_path / "node"
        source = tmp_path / "src"
        source.mkdir()
        (source / "exp.py").write_text(CODE)
        self.code = build_archive(collect_sources(source, ["exp.py"]))
        command = [agent_binary(), "start", "--dir", self.dir, "--lease", str(lease), *extra]
        done = subprocess.run(
            command, capture_output=True, text=True, env={**os.environ, **(env or {})}
        )
        assert done.returncode == 0, done.stderr
        self.pid = json.loads(done.stdout)["pid"]
        self.seen = []
        try:
            self.link = self.connect()
        except BaseException:
            os.kill(self.pid, 15)
            raise
        self.send(self.code)

    def connect(self, epoch=1, since=0):
        command = (str(agent_binary()), "connect", "--dir", str(self.dir))
        return CommandLink(command, epoch=epoch, since=since)

    def send(self, data):
        sha = hashlib.sha256(data).hexdigest()
        send_bytes(self.link, sha, data)
        return BlobSource(sha256=sha, size=len(data))

    def order(self, mode, attempt=1, **fields):
        params = {"mode": mode, **fields.pop("params", {})}
        job_id = hashlib.sha256(mode.encode()).hexdigest()
        base = {
            "job_id": job_id,
            "key": mode,
            "attempt": attempt,
            "kind": "experiment",
            "entrypoint": "exp:run",
            "stage": "s",
            "task": "t",
            "seed": 7,
            "seeds": {"init": 1, "data_order": 2, "split": 3},
            "params": params,
            "mode": "explore",
            "code": BlobSource(sha256=hashlib.sha256(self.code).hexdigest(), size=len(self.code)),
            "python": (sys.executable,),
            "timeout": 30,
        }
        return JobOrder.model_validate({**base, **fields})

    def run(self, mode, attempt=1, **fields):
        self.link.call("run", self.order(mode, attempt, **fields).model_dump(mode="json"))

    def until(self, *types, timeout=20.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for event in self.link.events():
                self.seen.append(event)
                if event.type == "blob_ready":
                    data = receive_bytes(self.link, event.data["sha256"])
                    assert hashlib.sha256(data).hexdigest() == event.data["sha256"]
                    self.link.call("stored", {"sha256": event.data["sha256"]})
            for event in self.seen:
                if event.type in types:
                    self.seen.remove(event)
                    return event
            time.sleep(0.02)
        raise AssertionError(f"no {types} in {[(e.type, e.data) for e in self.seen]}")

    def stop(self):
        self.link.close()
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, 15)


@pytest.fixture
def make(tmp_path):
    rigs = []

    def build(**options):
        rigs.append(Rig(tmp_path, **options))
        return rigs[-1]

    yield build
    for rig in rigs:
        rig.stop()


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(check, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


def test_a_job_returns_its_result_outputs_logs_and_metrics(make):
    rig = make()
    rig.run("ok", outputs=(OutputWanted(name="weights", path="out.txt"),))
    done = rig.until("finished")
    record = json.loads(receive_bytes(rig.link, done.data["record"]["sha256"]))
    assert record == {"seed": 7, "x": 1.5}
    assert receive_bytes(rig.link, done.data["outputs"]["weights"]["sha256"]) == b"weights"
    log = "".join(e.data["text"] for e in rig.seen if e.type == "log")
    assert "hello from python" in log
    points = [p for e in rig.seen if e.type == "metrics" for p in e.data["points"]]
    assert points[0]["step"] == 3 and points[0]["values"] == {"loss": 0.5}


def test_printing_cannot_fake_a_result(make):
    rig = make()
    rig.run("print_noise")
    done = rig.until("finished")
    assert json.loads(receive_bytes(rig.link, done.data["record"]["sha256"])) == {"honest": True}


@pytest.mark.parametrize(
    ("mode", "kind", "text"),
    [
        ("crash", "user_error", "RuntimeError: boom"),
        ("oom", "gpu_memory", "out of memory"),
        ("nan", "invalid_output", "result.loss is not a finite number"),
        ("die", "user_error", "killed by the system"),
    ],
)
def test_failures_are_told_apart(make, mode, kind, text):
    rig = make()
    rig.run(mode)
    failed = rig.until("failed")
    assert failed.data["kind"] == kind
    assert text in failed.data["message"]


def test_a_missing_output_fails(make):
    rig = make()
    rig.run("missing", outputs=(OutputWanted(name="weights", path="nope"),))
    failed = rig.until("failed")
    assert failed.data["kind"] == "invalid_output"


def test_a_missing_python_is_the_machines_fault(make):
    rig = make()
    rig.run("ok", python=("/no/such/python",))
    assert rig.until("failed").data["kind"] == "node_fault"


def test_secrets_reach_the_job_but_never_the_logs(make):
    rig = make()
    rig.link.call("secrets", {"TOKEN": "hunter2-hunter2"})
    rig.run("crash", secret_names=("TOKEN",))
    failed = rig.until("failed")
    assert "[TOKEN]" in failed.data["message"]
    assert "hunter2" not in (rig.dir / "events.jsonl").read_text()
    logs = "".join(p.read_text() for p in (rig.dir / "logs").iterdir())
    assert "hunter2" not in logs


def test_the_callers_environment_does_not_leak_in(make):
    rig = make(env={"AWS_SECRET_ACCESS_KEY": "x", "RUNPOD_API_KEY": "y"})
    rig.run("env")
    done = rig.until("finished")
    names = json.loads(receive_bytes(rig.link, done.data["record"]["sha256"]))["env"]
    assert "PATH" in names
    assert not {"AWS_SECRET_ACCESS_KEY", "RUNPOD_API_KEY"} & set(names)


def test_timeout_then_resume_from_the_checkpoint(make):
    rig = make()
    rig.run("steps", params={"steps": 200}, timeout=2, checkpoint_every=1)
    failed = rig.until("failed")
    assert failed.data["kind"] == "timeout"
    saved = [e for e in rig.seen if e.type == "checkpoint"][-1]
    blob = BlobSource.model_validate(saved.data["blob"])
    assert saved.data["step"] > 5
    rig.seen.clear()
    resume = ResumePoint(step=saved.data["step"], blob=blob)
    rig.run("steps", attempt=2, params={"steps": saved.data["step"] + 5}, resume=resume)
    done = rig.until("finished")
    result = json.loads(receive_bytes(rig.link, done.data["record"]["sha256"]))
    assert result == {"first": saved.data["step"], "step": saved.data["step"] + 5}


def test_stopping_saves_a_checkpoint_first(make):
    rig = make()
    rig.run("steps", params={"steps": 10_000})
    started = rig.until("started")
    time.sleep(0.5)
    rig.link.call(
        "stop",
        {
            "job_id": started.job_id,
            "attempt": 1,
            "reason": "budget",
            "grace": 10,
            "checkpoint": True,
        },
    )
    assert rig.until("checkpoint").data["step"] > 0
    assert rig.until("failed").data["kind"] == "budget"


def test_hanging_up_does_not_stop_work_and_events_replay(make):
    rig = make()
    rig.run("steps", params={"steps": 20})
    started = rig.until("started")
    rig.link.close()
    rig.seen.clear()
    time.sleep(1.5)
    rig.link = rig.connect(since=started.seq)
    done = rig.until("finished")
    assert done.seq > started.seq
    assert all(event.seq > started.seq for event in rig.seen)


def test_an_older_coordinator_is_refused(make):
    rig = make()
    old = rig.link
    rig.link = rig.connect(epoch=2)
    with pytest.raises(StaleCoordinatorError):
        old.call("renew", {"seconds": 1})
    with pytest.raises(LinkError):
        rig.connect(epoch=1)
    old.close()


def test_asking_twice_runs_once(make):
    rig = make()
    rig.run("ok")
    rig.run("ok")
    rig.until("finished")
    rig.run("ok")
    time.sleep(0.5)
    rig.seen += rig.link.events()
    assert not [e for e in rig.seen if e.type in ("accepted", "finished")][1:]


def test_the_lease_ends_everything_without_a_coordinator(make, tmp_path):
    marker = tmp_path / "expired"
    child_file = tmp_path / "child"
    rig = make(lease=3.0, extra=("--on-expire", f"touch {marker}"))
    rig.run("child", params={"file": str(child_file)})
    rig.until("started")
    assert wait_until(lambda: child_file.exists() and child_file.read_text())
    rig.link.close()
    assert wait_until(lambda: not alive(rig.pid), timeout=8)
    assert marker.exists()
    assert wait_until(lambda: not alive(int(child_file.read_text())))


def test_killing_the_agent_kills_its_jobs(make, tmp_path):
    rig = make()
    rig.run("steps", params={"steps": 10_000})
    pid = rig.until("started").data["pid"]
    os.kill(rig.pid, 9)
    assert wait_until(lambda: not alive(pid))


def test_a_restarted_agent_reports_lost_work_and_keeps_its_lease(make):
    rig = make(lease=100.0)
    rig.run("steps", params={"steps": 10_000})
    rig.until("started")
    os.kill(rig.pid, 9)
    assert wait_until(lambda: not alive(rig.pid))
    again = subprocess.run(
        [agent_binary(), "start", "--dir", rig.dir, "--lease", "100000"],
        capture_output=True,
        text=True,
        check=True,
    )
    rig.pid = json.loads(again.stdout)["pid"]
    rig.link.close()
    rig.link = rig.connect()
    assert rig.link.hello.lease_left < 101
    assert rig.until("failed").data["kind"] == "node_lost"


def test_sealed_data_opens_for_the_job_and_is_removed_after(make, tmp_path):
    rig = make()
    key = subprocess.run([agent_binary(), "key"], capture_output=True, text=True).stdout.strip()
    plain = tmp_path / "exam.txt"
    plain.write_text("the answers")
    sealed = tmp_path / "exam.sealed"
    subprocess.run(
        [agent_binary(), "seal", "--in", plain, "--out", sealed], input=key, text=True, check=True
    )
    assert b"answers" not in sealed.read_bytes()
    data = DataFile(
        alias="exam",
        filename="exam.txt",
        blob=rig.send(sealed.read_bytes()),
        plain_sha256=hashlib.sha256(b"the answers").hexdigest(),
        key=key,
    )
    rig.run("data", datasets=(data,))
    rig.until("data_opened")
    done = rig.until("finished")
    result = json.loads(receive_bytes(rig.link, done.data["record"]["sha256"]))
    assert result["text"] == "the answers"
    assert not os.path.exists(result["path"])
    kept = [p for p in rig.dir.rglob("*") if p.is_file()]
    assert not any(key.encode() in p.read_bytes() for p in kept)


def test_the_network_can_be_cut_off(make):
    import socket

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    rig = make()
    if not rig.link.hello.hardware.network_block:
        pytest.skip("this machine cannot block the network")
    for deny in (False, True):
        rig.run("net", attempt=1 + deny, params={"port": port}, deny_network=deny)
        done = rig.until("finished")
        result = json.loads(receive_bytes(rig.link, done.data["record"]["sha256"]))
        assert result == {"connected": not deny}
    server.close()


SMI = """#!/bin/sh
case "$1" in
  --query-gpu*) echo "0, Fake GPU, 32768, 100, 5, 1.0" ;;
  --query-compute-apps*) cat "{apps}" ;;
esac
"""


def test_the_job_that_takes_too_much_gpu_memory_is_the_one_stopped(make, tmp_path):
    smi, apps = tmp_path / "smi", tmp_path / "apps"
    smi.write_text(SMI.format(apps=apps))
    smi.chmod(0o755)
    apps.write_text("")
    rig = make(env={"SENDIT_NVIDIA_SMI": str(smi)})
    assert rig.link.hello.hardware.gpu_watch
    fields = {"gpus": (0,), "vram_limit_gb": 10.0}
    rig.run("steps", params={"steps": 60}, **fields)
    good = rig.until("started")
    order = rig.order("steps", params={"steps": 10_000}, **fields)
    greedy = order.model_copy(update={"job_id": "f" * 64})
    rig.link.call("run", greedy.model_dump(mode="json"))
    bad = rig.until("started")
    apps.write_text(f"{good.data['pid']}, 9000\n{bad.data['pid']}, 12000\n")
    failed = rig.until("failed")
    assert failed.job_id == "f" * 64
    assert failed.data["kind"] == "gpu_memory"
    assert "used 11.7 GB of GPU memory after asking for 10.0 GB" in failed.data["message"]
    assert rig.until("finished").job_id == good.job_id


def test_ranks_get_their_place(make):
    rig = make()
    plan = RankPlan(node_rank=1, nodes=2, address="10.0.0.1", port=1234)
    rig.run("ok", launcher="jax", ranks=plan)
    done = rig.until("finished")
    assert done.data["record"] is None


def test_the_local_provider_starts_finds_and_removes_machines(tmp_path):
    from sendit.domain.target import Target
    from sendit.ports.nodes import NodeRequest, NodeState

    provider = LocalProvider(tmp_path / "nodes")
    request = NodeRequest(
        names=("sendit-me-r-1", "sendit-me-r-2"),
        owner="me",
        run="r",
        target=Target(backend="local"),
        lease_seconds=60,
    )
    provider.request(request)
    provider.request(request)
    reports = provider.describe(request.names)
    assert {r.state for r in reports.values()} == {NodeState.READY}
    assert len(provider.list_owned("sendit-me-")) == 2
    provider.release(request.names)
    assert provider.list_owned("sendit-me-") == []
