"""A real, separately connected helper and private content store."""

import hashlib
import json
import time

import pytest

from agent import test_agent
from sendit.adapters.agent.link import receive_bytes
from sendit.domain.wire import OutputWanted, RankPlan

PRODUCER = """
from pathlib import Path
import time

def run(ctx):
    mode = ctx["params"]["mode"]
    if mode == "fallback":
        assert "stage_output" not in ctx and "declare_output" not in ctx
        mode = "serial"
    if mode == "undeclared":
        ctx["declare_output"]("unknown", ["a"])
    root = Path("out")
    root.mkdir()
    ids = ["b", "a"]
    if mode == "duplicate":
        ids = ["a", "a"]
    if mode == "escape":
        ids = ["../a"]
    if mode != "serial":
        ctx["declare_output"]("payload", ids)
    first = root / "a"
    first.write_bytes(b"first")
    if mode == "large":
        with first.open("wb") as stream:
            stream.truncate((128 << 20) + 1)
    if mode == "link":
        first.rename("outside")
        first.symlink_to("../outside")
    if mode != "serial":
        ctx["stage_output"]("payload", "a", "other" if mode == "wrong_path" else first)
    if mode == "crash":
        raise ValueError("producer failed")
    if mode in ("wait", "bound"):
        Path(ctx["params"]["marker"]).touch()
        while not Path(ctx["params"]["resume"]).exists():
            time.sleep(.01)
    if mode == "change":
        first.write_bytes(b"other")
    if mode != "serial":
        ctx["stage_output"]("payload", "a", first)
    if mode == "extra":
        (root / "unlisted").write_bytes(b"!")
    if mode == "unknown":
        ctx["stage_output"]("payload", "other", first)
    second = root / "b"
    second.write_bytes(b"second")
    if mode not in ("serial", "missing"):
        ctx["stage_output"]("payload", "b", second)
    if mode == "bound":
        Path(ctx["params"]["completed"]).touch()
    if mode == "late":
        first.write_bytes(b"other")
    return {"decision": True}
"""
OUTPUT = (OutputWanted(name="payload", path="out"),)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(test_agent, "CODE", PRODUCER)
    machine = test_agent.Rig(tmp_path)
    try:
        yield machine
    finally:
        machine.stop()


def _files(rig, done):
    tree = done.data["outputs"]["payload"]
    assert tree["kind"] == "tree"
    files = json.loads(receive_bytes(rig.link, tree["sha256"]))["files"]
    return {f["path"]: receive_bytes(rig.link, f["sha256"]) for f in files}


def test_part_transfers_before_producer_finishes_and_serial_files_match(rig, tmp_path):
    marker, resume = tmp_path / "started", tmp_path / "resume"
    rig.run("wait", outputs=OUTPUT, params={"marker": str(marker), "resume": str(resume)})
    part = rig.until("blob_ready")
    assert part.data["sha256"] == hashlib.sha256(b"first").hexdigest()
    assert test_agent.wait_until(marker.exists)
    assert not any(e.type in ("checkpoint", "finished") for e in rig.seen + rig.link.events())
    resume.touch()
    done = rig.until("finished")
    assert [x["bytes"] for x in done.data["usage"]["staging"]] == [5, 6]
    staged = _files(rig, done)
    assert list(staged) == ["b", "a"]
    rig.run("serial", outputs=OUTPUT)
    serial = rig.until("finished")
    assert staged == _files(rig, serial) == {"a": b"first", "b": b"second"}
    assert done.data["record"] == serial.data["record"]


@pytest.mark.parametrize(
    "mode",
    [
        "unknown",
        "undeclared",
        "wrong_path",
        "link",
        "duplicate",
        "escape",
        "change",
        "late",
        "large",
        "missing",
        "extra",
        "crash",
    ],
)
def test_no_publication_after_bad_upload_or_producer_failure(rig, mode):
    rig.run(mode, outputs=OUTPUT)
    failure = rig.until("failed", "finished")
    assert failure.type == "failed"
    assert failure.data["kind"] == ("user_error" if mode == "crash" else "invalid_output")
    assert "record" not in failure.data and "outputs" not in failure.data


def test_private_store_refusal_during_final_commit(rig):
    rig.run("normal", outputs=OUTPUT)
    until = time.monotonic() + 10
    refused = False
    while time.monotonic() < until:
        for event in rig.link.events():
            assert event.type not in ("checkpoint", "finished")
            if event.type == "failed":
                assert refused and event.data["kind"] == "invalid_output"
                return
            if event.type == "blob_ready":
                sha = event.data["sha256"]
                data = receive_bytes(rig.link, sha)
                if data in (b"first", b"second"):
                    rig.link.call("stored", {"sha256": sha})
                else:
                    assert json.loads(data)["files"]
                    rig.link.call("refuse", {"sha256": sha, "reason": "disk full"})
                    refused = True
        time.sleep(0.01)
    pytest.fail("the failed upload did not stop the attempt")


def test_replaced_coordinator_cannot_commit_staged_files(rig, tmp_path):
    marker, resume = tmp_path / "started", tmp_path / "resume"
    rig.run("wait", outputs=OUTPUT, params={"marker": str(marker), "resume": str(resume)})
    first = rig.until("blob_ready")
    rig.link.close()
    rig.link = rig.connect(epoch=2, since=first.seq)
    resume.touch()
    assert rig.until("failed", "finished").type == "failed"


def test_cancellation_while_consumer_is_interrupted(rig):
    rig.run("normal", outputs=OUTPUT)
    started = rig.until("started")
    # Withhold all subsequent acknowledgments. The uploader must still stop.
    time.sleep(0.2)
    rig.link.call(
        "stop",
        {
            "job_id": started.job_id,
            "attempt": 1,
            "reason": "budget",
            "grace": 0,
            "checkpoint": False,
        },
    )
    assert test_agent.wait_until(
        lambda: any(e.type == "failed" for e in rig.link.events()), timeout=3
    )


def test_stalled_direct_store_does_not_hold_the_job_after_stop(rig):
    import socket

    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(5)
        rig.run("normal", outputs=OUTPUT)
        ready = []

        def waiting():
            ready.extend(e for e in rig.link.events() if e.type == "blob_ready")
            return bool(ready)

        assert test_agent.wait_until(waiting, timeout=5)
        event = ready[0]
        address = f"http://127.0.0.1:{server.getsockname()[1]}/private"
        rig.link.call("upload", {"sha256": event.data["sha256"], "link": address})
        connection, _ = server.accept()
        with connection:
            rig.link.call(
                "stop",
                {
                    "job_id": event.job_id,
                    "attempt": 1,
                    "reason": "budget",
                    "grace": 0,
                    "checkpoint": False,
                },
            )
            failed = rig.until("failed", "finished", timeout=3)
            assert failed.type == "failed" and "record" not in failed.data
        assert not any(e.type == "blob_sent" for e in rig.seen)


def test_backpressure_blocks_second_part_until_first_is_accepted(rig, tmp_path):
    marker, resume, completed = (tmp_path / name for name in ("first", "resume", "second"))
    rig.run(
        "bound",
        outputs=OUTPUT,
        params={"marker": str(marker), "resume": str(resume), "completed": str(completed)},
    )
    assert test_agent.wait_until(marker.exists)
    resume.touch()
    # No acknowledgements yet. First upload can overlap work, second must block.
    time.sleep(0.2)
    assert not completed.exists()
    assert rig.until("failed", "finished").type == "finished"
    assert completed.exists()


def test_multi_node_uses_ordinary_directory_fallback(rig):
    plan = RankPlan(node_rank=0, nodes=2, address="127.0.0.1", port=1234)
    rig.run("fallback", outputs=OUTPUT, ranks=plan)
    result = rig.until("finished", "failed")
    assert result.type == "finished" and result.data["usage"]["staging"] == []
    assert _files(rig, result) == {"a": b"first", "b": b"second"}
