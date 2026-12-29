"""Fault injection through a real CommandLink, including control traffic and retries."""

import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from sendit.adapters.agent import link as relay
from sendit.adapters.storage.local import CorruptBlobError, LocalBlobStore
from sendit.application.session import NodeSession
from sendit.ports.nodes import LinkError, NodeReport, NodeState, StaleCoordinatorError

DATA = b"0123456789abcdefghi"
SHA = hashlib.sha256(DATA).hexdigest()
# Five chunks mean the entire tail can arrive in reverse order with window four.
SERVER = """
import base64, hashlib, json, sys, zlib
mode, data = sys.argv[1], sys.argv[2].encode()
sha = hashlib.sha256(data).hexdigest()
def emit(**fields):
    print(json.dumps(fields), flush=True)
pending = []
attempt = 0
for line in sys.stdin:
    req = json.loads(line)
    op, args, number = req["op"], req["args"], req["id"]
    if op == "hello":
        hello = dict(protocol=1, version="0.1.0", node="n", lease_left=120.0,
                     hardware=dict(cpus=1, os="linux", arch="arm64", memory_gb=1.0))
        emit(reply=number, ok=True, value=hello)
        if mode.startswith("session"):
            emit(seq=1, time=1.0, type="blob_ready", job_id="j", attempt=3,
                 data=dict(sha256=sha, size=len(data)))
    elif op == "get":
        off = args["offset"]
        if not off:
            attempt += 1
            if attempt == 2 and mode == "drop":
                emit(**pending.pop())
        part = data[off:off+4]
        value = dict(data=base64.b64encode(part).decode(), last=off+len(part)==len(data))
        if mode != "legacy":
            if off:
                assert args["length"] == len(part) and args["size"] == len(data)
            value.update(sha256=sha, ranges=1, size=len(data), chunk_size=4,
                         offset=off, length=len(part))
        answer = dict(reply=number, ok=True, value=value)
        if mode.startswith("binary"):
            del value["data"]
            value["binary_bytes"] = len(part)
            if off == 4:
                if mode == "binary-duplicate":
                    value["data"] = "aaaa"
                if mode == "binary-size":
                    value["binary_bytes"] = (1 << 20) + 1
                if mode == "binary-bool":
                    value["binary_bytes"] = True
                if mode == "binary-range":
                    del value["ranges"]
                if mode == "binary-truncated":
                    emit(**answer)
                    sys.stdout.buffer.write(part[:-1])
                    sys.exit()
            emit(**answer)
            sys.stdout.buffer.write(part)
            sys.stdout.buffer.flush()
            emit(heartbeat=True, lease_left=99.0)
            continue
        if mode.startswith("packed"):
            payload = zlib.compress(part)
            if off == 4 and attempt == 1:
                payload = {
                    "packed-truncated": payload[:-1],
                    "packed-trailing": payload + zlib.compress(b""),
                    "packed-long": zlib.compress(b"x" * (2 << 20)),
                    "packed-short": zlib.compress(part[:-1]),
                    "packed-invalid": b"invalid",
                    "packed-corrupt": zlib.compress(b"xxxx"),
                }.get(mode, payload)
                if mode == "packed-length":
                    value["length"] = 1 << 32
            value.update(encoding="zlib", data=base64.b64encode(payload).decode())
            if mode == "packed-unknown" and attempt == 1:
                value["encoding"] = "other"
            if mode == "packed-legacy" and attempt == 1:
                del value["ranges"]
        if mode == "layout":
            value["chunk_size"] = 2**30
        if off == 4:
            if mode in ("disconnect", "session-disconnect"):
                sys.exit()
            if mode == "large-event":
                emit(seq=1, time=1.0, type="log", data={"text": "x" * (3 << 20)})
            if mode == "replace":
                emit(replaced=True)
                continue
            if mode == "frame":
                print("x" * (3 << 20), flush=True)
                continue
            if mode in ("block", "session-block") or (mode == "drop" and attempt == 1):
                pending.append(answer)
                emit(heartbeat=True, lease_left=115.0)
                continue
            if mode == "session-retry" and attempt == 1:
                value["data"] = "YWFhYQ=="
            if mode == "session-bad":
                value["offset"] = 0
            value.update({
                "digest": {"sha256": "f"*64}, "overlap": {"offset": 3},
                "skip": {"offset": 8}, "bool": {"length": True}, "size": {"size": 18},
                "length": {"length": 3}, "eof": {"last": True}, "change": {"chunk_size": 3},
                "version": {"ranges": 2}, "extra": {"data": "YWFhYWE="},
                "short": {"data":"YWE="}, "corrupt": {"data":"YWFhYQ=="},
            }.get(mode, {}))
        if off and mode in ("reverse", "duplicate"):
            pending.append(answer)
            if len(pending) == 4:
                if mode == "duplicate":
                    emit(**pending[-1])
                    emit(**pending[-1])
                for reply in reversed(pending):
                    emit(**reply)
                pending.clear()
        else:
            emit(**answer)
    else:
        emit(reply=number, ok=True, value=op)
        emit(heartbeat=True, lease_left=110.0, control=op)
"""


def command(mode, data=DATA):
    return (sys.executable, "-c", SERVER, mode, data.decode())


def connect(mode, data=DATA, window=4):
    return relay.CommandLink(command(mode, data), epoch=1, since=0, get_window=window)


@pytest.fixture(autouse=True)
def fast_failure(monkeypatch):
    monkeypatch.setattr(relay, "_GET_TIMEOUT", 2)


def wait_until(check):
    deadline = time.monotonic() + 3
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.mark.parametrize(
    ("mode", "window", "data", "effective"),
    [
        ("reverse", 4, DATA, 4),
        ("binary", 4, DATA, 4),
        ("legacy", 8, DATA, 1),
        ("normal", 1, DATA, 1),
        ("normal", 2, DATA, 2),
        ("normal", 8, DATA[:12], 2),
        ("normal", 8, b"", 1),
    ],
)
def test_modes_and_coverage(tmp_path, mode, window, data, effective):
    sha = hashlib.sha256(data).hexdigest()
    with closing(connect(mode, data, window)) as link:
        assert relay.receive_bytes(link, sha) == data
        dest = tmp_path / "out"
        assert relay.receive_file(link, sha, dest) == sha
        assert dest.read_bytes() == data
        assert link.transfer.window == effective
        assert link.transfer.raw == len(data)
        assert not link._replies


@pytest.mark.parametrize(
    "mode",
    [
        "binary-size",
        "binary-bool",
        "binary-duplicate",
        "binary-range",
        "binary-truncated",
        "digest",
        "overlap",
        "skip",
        "bool",
        "size",
        "length",
        "eof",
        "change",
        "version",
        "extra",
        "short",
        "duplicate",
        "disconnect",
        "layout",
        "frame",
        "replace",
        "corrupt",
    ],
)
def test_invalid_reply_preserves_existing_destination(tmp_path, mode):
    dest = tmp_path / "out"
    dest.write_bytes(b"original")
    error = {"replace": StaleCoordinatorError, "corrupt": CorruptBlobError}.get(mode, LinkError)
    with closing(connect(mode)) as link:
        with pytest.raises(error):
            relay.receive_file(link, SHA, dest)
        assert not link._replies
    assert dest.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [dest]


def test_deadline_drops_old_ids_and_restarts_from_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "_GET_TIMEOUT", 0.25)
    with closing(connect("drop")) as link:
        with pytest.raises(LinkError, match="no answer"):
            relay.receive_file(link, SHA, tmp_path / "out")
        assert not link._replies and not list(tmp_path.iterdir())
        assert relay.receive_bytes(link, SHA) == DATA
        assert not link._replies and not link._late


def test_connection_cap_shared_by_callers_and_close_interrupts_all(tmp_path):
    with ThreadPoolExecutor(2) as workers, closing(connect("block")) as link:
        downloads = [
            workers.submit(relay.receive_file, link, SHA, tmp_path / str(i)) for i in range(2)
        ]
        wait_until(lambda: link.heartbeat and len(link._replies) == 4)
        assert link.call("renew") == "renew"
        assert len(link._replies) == 4
        link.close()
        for download in downloads:
            with pytest.raises(LinkError):
                download.result(timeout=1)
        assert not list(tmp_path.iterdir())


def test_configuration_and_advertised_size(monkeypatch):
    monkeypatch.setenv("SENDIT_GET_WINDOW", "999")
    with pytest.raises(ValueError, match="SENDIT_GET_WINDOW"):
        connect("normal", window=None)
    monkeypatch.setenv("SENDIT_GET_WINDOW", "1")
    with closing(connect("normal", window=None)) as link:
        with link.download_options(1, lambda: None), pytest.raises(LinkError, match="declared"):
            relay.receive_bytes(link, SHA)
        assert relay.receive_bytes(link, SHA) == DATA
        assert link.transfer.window == 1


def session_for(mode, store):
    return NodeSession(
        NodeReport(name="n", state=NodeState.READY, connect=command(mode)),
        links=relay.CommandLinks(),
        blobs=store,
        epoch=1,
        since=0,
        finish=lambda _: {},
        shared_store=False,
        relay=(relay.send_file, relay.receive_file),
        transfer_pause=0.0,
        transfer_attempts=2,
    )


@pytest.mark.parametrize("mode", ["session-retry", "session-bad"])
def test_only_safe_reads_retry_and_samples_include_failures(tmp_path, mode):
    store = LocalBlobStore(tmp_path)
    session = session_for(mode, store)
    try:
        control = "refuse" if mode == "session-bad" else "stored"
        wait_until(lambda: session._link and session._link.heartbeat.get("control") == control)
        rows = [heard.transfer for heard in session.take() if heard.transfer]
        assert [(r["retry"], r["ok"]) for r in rows] == [(0, False), (1, control == "stored")]
        assert all(r["job_id"] == "j" and r["attempt"] == 3 for r in rows)
        if control == "stored":
            assert rows[1]["bytes"] == len(DATA) and rows[1]["encoded_bytes"] == 36
            assert store.read(SHA) == DATA
        else:
            assert not store.has(SHA)
    finally:
        session.close(wait=True)


def test_control_and_cancellation_while_head_of_window_is_missing(tmp_path):
    session = session_for("session-block", LocalBlobStore(tmp_path))
    try:
        wait_until(lambda: session._link and session._link.heartbeat)
        session.do("stop_all", {"reason": "budget"})
        wait_until(lambda: session._link.heartbeat.get("control") == "stop_all")
    finally:
        session.close(wait=True)
    assert not session._thread.is_alive()
    assert not list((tmp_path / "blobs").iterdir())


def test_long_events_interleave_without_counting_as_oversized_gets():
    with closing(connect("large-event")) as link:
        assert relay.receive_bytes(link, SHA) == DATA
        assert len(link.events()[0].data["text"]) == 3 << 20


def test_reconnect_replays_one_file_and_preserves_attempt_limit(tmp_path):
    store = LocalBlobStore(tmp_path)
    session = session_for("session-disconnect", store)
    try:
        wait_until(lambda: session._link and session._link.heartbeat.get("control") == "refuse")
        rows = [heard.transfer for heard in session.take() if heard.transfer]
        assert [(r["retry"], r["ok"]) for r in rows] == [(0, False), (1, False)]
        assert not store.has(SHA)
    finally:
        session.close(wait=True)


def test_reconnect_cannot_substitute_another_event(tmp_path):
    class ChangingLink:
        def __init__(self):
            self.connections = 0

        def open(self, node, *, epoch, since):
            assert since == 0
            self.connections += 1
            return (
                connect("session-disconnect")
                if self.connections == 1
                else connect("session-good", data=b"changed")
            )

    links = ChangingLink()
    store = LocalBlobStore(tmp_path)
    session = NodeSession(
        NodeReport(name="n", state=NodeState.READY),
        links=links,
        blobs=store,
        epoch=1,
        since=0,
        finish=lambda _: {},
        shared_store=False,
        relay=(relay.send_file, relay.receive_file),
    )
    try:
        wait_until(lambda: "changed the unacknowledged transfer" in session.problem)
        assert not list((tmp_path / "blobs").iterdir())
    finally:
        session.close(wait=True)


@pytest.mark.parametrize(
    "fault",
    ["truncated", "trailing", "long", "short", "invalid", "length", "unknown", "legacy", "corrupt"],
)
def test_invalid_zlib_replies_preserve_file_and_retry(tmp_path, monkeypatch, fault):
    monkeypatch.setenv("SENDIT_GET_COMPRESSION", "auto")
    dest = tmp_path / "out"
    dest.write_bytes(b"old")
    with closing(connect("packed-" + fault)) as link:
        with pytest.raises(CorruptBlobError if fault == "corrupt" else LinkError):
            relay.receive_file(link, SHA, dest)
        assert dest.read_bytes() == b"old"
        assert not link._replies
        assert relay.receive_file(link, SHA, dest) == SHA
        assert dest.read_bytes() == DATA
        assert link.transfer.compressed_chunks == 5


def test_reject_unsolicited_encoding(monkeypatch):
    monkeypatch.setenv("SENDIT_GET_COMPRESSION", "off")
    with closing(connect("packed")) as link, pytest.raises(LinkError, match="encoding"):
        relay.receive_bytes(link, SHA)
    monkeypatch.setenv("SENDIT_GET_COMPRESSION", "maybe")
    with pytest.raises(ValueError, match="SENDIT_GET_COMPRESSION"):
        connect("normal")


def test_binary_opt_out(monkeypatch):
    monkeypatch.setenv("SENDIT_GET_FORMAT", "base64")
    with closing(connect("binary")) as link, pytest.raises(LinkError):
        relay.receive_bytes(link, SHA)
    monkeypatch.setenv("SENDIT_GET_FORMAT", "typo")
    with pytest.raises(ValueError, match="SENDIT_GET_FORMAT"):
        connect("normal")
