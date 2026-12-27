"""Regression tests for streaming transfers, heartbeat liveness, and error handling."""

from __future__ import annotations

import base64
import hashlib
import http.client
import sys
import threading
import time
from collections import deque
from typing import Any

import pytest

from sendit.adapters.agent import link as link_mod
from sendit.adapters.agent.link import CommandLink, receive_file, send_file
from sendit.adapters.http import ApiError, JsonApi
from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.providers.runpod import RunpodProvider
from sendit.adapters.secrets import MemoryVault, SealedFiles
from sendit.adapters.storage.local import CorruptBlobError, LocalBlobStore
from sendit.application.coordinator import Coordinator, Settings, Tools
from sendit.application.session import HEARTBEAT_WINDOW, NodeSession
from sendit.application.state import NodeStatus
from sendit.application.submission import Submission
from sendit.domain.jobs import Job, Plan, Software
from sendit.domain.ledger import Actor, EntryType, verify_chain
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target
from sendit.domain.wire import AgentEvent, AgentHello, Hardware
from sendit.ports.nodes import LinkError, NodeReport, NodeState, Protections

ME = Actor(name="tester")


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = start

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += seconds
            return self._now


class FakeTransferLink:
    """In-memory NodeLink that serves chunked blobs while advancing a fake clock."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        blobs: dict[str, bytes] | None = None,
        chunk_size: int = 16,
        step_seconds: float = 0.0,
        on_chunk: Any = None,
        corrupt_first: bool = False,
        fail_first_put: bool = False,
    ) -> None:
        self._clock = clock
        self._blobs = dict(blobs or {})
        self._chunk_size = chunk_size
        self._step_seconds = step_seconds
        self._on_chunk = on_chunk
        self._corrupt_first = corrupt_first
        self._fail_first_put = fail_first_put
        self._get_attempts: dict[str, int] = {}
        self._put_attempts: dict[str, int] = {}
        self.received_puts: dict[str, bytearray] = {}
        self.stored_acks: list[str] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._events: deque[AgentEvent] = deque()
        self._lock = threading.Lock()
        self.hello = AgentHello(
            protocol=1,
            version="0.1.0",
            node="n1",
            hardware=Hardware(cpus=2, memory_gb=8.0, os="linux", arch="x86_64"),
            lease_left=3600.0,
        )
        self.last_heard = clock()
        self.lost = False
        self.replaced = False
        self.lease_left = 3600.0

    def push_event(self, event: AgentEvent) -> None:
        with self._lock:
            self._events.append(event)

    def events(self) -> list[AgentEvent]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out

    def call(self, op: str, args: dict[str, Any] | None = None, timeout: float = 60.0) -> Any:
        del timeout
        args = args or {}
        self.calls.append((op, args))
        if op == "get":
            sha = args["sha256"]
            offset = args["offset"]
            if offset == 0:
                self._get_attempts[sha] = self._get_attempts.get(sha, 0) + 1
            if self._step_seconds:
                self._clock.advance(self._step_seconds)
            self.last_heard = self._clock()
            data = self._blobs[sha]
            piece = data[offset : offset + self._chunk_size]
            if self._corrupt_first and self._get_attempts[sha] == 1 and offset == 0 and piece:
                piece = bytes([piece[0] ^ 0xFF]) + piece[1:]
            last = offset + len(piece) >= len(data)
            if self._on_chunk is not None:
                self._on_chunk(offset, last)
            return {"data": base64.b64encode(piece).decode(), "last": last}
        if op == "put":
            sha = args["sha256"]
            offset = args["offset"]
            if offset == 0:
                self._put_attempts[sha] = self._put_attempts.get(sha, 0) + 1
                self.received_puts[sha] = bytearray()
            self.last_heard = self._clock()
            if self._fail_first_put and self._put_attempts[sha] == 1 and offset > 0:
                raise LinkError("transient chunk timeout")
            chunk = base64.b64decode(args["data"])
            buf = self.received_puts[sha]
            if offset == len(buf):
                buf.extend(chunk)
            else:
                buf[offset : offset + len(chunk)] = chunk
            return None
        if op == "missing":
            return [name for name in args["names"] if name not in self.received_puts]
        if op == "stored":
            self.stored_acks.append(args["sha256"])
            self.last_heard = self._clock()
            return None
        if op == "prepare":
            self.last_heard = self._clock()
            self.push_event(AgentEvent(seq=1, time=1.0, type="prepared", data={"ok": True}))
            return None
        self.last_heard = self._clock()
        return None

    def close(self) -> None:
        self.lost = True


class _OneLinkPort:
    def __init__(self, link: FakeTransferLink) -> None:
        self._link = link

    def open(self, node: NodeReport, *, epoch: int, since: int) -> FakeTransferLink:
        del node, epoch, since
        return self._link


class _FakeProvider:
    def __init__(self) -> None:
        self.fail_describe = False
        self.released: list[str] = []

    def protections(self, target: Target) -> Protections:
        del target
        return Protections(paid=False, provider_timer=False, shared_store=False)

    def offers(self, target: Target):
        del target
        return ()

    def request(self, request) -> None:
        del request

    def describe(self, names) -> dict[str, NodeReport]:
        if self.fail_describe:
            raise ApiError(503, "Runpod API temporarily unavailable")
        return {
            name: NodeReport(name=name, state=NodeState.READY, connect=("fake",))
            for name in names
            if name not in self.released
        }

    def release(self, names) -> None:
        self.released.extend(names)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        del prefix
        return []


def _wait_until(check, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for condition")


def test_slow_multi_chunk_transfer_exceeding_heartbeat_and_dead_after_stays_healthy(tmp_path):
    """A transfer lasting 100s (> 12s HEARTBEAT_WINDOW and > 45s dead_after) never kills the pod."""
    clock = FakeClock(1000.0)
    payload = b"0123456789abcdef" * 20  # 320 bytes -> 20 chunks of 16 bytes
    sha = hashlib.sha256(payload).hexdigest()
    blobs = LocalBlobStore(tmp_path / "store")
    ledger = SqliteLedger(tmp_path / "ledger.db")
    provider = _FakeProvider()

    observed_healthy: list[bool] = []
    observed_silence: list[float] = []
    keeper_box: list[Any] = []

    def on_chunk(offset: int, last: bool) -> None:
        del offset, last
        keeper = keeper_box[0]
        session = next(iter(keeper._sessions.values()))
        observed_healthy.append(session.healthy)
        observed_silence.append(session.silence)
        # Simulate coordinator watching the node mid-transfer.
        keeper._described_at = clock()
        keeper._watch_nodes(clock())

    link = FakeTransferLink(
        clock, blobs={sha: payload}, chunk_size=16, step_seconds=5.0, on_chunk=on_chunk
    )
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=_OneLinkPort(link),
        relay=(send_file, receive_file),
        provider=lambda target: provider,
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
        clock=clock,
        monotonic=clock,
    )
    doc = StudyDocument.parse(
        {"study": {"name": "big-blob", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    job = Job.create(
        key="seed-1-train",
        stage="train",
        task="train",
        entrypoint="m:f",
        seed=1,
        software=Software(code="0" * 64, environment="0" * 64),
    )
    coordinator = Coordinator(tools, Settings(owner="t", dead_after=45.0), epoch=1)
    try:
        run_id = coordinator.submit(
            Submission(
                request_id="req-slow",
                document=doc,
                target=Target.parse({"backend": "local"}),
                mode=Mode.EXPLORE,
                plan=Plan(jobs=(job,)),
                actor=ME,
            )
        )
        keeper = coordinator._keepers[run_id]
        keeper_box.append(keeper)
        _wait_until(
            lambda: (
                coordinator.tick(),
                any(n.status is NodeStatus.READY for n in keeper.run.nodes.values()),
            )[1]
        )

        # Trigger a 20-chunk x 5s = 100s download (far past 12s HEARTBEAT_WINDOW and 45s dead_after).
        start_time = clock()
        link.push_event(
            AgentEvent(seq=2, time=2.0, type="blob_ready", data={"sha256": sha, "size": len(payload)})
        )
        _wait_until(lambda: sha in link.stored_acks)

        assert clock() - start_time >= 100.0
        assert len(observed_healthy) == 20
        assert all(observed_healthy), observed_healthy
        assert max(observed_silence) < HEARTBEAT_WINDOW
        assert blobs.read(sha) == payload
        assert not list(ledger.entries(types=[EntryType.NODE_LOST]))
        assert all(n.status is NodeStatus.READY for n in keeper.run.nodes.values())
        assert not list((tmp_path / "store/blobs").glob(".recv-*"))
        verify_chain(ledger.entries())
    finally:
        coordinator.close()


def test_truly_stalled_node_still_triggers_dead_node_detection(tmp_path):
    """Advancing the clock without any link reply still marks a silent node as lost."""
    clock = FakeClock(2000.0)
    blobs = LocalBlobStore(tmp_path / "store")
    ledger = SqliteLedger(tmp_path / "ledger.db")
    provider = _FakeProvider()
    link = FakeTransferLink(clock)
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=_OneLinkPort(link),
        relay=(send_file, receive_file),
        provider=lambda target: provider,
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
        clock=clock,
        monotonic=clock,
    )
    doc = StudyDocument.parse(
        {"study": {"name": "stall", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    job = Job.create(
        key="seed-1-train",
        stage="train",
        task="train",
        entrypoint="m:f",
        seed=1,
        software=Software(code="0" * 64, environment="0" * 64),
    )
    coordinator = Coordinator(tools, Settings(owner="t", dead_after=45.0), epoch=1)
    try:
        run_id = coordinator.submit(
            Submission(
                request_id="req-stall",
                document=doc,
                target=Target.parse({"backend": "local"}),
                mode=Mode.EXPLORE,
                plan=Plan(jobs=(job,)),
                actor=ME,
            )
        )
        keeper = coordinator._keepers[run_id]
        _wait_until(
            lambda: (
                coordinator.tick(),
                any(n.status is NodeStatus.READY for n in keeper.run.nodes.values()),
            )[1]
        )
        session = next(iter(keeper._sessions.values()))
        # Freeze link.last_heard and advance clock past HEARTBEAT_WINDOW and dead_after.
        clock.advance(HEARTBEAT_WINDOW + 1.0)
        assert not session.healthy
        clock.advance(40.0)
        keeper._described_at = clock()
        keeper._watch_nodes(clock())
        lost = list(ledger.entries(types=[EntryType.NODE_LOST]))
        assert len(lost) == 1
        assert "no answer" in lost[0].data["reason"]
    finally:
        coordinator.close()


def test_corrupted_transfer_cleans_up_temp_files_and_retries_cleanly(tmp_path):
    clock = FakeClock(3000.0)
    payload = b"checkpoint-bytes-" * 100
    sha = hashlib.sha256(payload).hexdigest()
    blobs = LocalBlobStore(tmp_path / "store")
    link = FakeTransferLink(clock, blobs={sha: payload}, chunk_size=64, corrupt_first=True)
    report = NodeReport(name="n1", state=NodeState.READY, connect=("fake",))
    session = NodeSession(
        report,
        links=_OneLinkPort(link),
        blobs=blobs,
        epoch=1,
        since=0,
        finish=lambda event: {},
        shared_store=False,
        relay=(send_file, receive_file),
        clock=clock,
        transfer_attempts=3,
        transfer_pause=0.01,
    )
    try:
        _wait_until(lambda: session.hello is not None)
        link.push_event(
            AgentEvent(seq=1, time=1.0, type="blob_ready", data={"sha256": sha, "size": len(payload)})
        )
        _wait_until(lambda: sha in link.stored_acks)
        assert link._get_attempts[sha] == 2
        assert blobs.read(sha) == payload
        # Zero leftover partial download files.
        assert not list((tmp_path / "store/blobs").glob(".recv-*"))
        assert not list((tmp_path / "store/blobs").glob(".tmp-*"))
    finally:
        session.close(wait=True)


def test_transfer_out_streams_retries_and_cleans_up_temp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(link_mod, "PIECE", 32)
    clock = FakeClock(4000.0)
    payload = b"dataset-payload-" * 10
    blobs = LocalBlobStore(tmp_path / "store")
    ref = blobs.put_bytes(payload)
    link = FakeTransferLink(clock, fail_first_put=True)
    report = NodeReport(name="n1", state=NodeState.READY, connect=("fake",))
    session = NodeSession(
        report,
        links=_OneLinkPort(link),
        blobs=blobs,
        epoch=1,
        since=0,
        finish=lambda event: {},
        shared_store=False,
        relay=(send_file, receive_file),
        clock=clock,
        transfer_attempts=3,
        transfer_pause=0.01,
    )
    try:
        _wait_until(lambda: session.hello is not None)
        session.do("run", {"job_id": "j1"}, needs=(ref.sha256,))
        _wait_until(lambda: any(op == "run" for op, _ in link.calls))
        assert link._put_attempts[ref.sha256] == 2
        assert bytes(link.received_puts[ref.sha256]) == payload
        assert not list((tmp_path / "store/blobs").glob(".send-*"))
    finally:
        session.close(wait=True)


@pytest.mark.parametrize(
    ("reply", "match"),
    [
        ("not-a-dict", "malformed get reply"),
        ({"data": "abc", "last": "yes"}, "malformed get reply"),
        ({"data": "!!!not-base64!!!", "last": True}, "invalid base64"),
        ({"data": "", "last": False}, "stalled"),
    ],
)
def test_receive_file_rejects_malformed_or_stalled_chunks(tmp_path, reply, match):
    class _BadLink:
        def call(self, op, args=None, timeout=60.0):
            del op, args, timeout
            return reply

    dest = tmp_path / "out.bin"
    with pytest.raises(LinkError, match=match):
        receive_file(_BadLink(), "a" * 64, dest)  # type: ignore[arg-type]


def test_receive_file_detects_hash_mismatch(tmp_path):
    class _WrongHashLink:
        def call(self, op, args=None, timeout=60.0):
            del op, args, timeout
            return {"data": base64.b64encode(b"tampered").decode(), "last": True}

    dest = tmp_path / "out.bin"
    with pytest.raises(CorruptBlobError, match="corrupted"):
        receive_file(_WrongHashLink(), "a" * 64, dest)  # type: ignore[arg-type]


def test_command_link_surfaces_invalid_json_instead_of_swallowing():
    # Child emits a non-JSON banner line (like a noisy remote .bashrc) and exits.
    cmd = (sys.executable, "-c", "import sys; print('welcome banner', flush=True)")
    with pytest.raises(LinkError, match="invalid JSON from agent.*welcome banner"):
        CommandLink(cmd, epoch=1, since=0)

    # CommandLink.call() rejects non-finite floats cleanly before writing to the wire.
    script = (
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "hello = {'protocol': 1, 'version': '0.1.0', 'node': 'n', 'hardware': {'cpus': 1, 'memory_gb': 1.0, 'os': 'linux', 'arch': 'x'}, 'lease_left': 60.0}\n"
        "print(json.dumps({'reply': req['id'], 'ok': True, 'value': hello}), flush=True)\n"
        "sys.stdin.readline()\n"
    )
    link = CommandLink((sys.executable, "-c", script), epoch=1, since=0)
    try:
        with pytest.raises(LinkError, match="cannot encode"):
            link.call("run", {"x": float("nan")})
    finally:
        link.close()


def test_http_and_runpod_error_handling(tmp_path, monkeypatch):
    # 1) JsonApi extracts nested error.message and retries HTTP 408 / IncompleteRead.
    api = JsonApi("https://api.example.com", {"Authorization": "Bearer secret"}, patience=0.001)
    attempts = {"n": 0}

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self) -> bytes:
            return self._body

    def fake_open(req, timeout=60):
        del req, timeout
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise http.client.IncompleteRead(b"partial")
        return _FakeResp(b'{"ok": true}')

    monkeypatch.setattr(api._opener, "open", fake_open)
    assert api.call("GET", "/health") == {"ok": True}
    assert attempts["n"] == 2

    # Non-finite payload is refused before sending over HTTP.
    with pytest.raises(ValueError, match="Out of range float"):
        api.call("POST", "/pods", {"x": float("nan")})

    # 2) RunpodProvider handles vanished 404 pod, partial SSH info, bad /pods shape, and NaN cost.
    provider = RunpodProvider("test-key", tmp_path / "rp", endpoint="https://api.runpod.io/v2")
    monkeypatch.setattr(provider._api, "call", lambda *a, **k: None)
    with pytest.raises(ApiError, match="unexpected /pods response"):
        provider._pods()

    pod_running = {"id": "p1", "name": "sendit-t-1", "status": "RUNNING", "cost": float("nan")}

    def fake_call_404(method, path, *args, **kwargs):
        del method, args, kwargs
        if path == "/pods/p1":
            raise ApiError(404, "not found")
        return

    monkeypatch.setattr(provider._api, "call", fake_call_404)
    gone = provider._describe(pod_running)
    assert gone.state is NodeState.GONE and gone.hourly_usd is None

    monkeypatch.setattr(
        provider._api, "call", lambda *a, **k: {"ssh": {"direct": {"host": "1.2.3.4"}}}
    )
    waiting = provider._describe(pod_running)
    assert waiting.state is NodeState.PENDING and "SSH address" in waiting.detail


def test_provider_outage_persists_across_steps_preventing_false_node_loss(tmp_path):
    clock = FakeClock(5000.0)
    blobs = LocalBlobStore(tmp_path / "store")
    ledger = SqliteLedger(tmp_path / "ledger.db")
    provider = _FakeProvider()
    link = FakeTransferLink(clock)
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=_OneLinkPort(link),
        relay=(send_file, receive_file),
        provider=lambda target: provider,
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
        clock=clock,
        monotonic=clock,
    )
    doc = StudyDocument.parse(
        {"study": {"name": "outage", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    job = Job.create(
        key="seed-1-train",
        stage="train",
        task="train",
        entrypoint="m:f",
        seed=1,
        software=Software(code="0" * 64, environment="0" * 64),
    )
    coordinator = Coordinator(tools, Settings(owner="t", dead_after=10.0), epoch=1)
    try:
        run_id = coordinator.submit(
            Submission(
                request_id="req-outage",
                document=doc,
                target=Target.parse({"backend": "local"}),
                mode=Mode.EXPLORE,
                plan=Plan(jobs=(job,)),
                actor=ME,
            )
        )
        keeper = coordinator._keepers[run_id]
        _wait_until(
            lambda: (
                coordinator.tick(),
                any(n.status is NodeStatus.READY for n in keeper.run.nodes.values()),
            )[1]
        )
        # Simulate provider API outage while link silence exceeds dead_after.
        provider.fail_describe = True
        clock.advance(1.0)
        keeper._check_provider(clock())
        _wait_until(lambda: keeper._describing is None or keeper._describing.done())
        keeper._check_provider(clock())
        assert "cannot reach the provider" in keeper.note

        # Even on subsequent steps, provider_error must persist and prevent false NODE_LOST.
        clock.advance(15.0)
        keeper._described_at = clock()
        keeper.step()
        assert "cannot reach the provider" in keeper.note
        assert not list(ledger.entries(types=[EntryType.NODE_LOST]))
    finally:
        coordinator.close()


def test_disconnect_mid_transfer_cleans_up_and_resumes_on_reconnect(tmp_path):
    """Dropping the link mid-chunk cleans temp files, preserves cursor, and completes on reconnect."""
    clock = FakeClock(6000.0)
    already = b"already-stored-blob"
    big = b"large-artifact-chunk-" * 40
    blobs = LocalBlobStore(tmp_path / "store")
    already_ref = blobs.put_bytes(already)
    big_sha = hashlib.sha256(big).hexdigest()

    class _DroppingLink(FakeTransferLink):
        def call(self, op: str, args=None, timeout: float = 60.0):
            if op == "get" and (args or {}).get("offset", 0) > 0:
                self.lost = True
                raise LinkError("the link closed mid-transfer")
            return super().call(op, args, timeout)

    first = _DroppingLink(clock, blobs={big_sha: big}, chunk_size=32)
    second = FakeTransferLink(clock, blobs={big_sha: big}, chunk_size=32)
    opens = {"count": 0}

    class _TwoLinks:
        def open(self, node, *, epoch, since):
            del node, epoch
            opens["count"] += 1
            link = first if opens["count"] == 1 else second
            # Replay pending blob_ready events from cursor (mirroring sendit-agent).
            if since < 1:
                link.push_event(
                    AgentEvent(
                        seq=1,
                        time=1.0,
                        type="blob_ready",
                        data={"sha256": already_ref.sha256, "size": len(already)},
                    )
                )
            if since < 2:
                link.push_event(
                    AgentEvent(
                        seq=2,
                        time=2.0,
                        type="blob_ready",
                        data={"sha256": big_sha, "size": len(big)},
                    )
                )
            return link

    report = NodeReport(name="n1", state=NodeState.READY, connect=("fake",))
    session = NodeSession(
        report,
        links=_TwoLinks(),  # type: ignore[arg-type]
        blobs=blobs,
        epoch=1,
        since=0,
        finish=lambda event: {},
        shared_store=False,
        relay=(send_file, receive_file),
        clock=clock,
        transfer_attempts=3,
        transfer_pause=0.01,
    )
    try:
        _wait_until(lambda: big_sha in second.stored_acks, timeout=10.0)
        assert opens["count"] == 2
        # Already-stored blob was acknowledged on the first link and never re-downloaded.
        assert already_ref.sha256 in first.stored_acks
        assert not any(
            op == "get" and args["sha256"] == already_ref.sha256 for op, args in first.calls
        )
        assert blobs.read(big_sha) == big
        assert not list((tmp_path / "store/blobs").glob(".recv-*"))
    finally:
        session.close(wait=True)


def test_smoke_max_usd_shortens_lease_and_caps_practice_timeouts(tmp_path):
    from sendit.adapters.cli.smoke import plan_smoke
    from sendit.adapters.client import Study
    from sendit.domain.study import (
        Arm,
        CodeSpec,
        Evaluator,
        Matrix,
        OutputSpec,
        Practice,
        Stage,
        StudyDocument,
        StudyHeader,
    )
    from sendit.domain.target import Lease, NodeSpec, Target

    doc = StudyDocument(
        study=StudyHeader(name="00001_smoke", entrypoint="pkg.mod:run"),
        code=CodeSpec(root="src", include=("pkg",)),
        practice=Practice(seeds=(1,)),
        matrix=Matrix(seeds=(0,)),
        stages=(
            Stage(
                name="train",
                timeout=3600,
                outputs=(OutputSpec(name="predictions", path="predictions.json"),),
            ),
        ),
        evaluator=Evaluator(entrypoint="pkg.score:score", timeout=1800),
        arms=(Arm(name="a"), Arm(name="b"), Arm(name="c")),
    )
    target = Target(
        backend="runpod",
        total_gpus=6,
        shapes=("1x6", "2x3", "6x1"),
        node=NodeSpec(gpu="A100"),
        lease=Lease(length=10800, max_budget_usd=50.0, max_hourly_usd_per_gpu=2.50),
    )

    seen: dict[str, Any] = {}

    class _FakeClient:
        def plan(self, study, tgt, selection, *, max_usd=None, purpose="explore"):
            seen["study"] = study
            seen["target"] = tgt
            seen["max_usd"] = max_usd
            seen["purpose"] = purpose
            return {"ok": True}

    plan_smoke(_FakeClient(), Study(tmp_path / "study.toml", tmp_path, doc), target, max_usd=1.0)  # type: ignore[arg-type]
    # $1.00 at $2.50/h = 1440s (24m), not 3h; smokes 1 primary arm so each stage gets ~9m (540s).
    assert seen["target"].lease.max_budget_usd == 1.0
    assert seen["target"].lease.length == 1440
    assert seen["study"].document.stages[0].timeout == 540
    assert seen["study"].document.evaluator.timeout == 540

    # Too-small budget raises an actionable error instead of failing later in coordinator.
    with pytest.raises(ValueError, match="cannot afford 1 minute"):
        plan_smoke(_FakeClient(), Study(tmp_path / "study.toml", tmp_path, doc), target, max_usd=0.01)  # type: ignore[arg-type]


def test_smoke_section_overrides_practice_without_bumping_version(tmp_path):
    from sendit.adapters.cli.smoke import plan_smoke
    from sendit.adapters.client import Study
    from sendit.application.versions import _settings_payload
    from sendit.domain.study import (
        CodeSpec,
        Matrix,
        Practice,
        Stage,
        StudyDocument,
        StudyHeader,
    )
    from sendit.domain.target import Target

    base = StudyDocument(
        study=StudyHeader(name="00001_smoke_cfg", entrypoint="pkg.mod:run"),
        code=CodeSpec(root="src", include=("pkg",)),
        params={"d_model": 512, "steps": 2000},
        practice=Practice(seeds=(1,), params={"d_model": 64, "steps": 5}),
        smoke=Practice(seeds=(2,), params={"steps": 40}),
        matrix=Matrix(seeds=(10, 11)),
        stages=(Stage(name="train", timeout=600),),
    )
    seen: dict[str, Any] = {}

    class _FakeClient:
        def plan(self, study, tgt, selection, *, max_usd=None, purpose="explore"):
            seen["study"] = study
            seen["selection"] = selection
            return {"ok": True}

    plan_smoke(_FakeClient(), Study(tmp_path / "study.toml", tmp_path, base), Target(backend="local"), None)  # type: ignore[arg-type]
    # [smoke] takes precedence over [practice], preserving real d_model=512 while setting steps=40.
    assert seen["selection"].seeds == (2,)
    assert seen["study"].document.practice.params == {"steps": 40}

    # Editing [smoke] must never alter scientific settings fingerprint.
    tweaked = base.model_copy(update={"smoke": Practice(seeds=(3,), params={"steps": 80})})
    assert _settings_payload(base) == _settings_payload(tweaked)



