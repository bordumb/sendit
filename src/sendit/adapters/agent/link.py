"""A conversation with an agent over any command that carries a byte stream.

Locally the command is `sendit-agent connect`. Elsewhere it is the same thing behind
`ssh`, `flyctl` or `kubectl`.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from ...domain.primitives import tuples
from ...domain.wire import PROTOCOL, AgentEvent, AgentHello
from ...ports.nodes import LinkError, NodeLink, NodeReport, StaleCoordinatorError
from ..storage.local import CorruptBlobError

_START_SECONDS = 45.0
PIECE = 1024 * 1024


class CommandLink:
    """One open conversation."""

    def __init__(
        self,
        command: tuple[str, ...],
        *,
        epoch: int,
        since: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start the command and say hello."""
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self._clock = clock
        self._write = threading.Lock()
        self._state = threading.Condition()
        self._replies: dict[int, dict[str, Any]] = {}
        self._events: deque[AgentEvent] = deque()
        self._next = 0
        self._ended = False
        self.replaced = False
        self._errors: deque[bytes] = deque(maxlen=20)
        self.last_heard = self._clock()
        self.lease_left = 0.0
        self.heartbeat: dict[str, Any] = {}
        threading.Thread(target=self._listen, args=(self._process.stdout,), daemon=True).start()
        threading.Thread(target=self._collect, args=(self._process.stderr,), daemon=True).start()
        try:
            answer = self.call("hello", {"epoch": epoch, "since": since}, timeout=_START_SECONDS)
            self.hello = AgentHello.model_validate(tuples(answer))
        except BaseException:
            self.close()
            raise
        if self.hello.protocol != PROTOCOL:
            self.close()
            raise LinkError(f"agent speaks protocol {self.hello.protocol}, not {PROTOCOL}")
        self.lease_left = self.hello.lease_left

    @property
    def lost(self) -> bool:
        """Whether the connection has ended."""
        return self._ended

    def _collect(self, stream: IO[bytes]) -> None:
        with stream:
            for line in stream:
                self._errors.append(line)

    def _listen(self, stream: IO[bytes]) -> None:
        with stream:
            try:
                for line in stream:
                    try:
                        message = json.loads(line)
                    except ValueError as exc:
                        preview = line.decode(errors="replace").strip()[:200]
                        self._errors.append(
                            f"invalid JSON from agent ({exc}): {preview}\n".encode()
                        )
                        break
                    if not isinstance(message, dict):
                        self._errors.append(
                            f"unexpected agent message type {type(message).__name__}\n".encode()
                        )
                        break
                    try:
                        self._receive(message)
                    except (ValueError, KeyError, TypeError) as exc:
                        self._errors.append(f"malformed agent message: {exc}\n".encode())
                        break
            except OSError as exc:
                self._errors.append(f"stream read failed: {exc}\n".encode())
        with self._state:
            self._ended = True
            self._state.notify_all()

    def _receive(self, message: dict[str, Any]) -> None:
        with self._state:
            self.last_heard = self._clock()
            if "reply" in message:
                self._replies[message["reply"]] = message
            elif "seq" in message:
                self._events.append(AgentEvent.model_validate(message))
            elif "replaced" in message:
                self.replaced = True
            elif "heartbeat" in message:
                self.lease_left = message["lease_left"]
                self.heartbeat = dict(message)
            self._state.notify_all()

    def call(self, op: str, args: dict[str, Any] | None = None, timeout: float = 60.0) -> Any:
        """Send an order and wait for the agent to accept it."""
        with self._write:
            self._next += 1
            number = self._next
            try:
                payload = json.dumps({"id": number, "op": op, "args": args or {}}, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise LinkError(f"cannot encode {op} request: {exc}") from exc
            line = payload.encode() + b"\n"
            try:
                if self._process.stdin is None:
                    raise LinkError("the link has no input")
                self._process.stdin.write(line)
                self._process.stdin.flush()
            except OSError as exc:
                raise LinkError(self._why("the link closed")) from exc
        with self._state:
            arrived = self._state.wait_for(
                lambda: number in self._replies or self._ended, timeout=timeout
            )
            reply = self._replies.pop(number, None)
        if reply is None:
            raise LinkError(self._why("the link closed" if arrived else f"no answer to {op}"))
        if not reply["ok"]:
            error = str(reply["error"])
            raise (StaleCoordinatorError if "stale_epoch" in error else LinkError)(error)
        return reply.get("value")

    def _why(self, summary: str) -> str:
        detail = b"".join(self._errors).decode(errors="replace").strip()
        return f"{summary}: {detail}" if detail else summary

    def events(self) -> list[AgentEvent]:
        """Take the events that arrived since the last call."""
        with self._state:
            found = list(self._events)
            self._events.clear()
        return found

    def close(self) -> None:
        """Hang up. The agent carries on."""
        self._ended = True
        self._process.kill()
        self._process.wait()
        # The two reader threads close their own streams once they reach the end.
        if self._process.stdin is not None:
            with contextlib.suppress(OSError):
                self._process.stdin.close()


class CommandLinks:
    """Opens a link with the command each provider reports."""

    def open(self, node: NodeReport, *, epoch: int, since: int) -> NodeLink:
        """Connect to one machine."""
        if not node.connect:
            raise LinkError(f"{node.name} has no way to connect yet")
        return CommandLink(node.connect, epoch=epoch, since=since)


def _decode_chunk(answer: Any, sha256: str, offset: int) -> tuple[bytes, bool]:
    if not isinstance(answer, dict) or not isinstance(answer.get("data"), str):
        raise LinkError(f"malformed get reply for {sha256[:12]} at offset {offset}")
    last = answer.get("last")
    if not isinstance(last, bool):
        raise LinkError(f"malformed get reply for {sha256[:12]} at offset {offset}")
    try:
        part = base64.b64decode(answer["data"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise LinkError(f"invalid base64 for {sha256[:12]} at offset {offset}: {exc}") from exc
    if not part and not last:
        raise LinkError(f"transfer of {sha256[:12]} stalled at offset {offset}")
    return part, last


def send_file(link: NodeLink, sha256: str, source: Path) -> None:
    """Stream a file through the link in fixed-size chunks without buffering it in RAM."""
    offset = 0
    with source.open("rb") as handle:
        piece = handle.read(PIECE)
        while True:
            nxt = handle.read(PIECE) if piece else b""
            last = not nxt
            text = base64.b64encode(piece).decode()
            link.call("put", {"sha256": sha256, "offset": offset, "data": text, "last": last})
            offset += len(piece)
            if last:
                return
            piece = nxt


def receive_file(link: NodeLink, sha256: str, destination: Path) -> str:
    """Stream a file from the link directly to disk and verify its SHA-256."""
    digest = hashlib.sha256()
    offset = 0
    with destination.open("wb") as output:
        while True:
            answer = link.call("get", {"sha256": sha256, "offset": offset})
            part, last = _decode_chunk(answer, sha256, offset)
            if part:
                output.write(part)
                digest.update(part)
                offset += len(part)
            if last:
                output.flush()
                break
    actual = digest.hexdigest()
    if actual != sha256:
        raise CorruptBlobError(
            f"transfer of {sha256[:12]} corrupted: got {actual[:12]}, expected {sha256[:12]}"
        )
    return actual


def send_bytes(link: NodeLink, sha256: str, data: bytes) -> None:
    """Send a file through the link, for stores that have no download links."""
    offset = 0
    while True:
        piece = data[offset : offset + PIECE]
        last = offset + len(piece) >= len(data)
        text = base64.b64encode(piece).decode()
        link.call("put", {"sha256": sha256, "offset": offset, "data": text, "last": last})
        offset += len(piece)
        if last:
            return


def receive_bytes(link: NodeLink, sha256: str) -> bytes:
    """Fetch a file through the link, for stores that have no upload links."""
    parts: list[bytes] = []
    digest = hashlib.sha256()
    offset = 0
    while True:
        answer = link.call("get", {"sha256": sha256, "offset": offset})
        part, last = _decode_chunk(answer, sha256, offset)
        if part:
            parts.append(part)
            digest.update(part)
            offset += len(part)
        if last:
            actual = digest.hexdigest()
            if actual != sha256:
                raise CorruptBlobError(
                    f"transfer of {sha256[:12]} corrupted: got {actual[:12]}, expected {sha256[:12]}"
                )
            return b"".join(parts)
