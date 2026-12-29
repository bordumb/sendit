"""A conversation with an agent over any command that carries a byte stream.

Locally the command is `sendit-agent connect`. Elsewhere it is the same thing behind
`ssh`, `flyctl` or `kubectl`.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import io
import json
import os
import subprocess
import tempfile
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from ...domain.primitives import tuples
from ...domain.wire import PROTOCOL, AgentEvent, AgentHello
from ...ports.nodes import LinkError, NodeLink, NodeReport, StaleCoordinatorError
from ..storage.local import CorruptBlobError

_START_SECONDS = 45.0
PIECE = 1024 * 1024
_GET_TIMEOUT = 60.0
_MAX_GET_FRAME = 2 * PIECE  # 1 MiB of raw data after base64 decoding, plus framing.


@dataclass
class Transfer:
    """The payload processed in a single relay attempt, excluding JSON framing."""

    window: int = 1
    raw: int = 0
    encoded: int = 0
    compressed_chunks: int = 0
    binary_chunks: int = 0


@dataclass(frozen=True)
class _Layout:
    size: int
    chunk_size: int

    def check(self, answer: dict[str, Any], sha256: str, offset: int, part: bytes) -> None:
        length = min(self.chunk_size, self.size - offset)
        integers = {
            "ranges": 1,
            "size": self.size,
            "chunk_size": self.chunk_size,
            "length": length,
            "offset": offset,
        }
        if (
            any(type(answer.get(k)) is not int or answer[k] != v for k, v in integers.items())
            or answer.get("sha256") != sha256
            or len(part) != length
            or answer["last"] != (offset + length == self.size)
        ):
            raise LinkError(f"invalid range for {sha256[:12]} at offset {offset}")


class _ThreadState(threading.local):
    """Keep concurrent callers' counters and control hooks separate."""

    def __init__(self) -> None:
        self.transfer = Transfer()
        self.expected: int | None = None
        self.service: Callable[[], None] | None = None


class CommandLink:
    """One open conversation."""

    def __init__(
        self,
        command: tuple[str, ...],
        *,
        epoch: int,
        since: int,
        clock: Callable[[], float] = time.monotonic,
        get_window: int | None = None,
    ) -> None:
        """Start the command and say hello."""
        window = str(get_window) if get_window is not None else os.getenv("SENDIT_GET_WINDOW", "2")
        if window not in {"1", "2", "4", "8"}:
            raise ValueError("SENDIT_GET_WINDOW must be 1, 2, 4 or 8")
        self._window = int(window)
        compression = os.getenv("SENDIT_GET_COMPRESSION", "auto")
        if compression not in {"off", "auto"}:
            raise ValueError("SENDIT_GET_COMPRESSION must be auto or off")
        self._compress = compression == "auto"
        framing = os.getenv("SENDIT_GET_FORMAT", "auto")
        if framing not in {"base64", "auto"}:
            raise ValueError("SENDIT_GET_FORMAT must be auto or base64")
        self._binary = framing == "auto"
        self._binary_requests: set[int] = set()
        # One file owns the connection's GET credits. Control calls never need these.
        self._download = threading.Lock()
        self._local = _ThreadState()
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
        self._replies: dict[int, dict[str, Any] | None] = {}
        # Unanswered reads still count against this connection's window on retry.
        self._late: set[int] = set()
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
    def transfer(self) -> Transfer:
        """Payload counters for this caller's last transfer."""
        return self._local.transfer

    def start_transfer(self) -> None:
        """Start a new set of counters, including when retrying from offset zero."""
        self._local.transfer = Transfer()

    @contextlib.contextmanager
    def download_options(self, size: int, service: Callable[[], None]) -> Generator[None]:
        """Bind a declared size and allow urgent orders while waiting for GETs."""
        self._local.expected = size
        self._local.service = service
        try:
            yield
        finally:
            self._local.expected = None
            self._local.service = None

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
                while line := stream.readline(_MAX_GET_FRAME + 1):
                    if len(line) > _MAX_GET_FRAME:
                        # Protocol 1 events (including arbitrarily long log lines)
                        # are interleaved with replies. Rust serializes their keys
                        # in sorted order, starting with "attempt".
                        event = line.lstrip().startswith(
                            (b'{"attempt"', b'{"seq"', b'{"heartbeat"')
                        )
                        if (self._download.locked() or self._late) and not event:
                            self._errors.append(b"oversized get frame\n")
                            break
                        if not line.endswith(b"\n"):
                            line += stream.readline()
                    if not line.endswith(b"\n"):
                        self._errors.append(b"incomplete agent frame\n")
                        break
                    try:
                        message = json.loads(line)
                    except (ValueError, RecursionError) as exc:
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
                        if self._binary and "reply" in message:
                            self._read_body(stream, message)
                        self._receive(message)
                    except (ValueError, KeyError, TypeError) as exc:
                        self._errors.append(f"malformed agent message: {exc}\n".encode())
                        break
            except OSError as exc:
                self._errors.append(f"stream read failed: {exc}\n".encode())
        with self._state:
            self._ended = True
            self._state.notify_all()

    def _read_body(self, stream: IO[bytes], message: dict[str, Any]) -> None:
        """Consume exactly one negotiated GET body, including for abandoned requests."""
        number = message["reply"]
        if type(number) is not int:
            raise ValueError("invalid reply id")
        with self._state:
            offered = number in self._binary_requests
            self._binary_requests.discard(number)
        value = message.get("value")
        if not isinstance(value, dict) or "binary_bytes" not in value:
            return
        count = value["binary_bytes"]
        if (
            not offered
            or message.get("ok") is not True
            or "data" in value
            or type(value.get("ranges")) is not int
            or value["ranges"] != 1
            or type(count) is not int
            or not 0 < count <= PIECE
        ):
            raise ValueError("invalid binary get header")
        body = stream.read(count)
        if len(body) != count:
            raise ValueError("truncated binary get body")
        value["data"] = body

    def _receive(self, message: dict[str, Any]) -> None:
        with self._state:
            self.last_heard = self._clock()
            if "reply" in message:
                number = message["reply"]
                if type(number) is not int:
                    raise ValueError("invalid reply id")
                if number not in self._replies:
                    self._late.discard(number)
                    return  # A late reply must never become another attempt's data.
                if self._replies[number] is not None:
                    raise ValueError("duplicate reply id")
                self._replies[number] = message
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
        if op == "get":
            with self._download:
                return self._answer(op, self._request(op, args), timeout)
        return self._answer(op, self._request(op, args), timeout)

    def _check_open(self) -> None:
        if self.replaced:
            raise StaleCoordinatorError("a newer coordinator took over")
        if self._ended:
            raise LinkError(self._why("the link closed"))

    def _request(self, op: str, args: dict[str, Any] | None) -> int:
        with self._write:
            self._next += 1
            number = self._next
            try:
                payload = json.dumps({"id": number, "op": op, "args": args or {}}, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise LinkError(f"cannot encode {op} request: {exc}") from exc
            line = payload.encode() + b"\n"
            if self._process.stdin is None:
                raise LinkError("the link has no input")
            with self._state:
                if op == "get" and len(self._late) >= self._window:
                    self._ended = True  # No credit remains. Restart on a fresh connection.
                    self._state.notify_all()
                self._check_open()
                self._replies[number] = None
                if op == "get" and args and args.get("binary") is True and self._binary:
                    self._binary_requests.add(number)
            try:
                self._process.stdin.write(line)
                self._process.stdin.flush()
            except (OSError, ValueError) as exc:
                with self._state:
                    self._replies.pop(number, None)
                    self._binary_requests.discard(number)
                raise LinkError(self._why("the link closed")) from exc
            return number

    def _answer(self, op: str, number: int, timeout: float) -> Any:
        service = self._local.service if op == "get" else None
        deadline = time.monotonic() + timeout
        try:
            while True:
                if service:
                    service()
                with self._state:
                    remaining = deadline - time.monotonic()
                    arrived = self._state.wait_for(
                        lambda: self._replies[number] is not None or self._ended or self.replaced,
                        timeout=min(remaining, 0.05) if service else remaining,
                    )
                    if arrived or time.monotonic() >= deadline:
                        reply = self._replies[number]
                        if self.replaced or (arrived and reply is None):
                            self._check_open()
                        break
        finally:
            with self._state:
                if self._replies.pop(number, None) is None and op == "get":
                    self._late.add(number)
        if reply is None:
            raise LinkError(self._why(f"no answer to {op}"))
        if type(reply.get("ok")) is not bool:
            raise LinkError(f"malformed {op} reply")
        if not reply["ok"]:
            error = str(reply.get("error", "agent refused request"))
            raise (StaleCoordinatorError if "stale_epoch" in error else LinkError)(error)
        return reply.get("value")

    def download(self, sha256: str, write: Callable[[bytes], Any]) -> None:
        """Negotiate on the first ordinary get, then consume replies in offset order."""
        with self._download:
            self.start_transfer()
            first = {"sha256": sha256, "offset": 0, "ranges": 1}
            if self._binary:
                first["binary"] = True
            if self._compress:
                first["accept_encoding"] = "zlib"
            answer = self._answer("get", self._request("get", first), _GET_TIMEOUT)
            part, last = _decode_chunk(answer, sha256, 0, self._compress)
            layout = None
            if "ranges" in answer:
                size, chunk = answer.get("size"), answer.get("chunk_size")
                if (
                    type(size) is not int
                    or not 0 <= size < 2**63
                    or type(chunk) is not int
                    or not 0 < chunk <= PIECE
                ):
                    raise LinkError("invalid blob layout")
                if self._local.expected is not None and size != self._local.expected:
                    raise LinkError("agent changed the declared blob size")
                layout = _Layout(size, chunk)
                layout.check(answer, sha256, 0, part)
                self.transfer.window = min(
                    self._window - len(self._late), max(1, (size - 1) // chunk)
                )
            self._append(answer, part, write)
            del answer, part
            if not last:
                self._remaining(sha256, layout, write)
            self._check_open()
            if self._local.expected is not None and self.transfer.raw != self._local.expected:
                raise LinkError("wrong blob length")

    def _append(self, answer: dict[str, Any], part: bytes, write: Callable[[bytes], Any]) -> None:
        self.transfer.raw += len(part)
        self.transfer.encoded += len(answer["data"])
        self.transfer.binary_chunks += int(isinstance(answer["data"], bytes))
        self.transfer.compressed_chunks += int("encoding" in answer)
        if self._local.expected is not None and self.transfer.raw > self._local.expected:
            raise LinkError("blob longer than declared")
        write(part)

    def _remaining(
        self, sha256: str, layout: _Layout | None, write: Callable[[bytes], Any]
    ) -> None:
        pending: deque[tuple[int, float]] = deque()
        following = self.transfer.raw
        try:
            while True:
                while len(pending) < self.transfer.window:
                    args: dict[str, Any] = {"sha256": sha256, "offset": following}
                    if layout:
                        if following == layout.size:
                            break
                        length = min(layout.chunk_size, layout.size - following)
                        args.update(ranges=1, size=layout.size, length=length)
                        if self._binary:
                            args["binary"] = True
                        if self._compress:
                            args["accept_encoding"] = "zlib"
                        following += length
                    number = self._request("get", args)
                    pending.append((number, time.monotonic() + _GET_TIMEOUT))
                number, deadline = pending.popleft()
                answer = self._answer("get", number, deadline - time.monotonic())
                offset = self.transfer.raw
                part, last = _decode_chunk(
                    answer, sha256, offset, self._compress and layout is not None
                )
                if layout:
                    layout.check(answer, sha256, offset, part)
                else:
                    following += len(part)
                self._append(answer, part, write)
                if last:
                    return
                del answer, part
        finally:
            with self._state:
                for number, _ in pending:
                    if self._replies.pop(number, None) is None:
                        self._late.add(number)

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
        with self._state:
            self._ended = True
            self._state.notify_all()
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


def _decode_chunk(
    answer: Any, sha256: str, offset: int, compress: bool = False
) -> tuple[bytes, bool]:
    if not isinstance(answer, dict) or not isinstance(answer.get("data"), (str, bytes)):
        raise LinkError(f"malformed get reply for {sha256[:12]} at offset {offset}")
    last = answer.get("last")
    if not isinstance(last, bool):
        raise LinkError(f"malformed get reply for {sha256[:12]} at offset {offset}")
    if isinstance(answer["data"], bytes):
        part = answer["data"]
        if len(part) > PIECE or len(part) != answer.get("binary_bytes"):
            raise LinkError("invalid binary get length")
    elif "binary_bytes" in answer:
        raise LinkError("unexpected binary get header")
    else:
        if len(answer["data"]) > 4 * ((PIECE + 2) // 3):
            raise LinkError("oversized get reply")
        try:
            part = base64.b64decode(answer["data"], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise LinkError(f"invalid base64 for {sha256[:12]} at offset {offset}: {exc}") from exc
        if len(part) > PIECE or len(answer["data"]) != 4 * ((len(part) + 2) // 3):
            raise LinkError("invalid get length")
    if "encoding" in answer:
        if (
            not compress
            or answer["encoding"] != "zlib"
            or type(answer.get("ranges")) is not int
            or answer["ranges"] != 1
        ):
            raise LinkError("unexpected get encoding")
        length = answer.get("length")
        if type(length) is not int or not 0 < length <= PIECE:
            raise LinkError("invalid compressed range length")
        decoder = zlib.decompressobj()
        try:
            part = decoder.decompress(part, length + 1)
        except zlib.error as exc:
            raise LinkError("invalid zlib payload") from exc
        if len(part) != length or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise LinkError("invalid compressed range")
    if not part and not last:
        raise LinkError(f"transfer of {sha256[:12]} stalled at offset {offset}")
    return part, last


def send_file(link: NodeLink, sha256: str, source: Path) -> None:
    """Stream a file through the link in fixed-size chunks without buffering it in RAM."""
    if isinstance(link, CommandLink):
        link.start_transfer()
    offset = 0
    with source.open("rb") as handle:
        piece = handle.read(PIECE)
        while True:
            nxt = handle.read(PIECE) if piece else b""
            last = not nxt
            text = base64.b64encode(piece).decode()
            link.call("put", {"sha256": sha256, "offset": offset, "data": text, "last": last})
            if isinstance(link, CommandLink):
                link.transfer.raw += len(piece)
                link.transfer.encoded += len(text)
            offset += len(piece)
            if last:
                return
            piece = nxt


def _receive(link: NodeLink, sha256: str, output: IO[bytes]) -> str:
    digest = hashlib.sha256()

    def write(part: bytes) -> None:
        output.write(part)
        digest.update(part)

    if isinstance(link, CommandLink):
        link.download(sha256, write)
    else:
        offset = 0
        while True:
            answer = link.call("get", {"sha256": sha256, "offset": offset})
            part, last = _decode_chunk(answer, sha256, offset)
            write(part)
            offset += len(part)
            if last:
                break
    actual = digest.hexdigest()
    if actual != sha256:
        raise CorruptBlobError(
            f"transfer of {sha256[:12]} corrupted: got {actual[:12]}, expected {sha256[:12]}"
        )
    return actual


def receive_file(link: NodeLink, sha256: str, destination: Path) -> str:
    """Replace the destination atomically after verifying the complete file."""
    fd, name = tempfile.mkstemp(prefix=".get-", dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as output:
            actual = _receive(link, sha256, output)
        temporary.replace(destination)
        return actual
    finally:
        temporary.unlink(missing_ok=True)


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
    output = io.BytesIO()
    _receive(link, sha256, output)
    return output.getvalue()
