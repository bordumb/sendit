"""One background thread per machine, so a slow machine never holds up the others."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..domain.wire import AgentEvent, AgentHello
from ..ports.nodes import LinkError, NodeLink, NodeLinkPort, NodeReport, StaleCoordinatorError
from ..ports.storage import BlobStorePort
from .live import node_live_from_heartbeat

HEARTBEAT_WINDOW = 12.0
_TRANSFER_ATTEMPTS = 3
_TRANSFER_RETRY_PAUSE = 0.25
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Task:
    """Something to do on a machine. It is repeated after a reconnect until it works."""

    op: str
    args: dict[str, Any]
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Heard:
    """News from a machine: an event, or an order the agent refused."""

    event: AgentEvent | None = None
    outcome: dict[str, Any] = field(default_factory=dict)
    refused: Task | None = None


class NodeSession:
    """Keeps a machine connected, delivers its orders and collects its events."""

    def __init__(
        self,
        report: NodeReport,
        *,
        links: NodeLinkPort,
        blobs: BlobStorePort,
        epoch: int,
        since: int,
        finish: Callable[[AgentEvent], dict[str, Any]],
        shared_store: bool,
        relay: tuple[Callable[[NodeLink, str, Path], None], Callable[[NodeLink, str, Path], str]],
        clock: Callable[[], float] = time.monotonic,
        transfer_attempts: int = _TRANSFER_ATTEMPTS,
        transfer_pause: float = _TRANSFER_RETRY_PAUSE,
    ) -> None:
        """Start connecting in the background."""
        self.name = report.name
        self.report = report
        self._links = links
        self._blobs = blobs
        self._epoch = epoch
        self._since = since
        self._finish = finish
        self._shared = shared_store
        self._send_file, self._receive_file = relay
        self._clock = clock
        self._transfer_attempts = max(1, transfer_attempts)
        self._transfer_pause = max(0.0, transfer_pause)
        self._tasks: queue.SimpleQueue[Task] = queue.SimpleQueue()
        self._events: queue.SimpleQueue[Heard] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._sent: set[str] = set()
        self._link: NodeLink | None = None
        self.hello: AgentHello | None = None
        self._last_heard = self._clock()
        self.lease_left: float | None = None
        self.live: dict[str, Any] = {}
        self.deposed = False
        self.problem = ""
        self._thread = threading.Thread(target=self._work, daemon=True, name=f"node-{self.name}")
        self._thread.start()

    @property
    def last_heard(self) -> float:
        """When the agent last spoke, reading live from an active link during transfers."""
        link = self._link
        if link is not None and not link.lost:
            return max(self._last_heard, link.last_heard)
        return self._last_heard

    @last_heard.setter
    def last_heard(self, value: float) -> None:
        self._last_heard = value

    @property
    def healthy(self) -> bool:
        """Whether the agent spoke recently enough to be given work."""
        return self.hello is not None and self.silence < HEARTBEAT_WINDOW

    @property
    def silence(self) -> float:
        """Seconds since the agent last spoke."""
        return max(0.0, self._clock() - self.last_heard)

    def do(self, op: str, args: dict[str, Any] | None = None, needs: tuple[str, ...] = ()) -> None:
        """Queue an order."""
        self._tasks.put(Task(op, args or {}, needs))

    def take(self) -> list[Heard]:
        """Return news since the last call."""
        found: list[Heard] = []
        with contextlib.suppress(queue.Empty):
            while True:
                found.append(self._events.get_nowait())
        return found

    def close(self, wait: bool = False) -> None:
        """Stop talking to the machine. The agent carries on."""
        self._stop.set()
        if wait:
            self._thread.join(timeout=5)

    def _work(self) -> None:
        pause = 0.2
        task: Task | None = None
        while not self._stop.is_set():
            link: NodeLink | None = None
            try:
                link = self._links.open(self.report, epoch=self._epoch, since=self._since)
                self._link = link
                self.hello = link.hello
                self._last_heard = max(self._clock(), link.last_heard)
                self.problem = ""
                pause = 0.2
                while not self._stop.is_set() and not link.lost:
                    self._pump(link)
                    if task is None:
                        with contextlib.suppress(queue.Empty):
                            task = self._tasks.get(timeout=0.05)
                    if task is not None:
                        self._deliver(link, task)
                        task = None
                self.problem = "the connection closed"
            except StaleCoordinatorError:
                self.deposed = True
                return
            except (LinkError, OSError) as exc:
                self.problem = str(exc)
            except Exception as exc:
                _log.exception("session for %s hit an unexpected error", self.name)
                self.problem = f"{type(exc).__name__}: {exc}"
            finally:
                if link is not None:
                    self._last_heard = max(self._last_heard, link.last_heard)
                    self._link = None
                    link.close()
            self._stop.wait(pause)
            pause = min(pause * 2, 10.0)

    def _pump(self, link: NodeLink) -> None:
        if link.replaced:
            raise StaleCoordinatorError("a newer coordinator took over")
        for event in link.events():
            outcome: dict[str, Any] = {}
            if event.type == "blob_ready":
                self._store(link, event.data)
            elif event.type == "finished" and event.data.get("record"):
                outcome = self._finish(event)
            self._events.put(Heard(event, outcome))
            self._since = event.seq
            self._last_heard = max(self._last_heard, link.last_heard)
            self.lease_left = link.lease_left
        self._last_heard = max(self._last_heard, link.last_heard)
        self.lease_left = link.lease_left
        hb = getattr(link, "heartbeat", None)
        if isinstance(hb, dict) and hb:
            self.live = node_live_from_heartbeat(hb, time.time())

    def _staging_dir(self) -> Path | None:
        root = self._blobs.local_root
        if root is None:
            return None
        folder = root / "blobs"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _store(self, link: NodeLink, data: dict[str, Any]) -> None:
        sha256, size = data["sha256"], data["size"]
        if size > self._blobs.largest_file:
            limit = self._blobs.largest_file // 1024**3
            text = f"the store takes files up to {limit} GB. Save this output in smaller pieces"
            link.call("refuse", {"sha256": sha256, "reason": text})
            return
        if not self._blobs.has(sha256):
            address = self._blobs.upload_link(sha256, size)
            if address is not None:
                link.call("upload", {"sha256": sha256, "link": address})
                return
            self._transfer_in(link, sha256)
        if self._blobs.has(sha256):
            link.call("stored", {"sha256": sha256})

    def _transfer_in(self, link: NodeLink, sha256: str) -> None:
        staging = self._staging_dir()
        last_error: OSError | None = None
        for attempt in range(self._transfer_attempts):
            if attempt and self._stop.wait(self._transfer_pause * attempt):
                raise LinkError("session stopped during transfer")
            if link.lost:
                raise LinkError("the connection closed during transfer")
            fd, name = tempfile.mkstemp(prefix=".recv-", dir=staging)
            os.close(fd)
            temporary = Path(name)
            try:
                self._receive_file(link, sha256, temporary)
                self._blobs.put_file(temporary, expected=sha256)
                self._last_heard = max(self._last_heard, link.last_heard)
                return
            except (LinkError, OSError) as exc:
                last_error = exc
                self._last_heard = max(self._last_heard, link.last_heard)
                if link.lost or self._stop.is_set() or isinstance(exc, StaleCoordinatorError):
                    raise
            finally:
                temporary.unlink(missing_ok=True)
        assert last_error is not None
        raise last_error

    def _transfer_out(self, link: NodeLink, sha256: str) -> None:
        staging = self._staging_dir()
        fd, name = tempfile.mkstemp(prefix=".send-", dir=staging)
        os.close(fd)
        temporary = Path(name)
        try:
            self._blobs.fetch(sha256, temporary)
            last_error: OSError | None = None
            for attempt in range(self._transfer_attempts):
                if attempt and self._stop.wait(self._transfer_pause * attempt):
                    raise LinkError("session stopped during transfer")
                if link.lost:
                    raise LinkError("the connection closed during transfer")
                try:
                    self._send_file(link, sha256, temporary)
                    self._last_heard = max(self._last_heard, link.last_heard)
                    return
                except (LinkError, OSError) as exc:
                    last_error = exc
                    self._last_heard = max(self._last_heard, link.last_heard)
                    if link.lost or self._stop.is_set() or isinstance(exc, StaleCoordinatorError):
                        raise
            assert last_error is not None
            raise last_error
        finally:
            temporary.unlink(missing_ok=True)

    def _deliver(self, link: NodeLink, task: Task) -> None:
        if task.needs and not self._shared:
            wanted = [name for name in dict.fromkeys(task.needs) if name not in self._sent]
            if wanted:
                absent = list(link.call("missing", {"names": wanted}))
                self._sent.update(set(wanted) - set(absent))
                for sha256 in absent:
                    self._transfer_out(link, sha256)
                    self._sent.add(sha256)
        try:
            link.call(task.op, task.args)
        except LinkError:
            # The agent answered and said no, which trying again would not change.
            if link.lost:
                raise
            self._events.put(Heard(refused=task))


__all__ = ["HEARTBEAT_WINDOW", "Heard", "NodeSession", "Task"]
