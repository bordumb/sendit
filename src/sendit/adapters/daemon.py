"""One running coordinator: its ledger, its store, its loops and its door."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import logging
import os
import secrets
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from pathlib import Path

from ..application.coordinator import Coordinator, DeposedError, Settings, Tools
from ..application.copies import LedgerCopies, read_claims, read_copy
from ..application.operations import Service
from ..application.reaper import provider_key
from ..domain.access import Grant
from ..domain.primitives import canonical_digest
from ..domain.settings import SenditSettings
from ..domain.target import Target
from ..ports.nodes import AllocationPort
from ..ports.storage import BlobStorePort
from .agent.link import CommandLinks, receive_bytes, send_bytes
from .api.server import serve
from .aws.keys import key_source
from .config import load_settings, load_targets
from .home import Home, HomeBusyError
from .ledger.sqlite import SqliteLedger
from .providers import registry
from .secrets import Credentials, MemoryVault, SealedFiles, owner_name
from .storage.local import LocalBlobStore
from .storage.s3 import S3BlobStore

_log = logging.getLogger(__name__)


def open_store(settings: SenditSettings, home: Home, credentials: Credentials) -> BlobStorePort:
    """Open the configured store, or a folder when there is none."""
    store = settings.store
    if store is None:
        return LocalBlobStore(home.store)
    if store.url.startswith("file:"):
        return LocalBlobStore(Path(store.url.removeprefix("file:").replace("//", "", 1)))
    keys = key_source(credentials.resolve(store.credential))
    return S3BlobStore(store.url, keys, endpoint=store.endpoint, region=store.region)


def open_ledger(home: Home, blobs: BlobStorePort) -> SqliteLedger:
    """Open the ledger, first restoring it when the store has a newer history."""
    claims = read_claims(blobs, home.id)
    if home.ledger.exists():
        ledger = SqliteLedger(home.ledger)
        if max(claims, default=0) <= ledger.get_cursor("epoch"):
            return ledger
        ledger.close()
        # Another coordinator took over since. This history is out of date, but keep it.
        home.ledger.rename(home.ledger.with_name(f"ledger-replaced-{time.time_ns()}.db"))
        for name in ("-wal", "-shm"):
            home.ledger.with_name(home.ledger.name + name).unlink(missing_ok=True)
    ledger = SqliteLedger(home.ledger)
    if claims:
        entries = read_copy(blobs, home.id)
        ledger.load(entries)
        _log.info("restored %d ledger entries from the store", len(entries))
    return ledger


@dataclass
class Pace:
    """How often the loops run."""

    poll: float = 0.25
    reap: float = 180.0
    idle_exit: float | None = None


@dataclass
class Daemon:
    """Everything one coordinator process holds."""

    home: Home
    settings: SenditSettings
    owner: str
    targets: Mapping[str, Target] = field(default_factory=dict)
    pace: Pace = field(default_factory=Pace)
    tuning: Mapping[str, float] = field(default_factory=dict)
    provider_factory: Callable[[registry.Context], AllocationPort] = registry.build
    address: tuple[str, int] = ("127.0.0.1", 0)
    admin_token: str | None = None
    remote: bool = False

    def start(self) -> None:
        """Take charge of the ledger and start answering.

        Raises:
            HomeBusyError: If a coordinator already uses this folder.
        """
        self.home.lock()
        self._stop = threading.Event()
        self._heard_at = time.monotonic()
        self.ended_by = ""
        self.credentials = Credentials(self.settings.helpers)
        self.blobs = open_store(self.settings, self.home, self.credentials)
        self.ledger = open_ledger(self.home, self.blobs)
        self._providers: dict[str, AllocationPort] = {}
        self._building = threading.Lock()
        self._broken: dict[str, str] = {}
        own_disk = self.settings.store is None
        self.copies = LedgerCopies(self.home.id, self.ledger, self.blobs)
        epoch = self.ledger.claim_epoch() if own_disk else self.copies.claim()
        self._copying = not own_disk
        sealed = SealedFiles(self.home.keys, self.blobs)
        tools = Tools(
            ledger=self.ledger,
            blobs=self.blobs,
            links=CommandLinks(),
            relay=(send_bytes, receive_bytes),
            provider=self.provider,
            vault=MemoryVault(),
            sealed=sealed,
        )
        owner = f"{self.owner}-{self.home.id[:6]}"
        self.coordinator = Coordinator(tools, Settings(owner=owner, **self.tuning), epoch=epoch)
        self.service = Service(
            self.coordinator,
            targets=dict(self.targets),
            others=self._configured,
            stop=self.end,
            unreachable=self._unreachable,
            about={"remote": self.remote, "ledger": self.home.id},
        )
        self.token = self.admin_token or secrets.token_urlsafe(32)
        digest = hashlib.sha256(self.token.encode()).hexdigest()
        # The person who runs this process. The token is made anew each time.
        self.service.grants[digest] = Grant(name=self.owner, role="admin", token=digest)
        self.server: ThreadingHTTPServer = serve(self.service, *self.address, heard=self._heard)
        self.port = self.server.server_port
        self.home.open_door(
            url=f"http://127.0.0.1:{self.port}",
            token=self.token,
            pid=os.getpid(),
            settings=fingerprint(self.settings),
        )
        self._threads = [
            threading.Thread(target=self._loop, name="coordinator", daemon=True),
            threading.Thread(target=self._reap, name="reaper", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    # Providers

    def provider(self, target: Target) -> AllocationPort:
        """Return the adapter for a target's account, creating it once."""
        return self._provider(provider_key(target), target.backend, target.region)

    def _provider(self, key: str, name: str, region: str | None = None) -> AllocationPort:
        with self._building:
            if key not in self._providers:
                found = self.settings.providers.get(name)
                context = registry.Context(
                    name=name,
                    folder=self.home.providers / key.replace("/", "-"),
                    credentials=self.credentials,
                    credential=found.credential if found else None,
                    region=region,
                    options=dict(found.options) if found else {},
                    store=self.blobs.local_root,
                    machines=self.home.nodes,
                )
                self._providers[key] = self.provider_factory(context)
            return self._providers[key]

    def _configured(self) -> dict[str, AllocationPort]:
        found: dict[str, AllocationPort] = {}
        self._broken = {}
        for name in ("local", *self.settings.providers):
            try:
                found[name] = self._provider(name, name)
            except Exception as exc:
                self._broken[name] = str(exc) or type(exc).__name__
        return found

    def _unreachable(self) -> dict[str, str]:
        self._configured()
        return self._broken

    # Loops

    def _heard(self) -> None:
        self._heard_at = time.monotonic()

    def _loop(self) -> None:
        jobs_done = 0
        while not self._stop.is_set():
            try:
                active = self.coordinator.tick()
            except DeposedError as exc:
                self.end(str(exc))
                return
            except Exception:
                _log.exception("one round failed, trying again")
                active = True
            if active:
                self._heard()
            idle = time.monotonic() - self._heard_at
            if self.pace.idle_exit is not None and idle > self.pace.idle_exit:
                self.end("nothing left to do")
                return
            jobs_done = self._keep_copy(jobs_done, active=active)
            self.coordinator.wait(self.pace.poll if active else min(1.0, self.pace.poll))

    def _keep_copy(self, before: int, *, active: bool) -> int:
        if not self._copying:
            return before
        done = sum(
            1 for run in self.coordinator.runs.values() for s in run.jobs.values() if s.result
        )
        if self.copies.due(committed=done != before or not active):
            try:
                self.copies.copy()
            except OSError as exc:
                _log.warning("could not copy the ledger to the store: %s", exc)
                return before
            return done
        return before

    def _reap(self) -> None:
        while not self._stop.wait(self.pace.reap):
            try:
                with self.coordinator.lock:
                    runs = list(self.coordinator.runs.values())
                for stray in self.service.reaper.sweep(self.service.providers(), runs):
                    _log.warning("released a leftover machine: %s", stray.report.name)
            except Exception:
                _log.exception("looking for leftover machines failed")

    # Ending

    def end(self, reason: str) -> None:
        """Ask this coordinator to stop."""
        _log.info("stopping: %s", reason)
        self.ended_by = reason
        self._stop.set()

    def wait(self) -> str:
        """Block until something ends this coordinator, and return why."""
        self._stop.wait()
        return self.ended_by

    def stop(self) -> None:
        """Stop giving orders and let go of everything. Machines carry on alone."""
        self._stop.set()
        self.server.shutdown()
        self.server.server_close()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=30)
        self.coordinator.close()
        if self._copying and not self.ended_by.startswith("a newer"):
            with contextlib.suppress(OSError):
                self.copies.copy()
        self.ledger.close()
        self.home.door.unlink(missing_ok=True)
        self.home.unlock()


def fingerprint(settings: SenditSettings) -> str:
    """Return a hash that changes when the settings do."""
    return canonical_digest(settings.model_dump(mode="json"))


def main(argv: list[str] | None = None) -> int:
    """Run a coordinator until it is told to stop or has nothing left to do."""
    parser = argparse.ArgumentParser(prog="sendit coordinator serve")
    parser.add_argument("--home", type=Path)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--listen", default="127.0.0.1:0", help="address and port")
    parser.add_argument("--behind-tls", action="store_true", help="something else encrypts")
    parser.add_argument("--idle-exit", type=float)
    parser.add_argument("--owner")
    parser.add_argument("--ledger", help="name of the ledger to continue")
    options = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    host, _, port = options.listen.rpartition(":")
    if host not in ("127.0.0.1", "localhost", "::1") and not options.behind_tls:
        print("refusing to listen on a public address without --behind-tls", file=sys.stderr)
        return 2
    loaded = load_settings(options.project)
    home = Home(options.home) if options.home else Home.default(loaded.project)
    if options.ledger:
        home.adopt(options.ledger)
    daemon = Daemon(
        home,
        loaded.values,
        owner_name(options.owner) if options.owner else loaded.owner,
        targets=load_targets(options.project / "targets"),
        pace=Pace(idle_exit=options.idle_exit),
        address=(host, int(port)),
        admin_token=os.environ.pop("SENDIT_ADMIN_TOKEN", None),
        remote=options.behind_tls or bool(options.ledger),
    )
    try:
        daemon.start()
    except HomeBusyError as exc:
        print(exc, file=sys.stderr)
        return 3
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: daemon.end("asked to stop"))
    reason = daemon.wait()
    daemon.stop()
    return 4 if reason.startswith("a newer") else 0


if __name__ == "__main__":
    sys.exit(main())
