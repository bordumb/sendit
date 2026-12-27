"""A coordinator with real agents on this machine, driven one round at a time."""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

from sendit.adapters import search
from sendit.adapters.agent.link import CommandLinks, receive_bytes, send_bytes
from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.providers.local import LocalProvider
from sendit.adapters.secrets import MemoryVault, SealedFiles
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.compiler import Selection
from sendit.application.coordinator import Coordinator, Settings, Tools
from sendit.application.planning import build_submission
from sendit.application.state import JobStatus
from sendit.domain.ledger import Actor, EntryType, verify_chain
from sendit.domain.study import Mode
from sendit.domain.target import Target

ME = Actor(name="tester")
FAST = Settings(owner="t", poll_seconds=0.2, dead_after=3.0, release_every=1.0)


class Bench:
    def __init__(
        self, project, *, shared=True, settings=FAST, provider=None, blobs=None, relay=None
    ):
        self.project = project
        self.relay = relay or (send_bytes, receive_bytes)
        self.home = project.root / "home"
        self.blobs = blobs or LocalBlobStore(self.home / "store")
        self.ledger = SqliteLedger(self.home / "ledger.db")
        self.vault = MemoryVault()
        self.sealed = SealedFiles(self.home / "keys.json")
        store = self.blobs.local_root if shared else None
        self.provider = provider or LocalProvider(self.home / "nodes", store)
        self.settings = settings
        self.coordinator = self.start()

    def tools(self):
        return Tools(
            ledger=self.ledger,
            blobs=self.blobs,
            links=CommandLinks(),
            relay=self.relay,
            provider=lambda target: self.provider,
            vault=self.vault,
            sealed=self.sealed,
            find_search=search.find,
        )

    def start(self):
        epoch = self.ledger.claim_epoch()
        return Coordinator(self.tools(), self.settings, epoch=epoch)

    def restart(self):
        """Lose the coordinator without warning, then start another one."""
        self.coordinator.close()
        self.coordinator = self.start()

    def submit(self, *, target=None, mode=Mode.EXPLORE, request=None, secrets=None, **selection):
        target = target or {}
        submission = build_submission(
            self.project.document(),
            self.project.root,
            Target.parse({"backend": "local", **target}),
            Selection(mode=mode, **selection),
            blobs=self.blobs,
            python=(sys.executable,),
            actor=ME,
            request_id=request or uuid.uuid4().hex,
        )
        return self.coordinator.submit(submission, secrets)

    def until(self, check, timeout=40.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.coordinator.tick()
            if check():
                return
            time.sleep(0.02)
        raise AssertionError(f"timed out: {self.describe()}")

    def describe(self):
        return {
            run.id: {
                "note": self.coordinator.note(run.id),
                "jobs": {s.job.key: (s.status.value, s.failure) for s in run.jobs.values()},
                "nodes": {n.name: (n.status.value, n.reason) for n in run.nodes.values()},
            }
            for run in self.coordinator.runs.values()
        }

    def finish(self, run_id, timeout=40.0):
        self.until(lambda: not self.run(run_id).active, timeout)
        verify_chain(self.ledger.entries())
        left = self.provider.list_owned("sendit-")
        assert not left, (left, self.describe()[run_id]["nodes"])
        return self.run(run_id)

    def run(self, run_id):
        return self.coordinator.runs[run_id]

    def job(self, run_id, key):
        return next(s for s in self.run(run_id).jobs.values() if s.job.key == key)

    def statuses(self, run_id):
        return {s.job.key: s.status for s in self.run(run_id).jobs.values()}

    def running(self, run_id):
        return [s for s in self.run(run_id).jobs.values() if s.status is JobStatus.RUNNING]

    def attempts(self, run_id):
        return [e for e in self.ledger.entries(run=run_id, types=[EntryType.ATTEMPT_STARTED])]

    def node_pid(self, name):
        return self.provider._pid(Path(self.provider._root) / name)

    def close(self):
        self.coordinator.close()
        names = [report.name for report in self.provider.list_owned("sendit-")]
        self.provider.release(names)
