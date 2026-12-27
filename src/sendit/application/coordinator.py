"""Deciding what runs where, and writing every decision down first."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..domain.budget import BudgetAction, can_afford, next_action
from ..domain.failure import Attempt, Decision, FailureKind, decide
from ..domain.jobs import Commit, Job, Plan
from ..domain.ledger import SYSTEM, Actor, EntryType
from ..domain.placement import NodeShape, Running, load_of, place
from ..domain.primitives import canonical_digest, format_duration, plain
from ..domain.shapes import options
from ..domain.study import Mode, Resources
from ..domain.target import Lease, Target
from ..domain.wire import AgentEvent, AgentHello, Preparation
from ..ports.ledger import LedgerPort
from ..ports.nodes import (
    AllocationPort,
    NodeLinkPort,
    NodeReport,
    NodeRequest,
    NodeState,
    NotCreatedError,
)
from ..ports.search import SearchPort
from ..ports.secrets import SealedDataPort, SecretVault
from ..ports.storage import BlobStorePort
from .commits import CommitOutcome, CommitStore
from .compiled import CompiledPrograms
from .orders import OrderBuilder
from .plans import read_facts
from .searching import SearchDriver
from .session import NodeSession
from .state import (
    JobState,
    JobStatus,
    NodeInfo,
    NodeStatus,
    RunState,
    blob,
    rebuild,
)
from .submission import Submission

_log = logging.getLogger(__name__)
_MAX_FAULTY_MACHINES = 3
_FREE_LEASE_SECONDS = 86400.0


class DeposedError(RuntimeError):
    """A newer coordinator has taken over, so this one must stop giving orders."""


class RefusedError(ValueError):
    """A request breaks a rule."""


@dataclass(frozen=True)
class Settings:
    """How patient the coordinator is."""

    owner: str
    poll_seconds: float = 2.0
    dead_after: float = 45.0
    start_timeout: float = 1800.0
    release_every: float = 15.0
    stock_retry: float = 30.0
    copy_programs_every: float = 300.0


@dataclass(frozen=True)
class Tools:
    """Everything the coordinator reaches the outside world through."""

    ledger: LedgerPort
    blobs: BlobStorePort
    links: NodeLinkPort
    relay: tuple[Callable[..., None], Callable[..., bytes]]
    provider: Callable[[Target], AllocationPort]
    vault: SecretVault
    sealed: SealedDataPort
    clock: Callable[[], float] = time.time
    find_search: Callable[[str], SearchPort] | None = None


_SEARCH = Actor(name="search", kind="system")


def commit_space(mode: Mode) -> str:
    """Keep practice results apart from real ones."""
    return "practice" if mode is Mode.PRACTICE else "main"


def numbers(value: Any, prefix: str = "", limit: int = 500) -> dict[str, float]:
    """Pull the named numbers out of a job's result, for tables and statistics."""
    found: dict[str, float] = {}
    if isinstance(value, bool):
        return {prefix: float(value)}
    if isinstance(value, int | float):
        return {prefix: value}
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            found.update(numbers(item, name, limit - len(found)))
            if len(found) >= limit:
                break
    return found


class RunKeeper:
    """Looks after one run until it is finished and its machines are gone."""

    def __init__(
        self,
        run: RunState,
        tools: Tools,
        settings: Settings,
        epoch: int,
        programs: CompiledPrograms,
        *,
        resumed: bool = False,
    ) -> None:
        """Pick up a run, new or half finished."""
        self.run = run
        self._resumed = resumed
        self._tools = tools
        self._settings = settings
        self._epoch = epoch
        self._programs = programs
        self._provider = tools.provider(run.target)
        self._traits = self._provider.protections(run.target)
        self._orders = OrderBuilder(tools.blobs, tools.sealed)
        self._commits = CommitStore(tools.blobs, commit_space(run.mode))
        self._sessions: dict[str, NodeSession] = {}
        self._reports: dict[str, NodeReport] = {}
        self._seen: set[str] = set()
        self._checking: set[str] = set()
        self._ending: dict[tuple[str, str, int], Running] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"provider-{run.id}")
        self._describing: Future[dict[str, NodeReport]] | None = None
        self._described_at = -1e9
        self._asking: dict[tuple[str, ...], Future[None]] = {}
        self._describe_began = 0.0
        self._releasing: dict[str, float] = {}
        self._release_done: dict[str, float] = {}
        self._resent: set[str] = set()
        self._sold_out: dict[int, tuple[float, float]] = {}
        self._dry_since: float | None = None
        self._last_refusal = ""
        # Machines that arrived after a restart, before anyone sent the secrets again.
        self._lacking: set[str] = set()
        self._stopped: set[str] = set()
        self._no_more_coming = False
        self._order = {job_id: index for index, job_id in enumerate(run.jobs)}
        self._deadline_cost = self._chain_lengths()
        self._note = ""
        self._search_problem = ""
        self._driver = self._find_driver()
        # Requests whose fate is unknown after a restart are repeated under the same names.
        again: dict[int, list[str]] = {}
        for node in run.nodes.values():
            if node.status is NodeStatus.REQUESTED:
                again.setdefault(node.gpus, []).append(node.name)
        for gpus, names in again.items():
            self._ask(tuple(names), gpus)

    def _find_driver(self) -> SearchDriver | None:
        sent = self.run.submission
        if sent.purpose != "search" or self._tools.find_search is None:
            return None
        spec = sent.document.search
        if spec is None or sent.facts is None:
            return None
        try:
            method = self._tools.find_search(spec.method)
            return SearchDriver(sent.document, read_facts(sent.facts), method)
        except Exception as exc:  # The method can be anybody's code.
            self._search_problem = f"the search cannot run: {exc}"
            return None

    # Recording

    def record(self, type: EntryType, data: dict[str, Any], actor: Actor = SYSTEM) -> None:
        """Write a fact, then apply it. The state never holds anything the ledger does not."""
        entry = self._tools.ledger.append(
            type,
            plain(data),
            study=self.run.document.study.name,
            run=self.run.id,
            actor=actor,
        )
        self.run.apply(entry)

    @property
    def note(self) -> str:
        """What the run is waiting for, in plain words."""
        if self._note:
            return self._note
        if self._lacking:
            names = ", ".join(self.run.document.secrets.names)
            return f"waiting for secrets ({names}). Run: sendit attach {self.run.id}"
        if self.run.settled:
            return "releasing machines" if self.run.live_nodes() else ""
        problems = [s.problem for s in self._sessions.values() if s.problem]
        return problems[0] if problems and not self._usable() else ""

    # One round of work

    def step(self) -> None:
        """Look at what changed and act on it once."""
        now = self._tools.clock()
        self._note = ""
        if any(session.deposed for session in self._sessions.values()):
            raise DeposedError("a newer coordinator is in charge")
        self._check_provider(now)
        self._hear()
        self._watch_nodes(now)
        self._watch_money(now)
        for key, name in self._programs.due(self._sessions):
            self._sessions[name].do("save_compiled", {"key": key})
        self._cancel_blocked()
        self._look_further()
        if not (self.run.draining or self.run.cancelled or self.run.settled):
            self._grow(now)
            self._schedule()
        self._settle(now)

    def close(self) -> None:
        """Let go of every machine without stopping its work."""
        for session in self._sessions.values():
            session.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # Machines

    def _ask(self, names: tuple[str, ...], gpus: int) -> None:
        target = self.run.target.sized(len(names), gpus)
        left = (self.run.lease_ends or 0) - self._tools.clock()
        request = NodeRequest(
            names=names,
            owner=self._settings.owner,
            run=self.run.id,
            target=target,
            lease_seconds=max(60.0, left),
            environment=self.run.document.environment,
        )
        self._asking[names] = self._pool.submit(self._provider.request, request)

    def _check_provider(self, now: float) -> None:
        for names, future in list(self._asking.items()):
            if not future.done():
                continue
            del self._asking[names]
            error = future.exception()
            if isinstance(error, NotCreatedError):
                for name, reason in error.refused.items():
                    text = f"could not start: {reason}"
                    self._retire(EntryType.NODE_REJECTED, name, text)
                if error.sold_out:
                    self._nothing_in_stock(error.sold_out)
            elif error is not None:
                for name in names:
                    self._retire(EntryType.NODE_REJECTED, name, f"could not start: {error}")
            else:
                self._dry_since = None
        if self._describing is not None and self._describing.done():
            future, self._describing = self._describing, None
            if error := future.exception():
                self._note = f"cannot reach the provider: {error}"
            else:
                self._take_reports(future.result(), now)
        live = [n.name for n in self.run.live_nodes()]
        waiting = any(n.status is not NodeStatus.READY for n in self.run.live_nodes())
        # Asking a cloud too often gets us refused. Asking this computer costs nothing.
        often = self._settings.poll_seconds if self._traits.paid else 0.2
        pause = often * (1 if waiting else 3)
        if live and self._describing is None and time.monotonic() - self._described_at >= pause:
            self._described_at = self._describe_began = time.monotonic()
            self._describing = self._pool.submit(self._provider.describe, live)

    def _nothing_in_stock(self, sold_out: Mapping[str, str]) -> None:
        now = time.monotonic()
        self._dry_since = self._dry_since or now
        for name, reason in sold_out.items():
            self._last_refusal = reason
            gpus = self.run.nodes[name].gpus
            self._retire(EntryType.NODE_REJECTED, name, f"out of stock: {reason}", no_stock=True)
            until, pause = self._sold_out.get(gpus, (0.0, 0.0))
            if until <= now:
                pause = min(300.0, max(self._settings.stock_retry, pause * 2))
                self._sold_out[gpus] = (now + pause, pause)

    def _take_reports(self, reports: Mapping[str, NodeReport], now: float) -> None:
        asking = {name for names in self._asking for name in names}
        for node in self.run.live_nodes():
            report = reports.get(node.name)
            gone = report is None or report.state is NodeState.GONE
            if report is not None and not gone:
                self._seen.add(node.name)
                self._reports[node.name] = report
            if node.status is NodeStatus.RETIRED:
                # An answer from before the release finished says nothing about the machine.
                released = self._release_done.get(node.name)
                if gone and released is not None and released <= self._describe_began:
                    self._drop(node.name)
                    self.record(EntryType.NODE_RELEASED, {"name": node.name})
            elif node.name in asking:
                continue
            elif report is not None and report.state is NodeState.FAILED:
                self._retire(EntryType.NODE_REJECTED, node.name, report.detail or "failed to start")
            elif gone and (node.status is NodeStatus.READY or node.name in self._seen):
                self._lose(node.name, "the provider says the machine is gone")
            elif gone and now - node.requested_at > self._settings.start_timeout:
                self._retire(EntryType.NODE_REJECTED, node.name, "it never appeared")
            elif report is not None and report.state is NodeState.READY:
                self._connect(node, report)

    def _connect(self, node: NodeInfo, report: NodeReport) -> None:
        if node.name in self._sessions:
            return
        lease = self._lease()
        price = report.hourly_usd
        limit = lease.hourly(node.gpus) if lease else 0.0
        if lease and price is not None and price > limit + 1e-9:
            text = f"costs ${price:.2f} an hour, over the ${limit:.2f} limit"
            self._retire(EntryType.NODE_REJECTED, node.name, text)
            return
        self._sessions[node.name] = NodeSession(
            report,
            links=self._tools.links,
            blobs=self._tools.blobs,
            epoch=self._epoch,
            since=self._tools.ledger.get_cursor(node.name),
            finish=self._save,
            shared_store=self._traits.shared_store,
            relay=self._tools.relay,
        )

    def _watch_nodes(self, now: float) -> None:
        for node in self.run.live_nodes():
            session = self._sessions.get(node.name)
            if session is None or node.status is NodeStatus.RETIRED:
                continue
            if session.hello is not None and node.name not in self._resent:
                self._resent.add(node.name)
                self._welcome(node, session, session.hello)
            provider_ok = time.monotonic() - self._described_at < 60 and not self._note
            patience = self._settings.dead_after * (1 if node.usable else 4)
            if session.silence > patience and provider_ok:
                self._lose(node.name, f"no answer for {session.silence:.0f}s: {session.problem}")
            elif not node.usable and now - node.requested_at > self._settings.start_timeout:
                self._retire(EntryType.NODE_REJECTED, node.name, "it took too long to start")

    def _welcome(self, node: NodeInfo, session: NodeSession, hello: AgentHello) -> None:
        if self.run.target.lease is not None and self.run.lease_ends is not None:
            session.do("renew", {"seconds": self.run.lease_ends - self._tools.clock()})
        names = self.run.document.secrets.names
        if names:
            known = self._tools.vault.get(self.run.id, names)
            session.do("secrets", known)
            if self._resumed and len(known) < len(names) and not node.usable:
                self._lacking.add(node.name)
        if node.usable:
            # After a restart, repeat orders that may never have arrived. Agents ignore repeats.
            for state in self.run.jobs.values():
                for rank, spot in enumerate(state.places):
                    if spot.node == node.name and state.status is JobStatus.RUNNING:
                        self._send(state, rank)
            return
        if problem := self._unfit(node, hello):
            self._retire(EntryType.NODE_REJECTED, node.name, problem)
            return
        self._checking.add(node.name)
        preflight = self.run.document.preflight
        code = next(iter(self.run.submission.code), None)
        source = self._orders.code(self.run, code) if code else None
        setup = self._orders.setup(self.run)
        saved = self._programs.latest(self._program_key(hello)) if hello.hardware.gpus else None
        compiled = self._orders.source(saved) if saved else None
        plan = Preparation(
            command=preflight.command if preflight else (),
            timeout=preflight.timeout if preflight else 60,
            code=source,
            python=self.run.submission.python,
            setup=setup,
            env=self.run.document.environment.env,
            compiled=compiled,
        )
        sources = [b for b in (source, setup.archive if setup else None, compiled) if b]
        session.do("prepare", plan.model_dump(mode="json"), self._orders.files(sources))

    def _program_key(self, hello: AgentHello) -> str:
        """Machines with the same GPU, driver and software reuse each other's programs.

        XLA leaves version checks of its tuning results to us, so everything goes in the key.
        """
        build, found = self.run.submission.environment, hello.hardware
        software = [build.key if build else "", *self.run.submission.python]
        cards = sorted({f"{gpu.model} {gpu.driver}" for gpu in found.gpus})
        settings = self.run.document.environment.model_dump(mode="json")
        return canonical_digest([cards, found.arch, software, settings])

    def _unfit(self, node: NodeInfo, hello: AgentHello) -> str:
        found = hello.hardware
        if len(found.gpus) < node.gpus:
            return f"asked for {node.gpus} GPUs and found {len(found.gpus)}"
        if self.run.target.isolation == "enforced" and not found.network_block:
            return "this machine cannot cut jobs off from the network"
        return ""

    def _shape(self, hello: AgentHello) -> NodeShape:
        wanted, found = self.run.target.node, hello.hardware
        memory = [gpu.memory_gb for gpu in found.gpus]
        return NodeShape(
            gpus=len(found.gpus),
            vram_gb=min(memory) if memory else None,
            cpus=min(found.cpus, wanted.cpus or found.cpus),
            memory_gb=min(found.memory_gb, wanted.memory_gb or found.memory_gb),
            gpu_model=found.gpus[0].model if found.gpus else None,
        )

    def _prepared(self, session: NodeSession, event: AgentEvent) -> None:
        name = session.name
        node = self.run.nodes[name]
        if node.status is not NodeStatus.REQUESTED or session.hello is None:
            return
        self._checking.discard(name)
        if event.data["ok"]:
            report = self._reports[name]
            lease = self._lease()
            hardware = session.hello.hardware.model_dump(mode="json")
            hardware["address"] = report.address
            ceiling = lease.hourly(node.gpus) if lease else 0.0
            self.record(
                EntryType.NODE_READY,
                {
                    "name": name,
                    "shape": self._shape(session.hello).model_dump(mode="json"),
                    "hourly_usd": ceiling if report.hourly_usd is None else report.hourly_usd,
                    "reference": report.reference,
                    "hardware": hardware,
                },
            )
            return
        text = f"{event.data['message']}\n{event.data['output']}".strip()
        kind = event.data.get("kind")
        self._retire(EntryType.NODE_REJECTED, name, text, preflight=kind == "preflight")
        failed = len(self.run.preflight_failed)
        tried = sum(not n.no_stock for n in self.run.nodes.values())
        if not self.run.preflight_passed and failed >= min(2, tried):
            reason = f"the self-test failed on every machine tried: {text}"
            self.record(EntryType.CANCEL_REQUESTED, {"jobs": [], "reason": reason})

    def _retire(self, type: EntryType, name: str, reason: str, **extra: Any) -> None:
        self.record(type, {"name": name, "reason": reason, **extra})
        for state in list(self.run.jobs.values()):
            if state.status is JobStatus.RUNNING and any(p.node == name for p in state.places):
                self._attempt_failed(state, FailureKind.NODE_LOST, reason, "", [name])
        self._release(name)

    def _lose(self, name: str, reason: str) -> None:
        self._retire(EntryType.NODE_LOST, name, reason)

    def _release(self, name: str) -> None:
        if any(name in names for names in self._asking):
            return  # It is still being created. Releasing now could miss it.
        last = self._releasing.get(name, -1e9)
        if time.monotonic() - last < self._settings.release_every:
            return
        self._releasing[name] = time.monotonic()
        self._described_at = -1e9
        self._pool.submit(self._release_now, name)

    def _release_now(self, name: str) -> None:
        try:
            self._provider.release([name])
        except Exception as exc:  # Tried again until the provider confirms.
            _log.warning("release of %s failed: %s", name, exc)
            return
        self._release_done[name] = time.monotonic()
        self._described_at = -1e9

    def _drop(self, name: str) -> None:
        if session := self._sessions.pop(name, None):
            session.close()
        self._ending = {key: item for key, item in self._ending.items() if key[0] != name}

    def _grow(self, now: float) -> None:
        """Rent what is still missing, in whichever allowed size is in stock."""
        target = self.run.target
        active = [n for n in self.run.live_nodes() if n.status is not NodeStatus.RETIRED]
        have = sum(target.weight(n.gpus) for n in active)
        requested = self.run.requested()
        missing = self._wanted() - have
        self._no_more_coming = missing <= 0
        if missing <= 0:
            return
        room = target.count + target.replacements - requested
        missing = min(missing, room)
        if missing <= 0:
            self._no_more_coming = True
            if not active:
                self._give_up("no machines are left and no replacements are allowed")
            return
        now_m = time.monotonic()
        sold_out = {size for size, (until, _) in self._sold_out.items() if until > now_m}
        choices = self._choices(missing, min(room, target.count - have), sold_out)
        if not choices:
            self._wait_for_stock(active)
            return
        lease = self._lease()
        ends = self.run.lease_ends
        if lease is None:
            ends = now + _FREE_LEASE_SECONDS
        elif ends is None or requested == 0:
            # Waiting for stock costs nothing, so the clock starts with the first real machine.
            ends = now + lease.length
        for count, size in choices:
            count = self._affordable(lease, count, size, ends, now)
            if count:
                self._rent(count, size, ends, replacement=requested >= target.count)
                return
        self._no_more_coming = True
        if not active:
            self._give_up("another machine would not fit the budget")

    def _wanted(self) -> int:
        """How many machines (or GPUs) the unfinished jobs can use, up to the target."""
        target = self.run.target
        waiting = [s.job.resources for s in self.run.jobs.values() if not s.status.final]
        if target.total_gpus is None:
            return min(target.nodes, max([len(waiting), *(need.nodes for need in waiting)]))
        return min(target.total_gpus, sum(need.gpus * need.nodes for need in waiting))

    def _choices(self, missing: int, room: int, sold_out: set[int]) -> list[tuple[int, int]]:
        target = self.run.target
        if target.total_gpus is None:
            size = target.node.gpus
            return [] if size in sold_out else [(missing, size)]
        sizes = usable_sizes(target, [s.job.resources for s in self.run.jobs.values()])
        return list(options(sizes, missing=missing, room=room, sold_out=sold_out))

    def _affordable(
        self, lease: Lease | None, count: int, size: int, ends: float, now: float
    ) -> int:
        if lease is None:
            return count
        left, rate = max(0.0, ends - now), lease.hourly(size)
        committed = self.run.spent(now) + sum(
            left * n.hourly_usd / 3600 for n in self.run.live_nodes()
        )
        while count and not can_afford(lease, committed, count * rate, left):
            count -= 1
        return count

    def _rent(self, count: int, size: int, ends: float, *, replacement: bool) -> None:
        lease = self._lease()
        start = len(self.run.nodes) + 1
        names = tuple(
            f"sendit-{self._settings.owner}-{self.run.id}-{n}" for n in range(start, start + count)
        )
        # The names go in the ledger first, so a crash here can never hide a machine.
        self.record(
            EntryType.NODE_REQUESTED,
            {
                "names": names,
                "gpus": size,
                "hourly_usd": lease.hourly(size) if lease else 0.0,
                "lease_ends": ends,
                "replacement": replacement,
            },
        )
        self._ask(names, size)

    def _wait_for_stock(self, active: list[NodeInfo]) -> None:
        now, target = time.monotonic(), self.run.target
        dry = now - (self._dry_since or now)
        sizes = ", ".join(str(size) for size in self._sold_out)
        what = f"{target.node.gpu or 'machines'} with {sizes} GPUs" if any(target.sizes) else ""
        text = f"nothing in stock ({what or 'no machines'})"
        if dry < target.wait_for_stock:
            again = min(until for until, _ in self._sold_out.values()) - now
            again = max(1, round(again))
            self._note = f"{text}, trying again in {again}s. Last answer: {self._last_refusal}"
            return
        self._no_more_coming = True
        if not active:
            waited = format_duration(target.wait_for_stock)
            self._give_up(f"{text} for {waited}. Last answer: {self._last_refusal}")

    def _give_up(self, reason: str) -> None:
        self.record(EntryType.BUDGET_DRAIN, {"reason": reason})

    # Money

    def _lease(self) -> Lease | None:
        lease, cap = self.run.target.lease, self.run.submission.max_usd
        if lease is None or cap is None or cap >= lease.max_budget_usd:
            return lease
        return lease.model_copy(update={"max_budget_usd": cap})

    def _hourly(self) -> float:
        return sum(node.hourly_usd for node in self.run.live_nodes())

    def _watch_money(self, now: float) -> None:
        lease, ends = self._lease(), self.run.lease_ends
        if lease is None or ends is None or self.run.draining or self.run.settled:
            return
        action = next_action(
            lease,
            spent_usd=self.run.spent(now),
            hourly_usd=self._hourly(),
            seconds_left=ends - now,
            drain_seconds=min(180.0, max(3.0, lease.length * 0.15)),
            warned=self.run.warned,
        )
        if action is BudgetAction.RENEW:
            self.record(EntryType.LEASE_RENEWED, {"lease_ends": ends + lease.length})
            for session in self._sessions.values():
                session.do("renew", {"seconds": ends + lease.length - now})
        elif action is BudgetAction.WARN:
            self.record(EntryType.BUDGET_WARNING, {"spent_usd": self.run.spent(now)})
        elif action is BudgetAction.DRAIN:
            tight = not can_afford(lease, self.run.spent(now), self._hourly(), 180)
            reason = "the budget is used up" if tight else "the lease is ending"
            self.record(EntryType.BUDGET_DRAIN, {"reason": reason})
            grace = min(120.0, lease.length * 0.1)
            for session in self._sessions.values():
                session.do("stop_all", {"reason": "budget", "grace": grace, "checkpoint": True})

    # Jobs

    def _usable(self) -> dict[str, NodeInfo]:
        return {
            node.name: node
            for node in self.run.nodes.values()
            if node.usable
            and node.name not in self._lacking
            and node.name in self._sessions
            and self._sessions[node.name].healthy
        }

    def _chain_lengths(self) -> dict[str, int]:
        """Return each job's timeout plus the longest chain of jobs that waits for it."""
        longest: dict[str, int] = {}
        children: dict[str, list[str]] = {}
        for state in self.run.jobs.values():
            for parent in state.job.parents:
                children.setdefault(parent.job_id, []).append(state.job.id)

        def visit(job_id: str) -> int:
            if job_id not in longest:
                after = max((visit(child) for child in children.get(job_id, [])), default=0)
                longest[job_id] = self.run.jobs[job_id].job.timeout + after
            return longest[job_id]

        for job_id in reversed(list(self.run.jobs)):
            visit(job_id)
        return longest

    def _ready(self) -> list[JobState]:
        jobs = self.run.jobs
        ready = [
            state
            for state in jobs.values()
            if state.status is JobStatus.WAITING
            and all(jobs[p.job_id].status is JobStatus.DONE for p in state.job.parents)
        ]
        if self.run.mode is Mode.CONFIRM:
            # Plan order puts all arms of a seed side by side, so time affects them equally.
            return sorted(ready, key=lambda s: self._order.get(s.job.id, 1 << 30))
        return sorted(
            ready,
            key=lambda s: (
                -self._deadline_cost.get(s.job.id, 0),
                self._order.get(s.job.id, 1 << 30),
            ),
        )

    def _cancel_blocked(self) -> None:
        dead = (JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.MISSING)
        for state in self.run.jobs.values():
            if state.status is not JobStatus.WAITING:
                continue
            for parent in state.job.parents:
                source = self.run.jobs[parent.job_id]
                if source.status in dead:
                    self.record(
                        EntryType.JOB_CANCELLED,
                        {
                            "job_id": state.job.id,
                            "reason": f"{parent.key} did not finish",
                            "blocked_by": parent.job_id,
                            "missing": source.status is JobStatus.MISSING,
                        },
                    )
                    break

    def _running(self) -> list[Running]:
        active = [
            Running(state.job.resources, state.exclusive, state.places)
            for state in self.run.jobs.values()
            if state.status is JobStatus.RUNNING
        ]
        return active + list(self._ending.values())

    def _schedule(self) -> None:
        nodes = self._usable()
        if not nodes:
            return
        running = self._running()
        loads = {n.name: load_of(n.name, n.shape or NodeShape(), running) for n in nodes.values()}
        everyone = len(nodes) >= len([n for n in self.run.live_nodes()])
        for state in self._ready():
            need = state.job.resources
            places = place(
                need,
                loads,
                exclusive=state.exclusive,
                avoid=state.faulty,
                models=self._pair_models(state.job, nodes),
            )
            if places is None:
                empty = [NodeShape() if n.shape is None else n.shape for n in nodes.values()]
                fitting = sum(shape.fits(need) for shape in empty)
                if fitting < need.nodes and everyone and self._no_more_coming:
                    text = f"no machine here can hold it: it needs {_words(need)}"
                    self.record(
                        EntryType.JOB_FAILED,
                        {"job_id": state.job.id, "kind": "preflight", "message": text},
                    )
                elif need.nodes > 1 and fitting >= need.nodes:
                    # Hold everything else back, or small jobs would keep it waiting forever.
                    return
                continue
            attempt = state.attempt + 1
            self.record(
                EntryType.ATTEMPT_STARTED,
                {
                    "job_id": state.job.id,
                    "attempt": attempt,
                    "places": [p.model_dump(mode="json") for p in places],
                    "resumed_from": state.checkpoint["step"] if state.checkpoint else None,
                    "gpu_model": (nodes[places[0].node].shape or NodeShape()).gpu_model,
                },
            )
            if state.job.datasets:
                read = [d.model_dump(mode="json") for d in state.job.datasets]
                self.record(
                    EntryType.DATA_READ,
                    {"job_id": state.job.id, "attempt": attempt, "datasets": read},
                )
            for rank in range(len(places)):
                self._send(state, rank)
            running = self._running()
            for spot in places:
                shape = nodes[spot.node].shape or NodeShape()
                loads[spot.node] = load_of(spot.node, shape, running)

    def _pair_models(self, job: Job, nodes: Mapping[str, NodeInfo]) -> set[str] | None:
        """Keep every arm of a seed on one GPU model, while such a machine exists."""
        if job.arm is None or not job.resources.gpus:
            return None
        used: set[str] = set()
        for other in self.run.jobs.values():
            if other.job.seed == job.seed and other.job.stage == job.stage and other.places:
                shape = self.run.nodes[other.places[0].node].shape
                used.add((shape.gpu_model if shape else None) or "")
            elif other.job.seed == job.seed and other.job.stage == job.stage and other.result:
                used.add(other.result.get("gpu_model") or "")
        here = {(n.shape.gpu_model if n.shape else None) or "" for n in nodes.values()}
        return (used & here) or None

    def _send(self, state: JobState, rank: int) -> None:
        spot = state.places[rank]
        session = self._sessions.get(spot.node)
        if session is None:
            return
        try:
            order = self._orders.build(self.run, state, spot, rank)
        except (OSError, ValueError, KeyError) as exc:
            self._attempt_failed(state, FailureKind.TRANSFER, str(exc), "", [])
            return
        session.do("run", order.model_dump(mode="json"), self._orders.needs(order))

    # News from agents

    def _hear(self) -> None:
        for name, session in list(self._sessions.items()):
            latest = 0
            for heard in session.take():
                if heard.refused is not None:
                    self._refused(session, heard.refused.op, heard.refused.args)
                elif heard.event is not None:
                    self._handle(session, heard.event, heard.outcome)
                    latest = heard.event.seq
            if latest:
                self._tools.ledger.set_cursor(name, latest)

    def _refused(self, session: NodeSession, op: str, args: Mapping[str, Any]) -> None:
        state = self.run.jobs.get(args.get("job_id", ""))
        if op == "run" and state and state.attempt == args["attempt"]:
            text = "the machine would not take the job"
            self._attempt_failed(state, FailureKind.NODE_LOST, text, "", [session.name])

    def _handle(self, session: NodeSession, event: AgentEvent, outcome: dict[str, Any]) -> None:
        name = session.name
        if event.type == "prepared":
            self._prepared(session, event)
            return
        if event.type == "compiled_saved":
            ref = self._programs.merge(event.data["key"], blob(event.data["blob"]))
            data = {"key": event.data["key"], "blob": ref.model_dump(mode="json"), "node": name}
            self.record(EntryType.COMPILED_SAVED, data)
            return
        if event.job_id is None or event.attempt is None:
            return
        if event.type == "compiled" and event.data["new_files"] and session.hello:
            self._programs.ask(self._program_key(session.hello), name)
        if event.type == "log":
            self._tools.ledger.append_log(
                self.run.id, event.job_id, event.attempt, event.data["text"]
            )
            return
        state = self.run.jobs.get(event.job_id)
        if state is None:
            return
        if event.type in ("finished", "failed"):
            self._ending.pop((name, event.job_id, event.attempt), None)
        facts = {"job_id": event.job_id, "attempt": event.attempt}
        if event.type == "metrics":
            if event.seq > self.run.metric_marks.get(name, 0):
                points = event.data["points"]
                self.record(
                    EntryType.METRICS, {**facts, "points": points, "node": name, "event": event.seq}
                )
            return
        if event.type == "data_opened":
            self.record(EntryType.DATA_READ, {**facts, "opened": event.data["sha256"]})
            return
        # An answer from an attempt that was already replaced must not count.
        if state.attempt != event.attempt or state.status is not JobStatus.RUNNING:
            return
        if event.type == "checkpoint":
            ref = blob(event.data["blob"]).model_dump(mode="json")
            self.record(EntryType.CHECKPOINT, {**facts, "step": event.data["step"], "blob": ref})
        elif event.type == "failed":
            self._failed(state, session, event)
        elif event.type == "finished":
            self._finished(state, session, event, outcome)

    def _failed(self, state: JobState, session: NodeSession, event: AgentEvent) -> None:
        data = event.data
        kind = FailureKind(data["kind"])
        if state.status is not JobStatus.RUNNING:
            return
        self._attempt_failed(
            state,
            kind,
            data["message"],
            data.get("traceback", ""),
            [session.name],
            usage=data.get("usage"),
            log=data.get("log"),
        )
        session.do("release", {"job_id": state.job.id, "attempt": event.attempt})
        node = self.run.nodes[session.name]
        if node.usable and node.strikes >= 2:
            text = f"{node.strikes} jobs in a row failed because of this machine: {data['message']}"
            self._retire(EntryType.NODE_QUARANTINED, session.name, text)

    def _attempt_failed(
        self,
        state: JobState,
        kind: FailureKind,
        message: str,
        traceback: str,
        nodes: list[str],
        **extra: Any,
    ) -> None:
        job, attempt, places = state.job, state.attempt, state.places
        decision = decide(
            kind,
            Attempt(
                retries_used=state.retries_used,
                retries_allowed=self.run.target.retries,
                was_sharing_gpu=state.shared,
                had_exclusive_try=state.exclusive,
                new_checkpoint=state.checkpoint_attempt == attempt,
                infra_restarts=state.infra_restarts,
            ),
        )
        faulty = {*state.faulty, *(nodes if kind is FailureKind.NODE_FAULT else [])}
        if kind is FailureKind.NODE_FAULT and len(faulty) >= _MAX_FAULTY_MACHINES:
            decision = Decision(retry=False, reason=f"it failed this way on {len(faulty)} machines")
        self.record(
            EntryType.ATTEMPT_FAILED,
            {
                "job_id": job.id,
                "attempt": attempt,
                "kind": kind.value,
                "message": message,
                "traceback": traceback,
                "nodes": nodes,
                "retry": decision.retry,
                "uses_retry": decision.uses_retry,
                "exclusive": decision.exclusive,
                "blames_machine": kind.blames_machine or kind is FailureKind.TRANSFER,
                "reason": decision.reason,
                **extra,
            },
        )
        # Other ranks of a wide job may still be running, and hold their GPUs until they stop.
        for spot in places:
            if spot.node not in nodes and spot.node in self._sessions:
                self._ending[(spot.node, job.id, attempt)] = Running(
                    job.resources, state.exclusive, (spot,)
                )
                stop = {"job_id": job.id, "attempt": attempt, "reason": "node_lost", "grace": 0}
                self._sessions[spot.node].do("stop", stop)
        if decision.retry and not (self.run.cancelled or self.run.draining):
            return
        facts = {"job_id": job.id, "kind": kind.value, "message": message, "traceback": traceback}
        if kind in (FailureKind.BUDGET, FailureKind.CANCELLED) or decision.retry:
            missing = kind is not FailureKind.CANCELLED and not self.run.cancelled
            reason = self.run.draining or self.run.cancelled or message
            self.record(EntryType.JOB_CANCELLED, {**facts, "reason": reason, "missing": missing})
        else:
            self.record(EntryType.JOB_FAILED, {**facts, "reason": decision.reason, **extra})

    def _save(self, event: AgentEvent) -> dict[str, Any]:
        """Check and commit a result. Runs on the machine's own thread."""
        state = self.run.jobs.get(event.job_id or "")
        if state is None:
            return {"error": "unknown job"}
        parents = []
        for parent in state.job.parents:
            result = self.run.jobs[parent.job_id].result
            if result is not None:
                parents.append((parent.job_id, result["commit"]))
        commit = Commit(
            job_id=state.job.id,
            job_key=state.job.key,
            attempt=event.attempt or 1,
            record=blob(event.data["record"]),
            outputs={name: blob(item) for name, item in event.data["outputs"].items()},
            parents=tuple(parents),
            provenance={"run": self.run.id, "time": event.time},
        )
        try:
            outcome = self._commits.save(commit)
        except OSError as exc:
            return {"error": str(exc)}
        kept = self._commits.load(commit.job_id) or commit
        return {
            "outcome": outcome.value,
            "commit": kept.digest(),
            "other": commit.digest(),
            "values": self._numbers(kept),
        }

    def _numbers(self, commit: Commit) -> dict[str, float]:
        return numbers(json.loads(self._tools.blobs.read(commit.record.sha256)))

    def _finished(
        self, state: JobState, session: NodeSession, event: AgentEvent, outcome: dict[str, Any]
    ) -> None:
        rank = next(i for i, spot in enumerate(state.places) if spot.node == session.name)
        if outcome.get("error"):
            self._attempt_failed(state, FailureKind.TRANSFER, outcome["error"], "", [])
            return
        if len(state.places) > 1:
            self.record(
                EntryType.RANK_DONE,
                {
                    "job_id": state.job.id,
                    "attempt": event.attempt,
                    "rank": rank,
                    "event": event.data,
                    "outcome": outcome,
                },
            )
            if len(state.ranks_done) < len(state.places):
                return
            main = state.ranks_done[0]
            data, outcome = main["event"], main["outcome"]
        else:
            data = event.data
        places = state.places
        shape = self.run.nodes[places[0].node].shape
        if outcome["outcome"] == CommitOutcome.DIFFERENT.value:
            self.record(
                EntryType.NONDETERMINISM,
                {"job_id": state.job.id, "kept": outcome["commit"], "other": outcome["other"]},
            )
        self.record(
            EntryType.JOB_DONE,
            {
                "job_id": state.job.id,
                "attempt": event.attempt,
                "commit": outcome["commit"],
                "record": blob(data["record"]).model_dump(mode="json"),
                "outputs": {
                    name: blob(item).model_dump(mode="json")
                    for name, item in data["outputs"].items()
                },
                "values": outcome["values"],
                "usage": data["usage"],
                "log": blob(data["log"]).model_dump(mode="json") if data.get("log") else None,
                "gpu_model": shape.gpu_model if shape else None,
                "nodes": [spot.node for spot in places],
            },
        )
        # Only now is it safe to delete the job's folder.
        for spot in places:
            if spot.node in self._sessions:
                done = {"job_id": state.job.id, "attempt": event.attempt}
                self._sessions[spot.node].do("release", done)

    # Requests from people

    def give_secrets(self) -> None:
        """Hand the run's secrets to every machine it already has."""
        names = self.run.document.secrets.names
        known = self._tools.vault.get(self.run.id, names)
        for session in self._sessions.values():
            session.do("secrets", known)
        if len(known) == len(names):
            self._lacking.clear()

    def cancel(self, job_ids: Iterable[str], reason: str, actor: Actor) -> None:
        """Stop chosen jobs, or the whole run when none are named."""
        chosen = list(job_ids)
        self.record(EntryType.CANCEL_REQUESTED, {"jobs": chosen, "reason": reason}, actor)
        for state in self.run.jobs.values():
            if chosen and state.job.id not in chosen:
                continue
            if state.status is JobStatus.RUNNING:
                for spot in state.places:
                    if spot.node in self._sessions:
                        order = {"job_id": state.job.id, "attempt": state.attempt}
                        self._sessions[spot.node].do(
                            "stop", {**order, "reason": "cancelled", "grace": 5}
                        )
            elif state.status is JobStatus.WAITING:
                self.record(EntryType.JOB_CANCELLED, {"job_id": state.job.id, "reason": reason})

    def add_jobs(self, jobs: Iterable[Job], because: Iterable[str], actor: Actor) -> list[str]:
        """Grow the plan. Existing jobs never change."""
        if not self.run.active or self.run.settled:
            raise RefusedError("this run has already finished")
        before = Plan(
            jobs=tuple(s.job for s in self.run.jobs.values()), fixed=self.run.submission.plan.fixed
        )
        return self._extend(before, jobs, because, actor)

    def _extend(
        self, before: Plan, jobs: Iterable[Job], because: Iterable[str], actor: Actor
    ) -> list[str]:
        after = before.extend(jobs)
        fresh = after.jobs[len(before.jobs) :]
        if fresh:
            self.record(
                EntryType.JOBS_ADDED,
                {"jobs": [job.model_dump(mode="json") for job in fresh], "because": list(because)},
                actor,
            )
            self._order = {job_id: index for index, job_id in enumerate(self.run.jobs)}
            self._deadline_cost = self._chain_lengths()
            self.reuse()
        return [job.id for job in fresh]

    def _look_further(self) -> None:
        """Let a search add trials and stop poor ones."""
        if self.run.draining or self.run.cancelled:
            return
        if self._driver is None:
            if self._search_problem and not self.run.settled:
                self._give_up(self._search_problem)
            return
        try:
            wish, actor = self._driver.next(self.run.jobs, self.run.curves), _SEARCH
        except Exception as exc:  # The method can be anybody's code.
            self._give_up(f"the search failed: {exc}")
            return
        asked = [job_id for job_id in wish.stop if job_id not in self._stopped]
        if asked:
            self._stopped.update(asked)
            self.cancel(asked, "worse than most other trials at the same step", actor)
        if wish.jobs:
            before = Plan(jobs=tuple(state.job for state in self.run.jobs.values()))
            self._extend(before, wish.jobs, wish.because, actor)

    def reuse(self) -> None:
        """Skip jobs whose result is already saved, and find checkpoints to resume from."""
        if self.run.submission.purpose == "smoke":
            return  # The point is to measure, so everything runs.
        for state in self.run.jobs.values():
            if state.status is not JobStatus.WAITING or state.attempt:
                continue
            commit = self._commits.reusable(state.job.id)
            if commit is None:
                continue
            self.record(
                EntryType.JOB_REUSED,
                {
                    "job_id": state.job.id,
                    "commit": commit.digest(),
                    "record": commit.record.model_dump(mode="json"),
                    "outputs": {n: r.model_dump(mode="json") for n, r in commit.outputs.items()},
                    "values": self._numbers(commit),
                    "from_run": commit.provenance.get("run"),
                    "gpu_model": None,
                },
            )

    # Finishing

    def _settle(self, now: float) -> None:
        run = self.run
        if (run.draining or run.cancelled) and not any(
            s.status is JobStatus.RUNNING for s in run.jobs.values()
        ):
            for state in run.jobs.values():
                if state.status is JobStatus.WAITING:
                    self.record(
                        EntryType.JOB_CANCELLED,
                        {
                            "job_id": state.job.id,
                            "reason": run.cancelled or run.draining,
                            "missing": not run.cancelled,
                        },
                    )
        if not run.settled:
            for node in run.live_nodes():
                if node.status is NodeStatus.RETIRED:
                    self._release(node.name)
            return
        for node in run.live_nodes():
            self._release_finished(node)
        if run.live_nodes() or self._asking:
            return
        counts = {status: 0 for status in JobStatus}
        for state in run.jobs.values():
            counts[state.status] += 1
        # In a search a failed or stopped trial is an answer, not a problem.
        searched = self._driver is not None and counts[JobStatus.DONE] > 0
        whole = not (run.cancelled or run.draining)
        if counts[JobStatus.DONE] == len(run.jobs) or (searched and whole):
            outcome = "done"
        elif run.cancelled:
            outcome = "cancelled" if not run.preflight_failed else "failed"
        elif counts[JobStatus.MISSING]:
            outcome = "stopped"
        else:
            outcome = "failed" if counts[JobStatus.FAILED] else "cancelled"
        self.record(
            EntryType.RUN_FINISHED,
            {
                "outcome": outcome,
                "reason": run.cancelled or run.draining,
                "counts": {status.value: count for status, count in counts.items()},
                "spent_usd": run.spent(now),
            },
        )

    def _release_finished(self, node: NodeInfo) -> None:
        if node.status is not NodeStatus.RETIRED:
            node.status = NodeStatus.RETIRED
        self._release(node.name)


def usable_sizes(target: Target, needs: Iterable[Resources]) -> tuple[int, ...]:
    """Drop machine sizes that could not hold every job."""
    needs = list(needs)
    gpus = max((need.gpus for need in needs), default=0)
    machines = max((need.nodes for need in needs), default=1)
    return tuple(s for s in target.sizes if s >= gpus and target.count // max(1, s) >= machines)


def _words(need: Resources) -> str:
    parts = [f"{need.cpus} CPUs"]
    if need.gpus:
        parts.append(f"{need.gpus} GPUs")
    if need.vram_gb:
        parts.append(f"{need.vram_gb:g} GB of GPU memory")
    if need.memory_gb:
        parts.append(f"{need.memory_gb:g} GB of memory")
    text = ", ".join(parts)
    return f"{need.nodes} machines with {text} each" if need.nodes > 1 else text


class Coordinator:
    """Runs every active run and answers requests. Safe to call from several threads."""

    def __init__(self, tools: Tools, settings: Settings, *, epoch: int) -> None:
        """Rebuild the state from the ledger and take charge."""
        self.tools = tools
        self.settings = settings
        self.epoch = epoch
        self._lock = threading.RLock()
        self._changed = threading.Event()
        tools.ledger.append(EntryType.COORDINATOR_STARTED, {"epoch": epoch})
        self.runs = rebuild(tools.ledger.entries())
        self._programs = CompiledPrograms(tools.blobs, settings.copy_programs_every)
        for entry in tools.ledger.entries(types=[EntryType.COMPILED_SAVED]):
            self._programs.known[entry.data["key"]] = blob(entry.data["blob"])
        self._keepers = {
            run.id: RunKeeper(run, tools, settings, epoch, self._programs, resumed=True)
            for run in self.runs.values()
            if run.active
        }

    def submit(self, submission: Submission, secrets: Mapping[str, str] | None = None) -> str:
        """Start a run. The same request ID always returns the same run."""
        with self._lock:
            for run in self.runs.values():
                if run.submission.request_id == submission.request_id:
                    return run.id
            self._check(submission)
            number = len(self.runs) + 1
            run_id = f"r{number}-{submission.plan.digest()[:6]}"
            self.tools.vault.put(run_id, secrets or {})
            entry = self.tools.ledger.append(
                EntryType.RUN_SUBMITTED,
                {"submission": submission.model_dump(mode="json")},
                study=submission.document.study.name,
                run=run_id,
                actor=submission.actor,
            )
            run = RunState.begin(entry)
            self.runs[run_id] = run
            keeper = RunKeeper(run, self.tools, self.settings, self.epoch, self._programs)
            keeper.reuse()
            self._find_checkpoints(run)
            self._keepers[run_id] = keeper
            self._changed.set()
            return run_id

    def _check(self, submission: Submission) -> None:
        traits = self.tools.provider(submission.target).protections(submission.target)
        if traits.paid and submission.target.lease is None:
            raise RefusedError("this target costs money, so it needs a [lease] with a budget")
        if submission.target.isolation == "enforced" and not traits.enforces_isolation:
            raise RefusedError("this target cannot block network access, so use 'declared'")
        target, needs = submission.target, [job.resources for job in submission.plan.jobs]
        if target.total_gpus and not usable_sizes(target, needs):
            raise RefusedError("none of this target's shapes can hold every job in the study")
        for job in submission.plan.jobs:
            for data in job.datasets:
                if data.sealed and submission.mode is not Mode.CONFIRM:
                    self.tools.ledger.append(
                        EntryType.REFUSED,
                        {"what": "open sealed data", "dataset": data.name, "job": job.key},
                        study=submission.document.study.name,
                        actor=submission.actor,
                    )
                    raise RefusedError(
                        f"dataset {data.name!r} is sealed. Only a confirm run may open it"
                    )

    def _find_checkpoints(self, run: RunState) -> None:
        """Resume work an earlier run left unfinished, if its checkpoint still exists."""
        for other in self.runs.values():
            if other is run:
                continue
            for job_id, state in other.jobs.items():
                mine = run.jobs.get(job_id)
                if mine is None or mine.status is JobStatus.DONE or state.checkpoint is None:
                    continue
                if self.tools.blobs.has(state.checkpoint["blob"]["sha256"]):
                    data = {**state.checkpoint, "attempt": 0, "from_run": other.id}
                    self._keepers_record(run, EntryType.CHECKPOINT, data)

    def _keepers_record(self, run: RunState, type: EntryType, data: dict[str, Any]) -> None:
        entry = self.tools.ledger.append(
            type, plain(data), study=run.document.study.name, run=run.id
        )
        run.apply(entry)

    def cancel(self, run_id: str, jobs: Iterable[str], reason: str, actor: Actor) -> None:
        """Stop a run or some of its jobs."""
        with self._lock:
            self._keeper(run_id).cancel(jobs, reason, actor)
            self._changed.set()

    def add_jobs(
        self, run_id: str, jobs: Iterable[Job], because: Iterable[str], actor: Actor
    ) -> list[str]:
        """Add jobs to a running plan."""
        with self._lock:
            return self._keeper(run_id).add_jobs(jobs, because, actor)

    def note_fact(self, run_id: str, type: EntryType, data: dict[str, Any], actor: Actor) -> None:
        """Add a fact about an active run, in order with its other entries."""
        with self._lock:
            self._keeper(run_id).record(type, data, actor)

    def give_secrets(self, run_id: str, values: Mapping[str, str]) -> None:
        """Take secret values for a run and pass them to its machines."""
        with self._lock:
            self.tools.vault.put(run_id, values)
            if run_id in self._keepers:
                self._keepers[run_id].give_secrets()

    def _keeper(self, run_id: str) -> RunKeeper:
        if run_id not in self.runs:
            raise RefusedError(f"there is no run {run_id!r}")
        if run_id not in self._keepers:
            raise RefusedError(f"run {run_id} has already finished")
        return self._keepers[run_id]

    def note(self, run_id: str) -> str:
        """What a run is waiting for."""
        keeper = self._keepers.get(run_id)
        return keeper.note if keeper else ""

    def tick(self) -> bool:
        """Do one round for every run. Returns whether any run is still active."""
        with self._lock:
            for run_id, keeper in list(self._keepers.items()):
                keeper.step()
                if not keeper.run.active:
                    keeper.close()
                    del self._keepers[run_id]
            return bool(self._keepers)

    def wait(self, seconds: float) -> None:
        """Sleep between rounds, waking early for a new request."""
        self._changed.wait(seconds)
        self._changed.clear()

    def close(self) -> None:
        """Stop giving orders. Agents finish their work alone."""
        with self._lock:
            for keeper in self._keepers.values():
                keeper.close()

    @property
    def lock(self) -> threading.RLock:
        """Held while reading state from another thread."""
        return self._lock
