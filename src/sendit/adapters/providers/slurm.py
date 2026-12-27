"""Machines borrowed from a Slurm queue. Each one is its own Slurm job."""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from ...domain.primitives import DomainModel, tuples
from ...domain.target import Target
from ...ports.nodes import (
    NodeReport,
    NodeRequest,
    NodeState,
    NotCreatedError,
    Offer,
    Protections,
)
from ..agent.remote import (
    HOME,
    INSTALL_UV,
    UV_PATH,
    Reach,
    UnreachableError,
    own_machine,
    put_agent,
)
from .common import hard_stop_seconds

_WAITING = {"PENDING", "CONFIGURING", "REQUEUED", "SUSPENDED", "RESV_DEL_HOLD", "REQUEUE_HOLD"}
_FULL = re.compile(r"limit|QOSMax|AssocMax|temporarily", re.IGNORECASE)


class SlurmOptions(DomainModel):
    """The `[options]` table of a Slurm target."""

    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    gpu_type: str | None = None
    sbatch: tuple[str, ...] = ()
    scratch: str = "/tmp"  # noqa: S108
    hours: float = 24.0


class SlurmProvider:
    """Queues one job per machine. Each job runs our agent until its lease ends.

    Slurm commands run on the login machine, over SSH. Without one they run on this computer.
    The home folder must be shared between the login machine and the others.
    """

    def __init__(
        self,
        credential: str | None,
        state: Path,
        *,
        login: str | None = None,
        ssh: str = "ssh",
    ) -> None:
        """Remember how to reach the login machine."""
        self._credential = credential
        self._state = state
        self._login = login
        self._ssh = ssh
        self._checks: dict[str, Future[str]] = {}
        self._pool = ThreadPoolExecutor(8, thread_name_prefix="slurm")

    def protections(self, target: Target) -> Protections:
        """Slurm ends each job at its time limit, whatever happens to us."""
        del target
        return Protections(
            paid=False,
            provider_timer=True,
            provider_timer_note="Slurm ends each job at its time limit",
        )

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """A queue has no price. How long it takes is not known in advance."""
        return tuple(Offer(gpus=gpus, detail="waits in the queue") for gpus in target.sizes)

    def _reach(self) -> Reach:
        if self._login is None:
            return Reach(("bash", "-c"))
        return own_machine(self._login, self._credential, state=self._state, program=self._ssh)

    def request(self, request: NodeRequest) -> None:
        """Queue a job for each name.

        Raises:
            NotCreatedError: Gives a reason for each job Slurm did not accept.
        """
        options = SlurmOptions.model_validate(tuples(request.target.options))
        if request.environment.image:
            raise ValueError("Slurm machines cannot use environment.image. Use environment.lock")
        reach = self._reach()
        there = {name for name, *_ in self._queue(reach)}
        put_agent(reach)
        if request.environment.lock is not None:
            # Machines in the queue often have no internet, so this happens on the login machine.
            reach.run(INSTALL_UV, timeout=600)
        refused: dict[str, str] = {}
        full: dict[str, str] = {}
        for name in request.names:
            if name in there:
                continue
            words = shlex.join(self._sbatch(name, request, options))
            script = shlex.quote(_script(name, request, options))
            try:
                # The name is looked up again in the same command, so that asking twice at
                # the same moment is unlikely to queue it twice.
                look = f"squeue -h --me -n {shlex.quote(name)} -o %i"
                reach.run(f'[ -n "$({look})" ] || printf %s {script} | {words}')
            except UnreachableError as exc:
                (full if _FULL.search(str(exc)) else refused)[name] = str(exc)
        if refused or full:
            raise NotCreatedError(refused, full)

    @staticmethod
    def _sbatch(name: str, request: NodeRequest, options: SlurmOptions) -> list[str]:
        target, node = request.target, request.target.node
        leased = target.lease is not None
        seconds = hard_stop_seconds(target, request.lease_seconds) if leased else 0
        minutes = math.ceil(seconds / 60) if leased else math.ceil(options.hours * 60)
        words = ["sbatch", "--parsable", f"--job-name={name}", "--nodes=1", "--ntasks=1"]
        # A job that Slurm restarts by itself would come back as a machine nobody expects.
        words += ["--no-requeue", f"--time={minutes}", "--output=/dev/null"]
        if node.gpus:
            kind = (node.gpu or "").lower() if options.gpu_type is None else options.gpu_type
            words.append(f"--gpus-per-node={f'{kind}:' if kind else ''}{node.gpus}")
        if node.cpus:
            words.append(f"--cpus-per-task={node.cpus}")
        if node.memory_gb:
            words.append(f"--mem={math.ceil(node.memory_gb * 1024)}M")
        for option in ("partition", "account", "qos"):
            if value := getattr(options, option):
                words.append(f"--{option}={value}")
        return [*words, *options.sbatch]

    def _queue(self, reach: Reach) -> list[tuple[str, str, str, str, str]]:
        """List our jobs as name, number, state, machine and reason."""
        text = reach.run('squeue -h --me -o "%j|%i|%T|%N|%r"')
        rows = (line.strip().split("|", 4) for line in text.splitlines())
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows if len(r) == 5]

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on jobs. One that left the queue counts as gone."""
        found = {}
        reach = self._reach()
        for row in self._queue(reach):
            if row[0] in names:
                found[row[0]] = self._describe(reach, row)
        return found

    def _describe(self, reach: Reach, row: tuple[str, str, str, str, str]) -> NodeReport:
        report = _report(row)
        name, number, state = row[:3]
        if state != "RUNNING":
            return report
        # A step inside the job reaches its machine, even when SSH to it is not allowed.
        step = f"srun --jobid={number} --overlap --ntasks=1 --quiet "
        inside = Reach(reach.words, encoded=True, via=step)
        folder = f'"$(cat {_place(name)})"'
        agent = f"{HOME}/bin/sendit-agent"
        check = self._checks.get(name)
        if check is None or (check.done() and check.exception() is not None):
            again = f"{agent} status --dir {folder}"
            self._checks[name] = self._pool.submit(inside.run, again, timeout=60)
            return report.model_copy(update={"detail": "waiting for its agent"})
        if not check.done():
            return report.model_copy(update={"detail": "waiting for its agent"})
        connect = inside.command(f"exec {agent} connect --dir {folder}")
        return report.model_copy(update={"state": NodeState.READY, "connect": connect})

    def release(self, names: Sequence[str]) -> None:
        """Cancel jobs, whether they run or still wait."""
        wanted = set(names)
        reach = self._reach()
        for row in self._queue(reach):
            if row[0] in wanted:
                # Without `--full` the batch script would not hear about it.
                reach.run(f"scancel --full {shlex.quote(row[1])}")
        for name in names:
            self._checks.pop(name, None)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List every job in the queue under our names."""
        return [_report(row) for row in self._queue(self._reach()) if row[0].startswith(prefix)]


def _place(name: str) -> str:
    return f"{HOME}/slurm/{name}"


def _script(name: str, request: NodeRequest, options: SlurmOptions) -> str:
    leased = request.target.lease is not None
    seconds = request.lease_seconds if leased else options.hours * 3600
    # The agent's files stay on the machine's own disk, because its socket needs that.
    # The shared home folder only holds a note that says where they are.
    return f"""#!/bin/bash
place="{_place(name)}"
folder=$(mktemp -d {shlex.quote(options.scratch)}/sendit.XXXXXX) || exit 1
mkdir -p "$(dirname "$place")" && printf %s "$folder" > "$place"
{UV_PATH}
{HOME}/bin/sendit-agent serve --dir "$folder" --node {shlex.quote(name)} --lease {seconds:.0f} &
agent=$!
trap 'kill $agent 2>/dev/null' TERM INT
wait $agent
wait $agent
rm -rf "$folder" "$place"
"""


def _report(row: tuple[str, str, str, str, str]) -> NodeReport:
    name, number, state, machine, reason = row
    text = f"Slurm says {state.lower()}"
    if state in _WAITING and reason not in ("", "None"):
        text += f": {reason}"
    known = state in _WAITING or state in ("RUNNING", "COMPLETING")
    return NodeReport(
        name=name,
        state=NodeState.PENDING if known else NodeState.FAILED,
        hourly_usd=0.0,
        reference=number,
        address=machine or "127.0.0.1",
        detail=text,
    )
