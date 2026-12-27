"""Reaching a machine over a command such as `ssh`, and putting an agent on it."""

from __future__ import annotations

import hashlib
import shlex
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ...ports.nodes import NodeReport, NodeState
from .binary import agent_binary

HOME = "$HOME/.sendit"
_KEY_LOCK = threading.Lock()


class UnreachableError(ConnectionError):
    """A machine could not be reached, or a command on it failed."""


@dataclass(frozen=True)
class Reach:
    """How to run a shell command on one machine: these words, then the command."""

    words: tuple[str, ...]
    prelude: str = ""

    def command(self, script: str) -> tuple[str, ...]:
        """Return the full command line for a shell script on the machine."""
        if self.prelude:
            script = f"bash -c {shlex.quote(self.prelude + script)}"
        return (*self.words, script)

    def run(self, script: str, *, send: Path | None = None, timeout: float = 120) -> str:
        """Run a script there and return what it printed.

        Raises:
            UnreachableError: If the machine does not answer or the script fails.
        """
        try:
            if send is None:
                done = subprocess.run(
                    self.command(script), capture_output=True, stdin=subprocess.DEVNULL,
                    timeout=timeout,
                )  # fmt: skip
            else:
                with send.open("rb") as source:
                    done = subprocess.run(
                        self.command(script), capture_output=True, stdin=source, timeout=timeout
                    )
        except subprocess.TimeoutExpired as exc:
            raise UnreachableError("the machine did not answer in time") from exc
        if done.returncode != 0:
            text = done.stderr.decode(errors="replace").strip()
            raise UnreachableError(text[-600:] or f"exit code {done.returncode}")
        return done.stdout.decode(errors="replace")


def ssh_reach(
    host: str,
    port: int,
    user: str,
    *,
    known_hosts: Path,
    identity: Path | None = None,
    program: str = "ssh",
    prelude: str = "",
    jump: str | None = None,
) -> Reach:
    """Describe a machine reached over SSH.

    The host key is recorded at first contact and must match from then on.
    """
    known_hosts.parent.mkdir(parents=True, exist_ok=True)
    words = [program, "-T", "-p", str(port)]
    settings = [
        "BatchMode=yes",
        "StrictHostKeyChecking=accept-new",
        f'UserKnownHostsFile="{known_hosts}"',
        "ConnectTimeout=15",
        "ServerAliveInterval=15",
        "ServerAliveCountMax=3",
        "LogLevel=ERROR",
    ]
    if identity is not None:
        words += ["-i", str(identity)]
        settings.append("IdentitiesOnly=yes")
    for setting in settings:
        words += ["-o", setting]
    if jump:
        words += ["-J", jump]
    return Reach((*words, f"{user}@{host}"), prelude)


def make_key(path: Path) -> str:
    """Create an SSH key for sendit's own use, once, and return its public half."""
    public = path.with_name(path.name + ".pub")
    with _KEY_LOCK:
        if path.exists():
            return public.read_text().strip()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        command = ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "sendit", "-f", str(path)]
        subprocess.run(command, check=True, capture_output=True)
        return public.read_text().strip()


@dataclass(frozen=True)
class AgentStart:
    """What an agent is told when it starts."""

    lease_seconds: float
    on_expire: str = ""
    needs_uv: bool = False


@dataclass
class _Try:
    future: Future[None]
    began: float
    failures: int = 0
    next_at: float = 0.0
    problem: str = ""


@dataclass
class Installer:
    """Puts agents on machines in the background, so that asking for news never waits."""

    give_up_after: float = 600.0
    retry_every: float = 5.0
    _tries: dict[str, _Try] = field(default_factory=dict)
    _starts: dict[str, AgentStart] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _pool: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(8, thread_name_prefix="install")
    )

    def expect(self, name: str, start: AgentStart) -> None:
        """Remember how to start the agent on a machine that was just requested."""
        self._starts[name] = start

    def forget(self, name: str) -> None:
        """Drop what is known about a machine that is gone."""
        with self._lock:
            self._tries.pop(name, None)
            self._starts.pop(name, None)

    def report(self, report: NodeReport, reach: Reach) -> NodeReport:
        """Install the agent if needed, and say whether the machine is ready for work."""
        name, now = report.name, time.monotonic()
        with self._lock:
            state = self._tries.get(name)
            if state is None:
                state = _Try(self._begin(name, reach), now)
                self._tries[name] = state
            elif state.future.done() and (error := state.future.exception()):
                if state.next_at == 0.0:
                    state.failures += 1
                    state.problem = str(error)
                    state.next_at = now + self.retry_every
                elif now >= state.next_at:
                    state.future, state.next_at = self._begin(name, reach), 0.0
        if state.future.done() and state.future.exception() is None:
            connect = reach.command(f'{HOME}/bin/sendit-agent connect --dir "{folder(name)}"')
            return report.model_copy(update={"state": NodeState.READY, "connect": connect})
        if now - state.began > self.give_up_after:
            text = f"could not start the agent: {state.problem or 'no answer'}"
            return report.model_copy(update={"state": NodeState.FAILED, "detail": text})
        return report.model_copy(update={"state": NodeState.PENDING, "detail": state.problem})

    def _begin(self, name: str, reach: Reach) -> Future[None]:
        return self._pool.submit(install, reach, name, self._starts.get(name))


def folder(name: str) -> str:
    """Return where a machine keeps an agent's files, as the shell there sees it."""
    return f"{HOME}/nodes/{name}"


def install(
    reach: Reach,
    name: str,
    start: AgentStart | None,
    find: Callable[[str, str], Path] = agent_binary,
) -> None:
    """Copy the agent to a machine and start it. Doing this again changes nothing.

    Raises:
        UnreachableError: If the machine cannot be reached or the agent does not start.
    """
    where = folder(name)
    look = (
        f'{HOME}/bin/sendit-agent status --dir "{where}" >/dev/null 2>&1 && echo running; '
        f"uname -s; uname -m; cat {HOME}/bin/sha256 2>/dev/null || true"
    )
    words = reach.run(look).split()
    if words[:1] == ["running"]:
        return
    if start is None:
        raise UnreachableError("its agent is not running any more")
    if len(words) < 2:
        raise UnreachableError(f"unexpected answer: {' '.join(words)[:200]}")
    program = find(words[0], words[1])
    digest = hashlib.sha256(program.read_bytes()).hexdigest()
    if digest not in words[2:]:
        copy = (
            f"mkdir -p {HOME}/bin && cat > {HOME}/bin/.new-$$ && chmod 755 {HOME}/bin/.new-$$ && "
            f"mv {HOME}/bin/.new-$$ {HOME}/bin/sendit-agent && echo {digest} > {HOME}/bin/sha256"
        )
        reach.run(copy, send=program, timeout=600)
    if start.needs_uv:
        reach.run(_UV, timeout=600)
    options = f'--dir "{where}" --node {shlex.quote(name)} --lease {start.lease_seconds:.0f}'
    if start.on_expire:
        options += f" --on-expire {shlex.quote(start.on_expire)}"
    path = f'PATH="{HOME}/bin:$HOME/.local/bin:$PATH"'
    reach.run(f"{path} {HOME}/bin/sendit-agent start {options}")


# The environment is built with uv. Most images have pip or curl, and few have uv.
_UV = (
    f'export PATH="{HOME}/bin:$HOME/.local/bin:$PATH"; command -v uv >/dev/null || '
    "python3 -m pip install -q --user --break-system-packages uv >/dev/null 2>&1 || "
    "python3 -m pip install -q --user uv >/dev/null 2>&1 || "
    "curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; command -v uv >/dev/null || "
    '{ echo "could not install uv, which builds the Python environment" >&2; exit 1; }'
)
