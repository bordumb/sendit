"""A coordinator on a machine you already own, reached over SSH with no public port."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from ...domain.primitives import canonical_digest
from ...ports.hosts import Door, HostError, HostPlan, HostState
from ..agent.remote import INSTALL_UV, UV_PATH, UnreachableError, own_machine
from .package import build_package, unpack_script
from .registry import HostContext

_KEEPER = "sendit.adapters.hosts.keeper"


class SshHost:
    """Keeps a coordinator in one folder of a machine, watched by a small supervisor."""

    def __init__(self, context: HostContext) -> None:
        """Remember the machine. Nothing is contacted yet."""
        if not context.address:
            raise ValueError('[coordinator] host = "ssh" needs address = "user@machine"')
        self._address = context.address
        self._reach = own_machine(
            context.address,
            context.credential,
            state=context.folder,
            program=context.options.get("ssh", "ssh"),
        )
        self._folder = f"$HOME/.sendit/coordinators/{context.label}"
        self._shown = f"~/.sendit/coordinators/{context.label} on {context.address}"
        self._start_timeout = float(context.options.get("start_timeout", 90))

    def outline(self, plan: HostPlan) -> list[str]:
        """Say what will exist on the machine."""
        del plan
        return [
            f"the folder {self._shown}, with the ledger and the credentials below",
            "a background process there that nothing outside that machine can connect to",
            "uv, which installs Python packages, if the machine does not have it",
        ]

    def _run(self, script: str, *, send: Path | None = None, timeout: float = 120) -> str:
        try:
            return self._reach.run(f"{UV_PATH}; {script}", send=send, timeout=timeout)
        except UnreachableError as exc:
            raise HostError(f"{self._address}: {exc}") from exc

    def _keeper(self, action: str) -> str:
        here = self._folder
        return f'"{here}/current/venv/bin/python" -m {_KEEPER} {action} "{here}"'

    def _look(self) -> dict[str, Any]:
        missing = """echo '{"state": "missing"}'"""
        script = f'if [ -e "{self._folder}/current/ready" ]; then {self._keeper("status")}; '
        return json.loads(self._run(f"{script}else {missing}; fi"))

    def ensure(self, plan: HostPlan) -> None:
        """Send the code and settings if they changed, then make sure the coordinator runs."""
        system, machine = self._run("uname -s; uname -m").split()[-2:]
        package = build_package(system, machine)
        setup = plan.setup.model_dump(mode="json")
        secret = hashlib.sha256(json.dumps(plan.secrets, sort_keys=True).encode()).hexdigest()
        wanted = canonical_digest([setup, package.sha256, secret])
        found = self._look()
        if found["state"] == "running" and found["fingerprint"] == wanted:
            return
        app = f"app/{package.sha256[:16]}"
        self._run(INSTALL_UV, timeout=600)
        with tempfile.TemporaryDirectory(prefix="sendit-") as folder:
            archive = Path(folder) / "app.tar.gz"
            if "ready" not in self._run(f'ls "{self._folder}/{app}" 2>/dev/null || true').split():
                archive.write_bytes(package.data)
                there = f'"{self._folder}/new.tar.gz"'
                make = f'mkdir -p "{self._folder}" && chmod 700 "{self._folder}" && cat > {there}'
                unpack = unpack_script(self._folder, there, package)
                self._run(f"{make} && {unpack} && rm -f {there}", send=archive, timeout=900)
            if found["state"] in ("running", "starting"):
                self._run(self._keeper("stop"), timeout=150)
            self._run(f'ln -sfn "{app}" "{self._folder}/current"')
            message = Path(folder) / "setup.json"
            message.touch(mode=0o600)
            given = {"setup": setup, "secrets": plan.secrets, "fingerprint": wanted}
            message.write_text(json.dumps(given))
            self._run(self._keeper("setup"), send=message)
        self._run(self._keeper("start"))
        self._wait()

    def _wait(self) -> None:
        deadline = time.monotonic() + self._start_timeout
        while True:
            found = self._look()
            if found["state"] == "running":
                return
            if found["state"] == "stopped" or time.monotonic() > deadline:
                raise HostError(
                    f"the coordinator on {self._address} did not start:\n{found['log']}"
                )
            time.sleep(0.3)

    def describe(self) -> HostState:
        """Ask the machine."""
        found = self._look()
        detail = "" if found["state"] in ("running", "missing") else found["log"]
        return HostState(state=found["state"], where=self._shown, detail=detail)

    def door(self) -> Door | None:
        """Whoever may log in to the machine as this user may use its coordinator."""
        found = self._look()
        if found["state"] == "missing":
            return None
        door = found.get("door") or {}
        command = self._reach.command(self._keeper("connect"))
        return Door(ledger=found["ledger"], command=command, token=door.get("token"))

    def destroy(self) -> None:
        """Stop the coordinator and delete its credentials. The ledger stays on the machine."""
        if self._look()["state"] == "missing":
            return
        self._run(self._keeper("stop"), timeout=150)
        gone = ("secrets.json", "home/coordinator.json", "home/vault.key")
        self._run("rm -f " + " ".join(f'"{self._folder}/{name}"' for name in gone))
