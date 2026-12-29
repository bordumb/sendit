"""The small program on a host that starts the coordinator and keeps it running.

Every host uses it, so hosts differ only in how they run commands and keep files.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..files import write_atomic
from ..home import Home

# These mean the coordinator ended on purpose: asked to stop, replaced, or badly set up.
_FINAL = (0, 2, 4)
_MODULE = "sendit.adapters.hosts.keeper"
_LOG_LIMIT = 20 * 1024**2


def setup(folder: Path) -> None:
    """Read the setup and the secrets from standard input and keep them for the coordinator."""
    given = json.load(sys.stdin)
    secrets = json.dumps(given["secrets"]).encode()
    write_atomic(folder / "secrets.json", secrets, mode=0o600)
    write_atomic(folder / "setup.json", json.dumps(given["setup"]).encode(), mode=0o600)
    write_atomic(folder / "fingerprint", given["fingerprint"].encode())


def status(folder: Path) -> dict[str, Any]:
    """Return whether the coordinator runs and how to reach it."""
    if not (folder / "setup.json").is_file():
        return {"state": "missing"}
    home = Home(folder / "home")
    door = home.read_door()
    running = home.busy() and door is not None
    alive = running or _supervisor(folder) is not None
    fingerprint = folder / "fingerprint"
    return {
        "state": "running" if running else "starting" if alive else "stopped",
        "door": door if running else None,
        "ledger": json.loads((folder / "setup.json").read_text())["ledger"],
        "fingerprint": fingerprint.read_text() if fingerprint.is_file() else "",
        "log": _tail(folder / "coordinator.log"),
    }


def _tail(path: Path, lines: int = 5) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 4096))
        return "\n".join(log.read().decode(errors="replace").splitlines()[-lines:])


def _supervisor(folder: Path) -> int | None:
    """Return the running supervisor's process ID. A lock proves that it is alive."""
    keeper = Home(folder / "keeper")
    if not keeper.busy():
        return None
    try:
        return int((folder / "keeper/pid").read_text())
    except (FileNotFoundError, ValueError):
        return None


def start(folder: Path) -> None:
    """Start the supervisor in the background, unless one runs."""
    if _supervisor(folder) is None:
        with (folder / "coordinator.log").open("ab") as log:
            supervisor = subprocess.Popen(
                [sys.executable, "-m", _MODULE, "supervise", str(folder)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                cwd=folder,
            )
        # SSH polls status as soon as this command returns. The spawned interpreter
        # can still be importing modules and look stopped until it publishes its PID.
        deadline = time.monotonic() + 10
        pid = folder / "keeper/pid"
        while supervisor.poll() is None:
            if pid.is_file() and pid.read_text() == str(supervisor.pid):
                return
            if time.monotonic() >= deadline:
                sys.exit("the supervisor did not publish its PID within 10 seconds")
            time.sleep(0.02)
        if _supervisor(folder) is None:
            sys.exit(f"the supervisor exited before startup: {_tail(folder / 'coordinator.log')}")


def stop(folder: Path) -> None:
    """Stop the supervisor and its coordinator. Machines and their jobs carry on."""
    deadline = time.monotonic() + 90
    if (number := _supervisor(folder)) is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(number, signal.SIGTERM)
    while _supervisor(folder) is not None or Home(folder / "home").busy():
        if time.monotonic() > deadline:
            sys.exit("the coordinator did not stop within 90 seconds")
        time.sleep(0.05)


def supervise(folder: Path) -> int:
    """Run the coordinator, and start it again whenever it dies."""
    keeper = Home(folder / "keeper")
    keeper.lock()
    write_atomic(folder / "keeper/pid", str(os.getpid()).encode())
    child: subprocess.Popen[bytes] | None = None
    stopping = threading.Event()

    def end(*_: object) -> None:
        stopping.set()
        if child is not None:
            child.terminate()

    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGINT, end)
    command = [sys.executable, "-m", "sendit.adapters.daemon", "--home", str(folder / "home")]
    command += ["--setup", str(folder / "setup.json"), *sys.argv[3:]]
    if (folder / "secrets.json").is_file():
        command += ["--secrets", str(folder / "secrets.json")]
    pause = 1.0
    while True:
        log = folder / "coordinator.log"
        if log.is_file() and log.stat().st_size > _LOG_LIMIT:
            log.replace(log.with_suffix(".old"))
        began = time.monotonic()
        with log.open("ab") as output:
            child = subprocess.Popen(command, stdout=output, stderr=output, cwd=folder)
        if stopping.is_set():
            child.terminate()
        code = child.wait()
        if code in _FINAL or stopping.is_set():
            return 0
        pause = 1.0 if time.monotonic() - began > 60 else min(60.0, pause * 2)
        stopping.wait(pause)


def connect(folder: Path) -> None:
    """Carry bytes between standard input and output and the coordinator."""
    door = Home(folder / "home").read_door()
    if door is None:
        sys.exit("no coordinator runs here")
    link = socket.create_connection(("127.0.0.1", urlsplit(door["url"]).port or 0))

    def send() -> None:
        while data := os.read(0, 65536):
            link.sendall(data)
        with contextlib.suppress(OSError):
            link.shutdown(socket.SHUT_WR)

    threading.Thread(target=send, daemon=True).start()
    while data := link.recv(65536):
        view = memoryview(data)
        while view:
            view = view[os.write(1, view) :]


def main() -> int:
    """Do one thing: setup, start, stop, status, supervise or connect."""
    action, folder = sys.argv[1], Path(sys.argv[2]).expanduser()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if action == "status":
        print(json.dumps(status(folder)))
        return 0
    if action == "supervise":
        return supervise(folder)
    {"setup": setup, "start": start, "stop": stop, "connect": connect}[action](folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
