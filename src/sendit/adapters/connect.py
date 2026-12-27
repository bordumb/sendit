"""Finding the coordinator a project uses, or starting one on this computer."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..ports.storage import BlobStorePort
from .api.client import (
    ApiClient,
    CoordinatorError,
    CoordinatorUnreachableError,
    RemoteFiles,
    dial_url,
)
from .config import Settings
from .daemon import fingerprint
from .dotenv import env_fingerprint, load_dotenv, relevant_env
from .home import Home
from .secrets import Credentials
from .storage.local import LocalBlobStore

IDLE_SECONDS = 60


@dataclass(frozen=True)
class Connection:
    """An open line to a coordinator."""

    api: ApiClient
    files: BlobStorePort
    hello: dict[str, Any]
    local: bool

    def close(self) -> None:
        """Hang up."""
        self.api.close()


def connect(settings: Settings) -> Connection:
    """Connect to the project's coordinator, starting a local one when none is configured.

    `$SENDIT_TOKEN` replaces the configured token, so a program or an AI agent on a person's
    computer can act under its own name.
    """
    chosen = settings.values.coordinator
    own_token = os.environ.get("SENDIT_TOKEN")
    if chosen is not None and chosen.url is not None:
        credentials = Credentials(settings.values.helpers)
        token = own_token or credentials.resolve(chosen.credential or "")
        return _open(ApiClient(dial_url(chosen.url), token, chosen.url), local=False)
    if chosen is not None and chosen.host not in (None, "local"):
        from .hosts.manage import HostManager

        return _open(HostManager(settings).client(own_token), local=False)
    return _local(settings, own_token)


def _open(api: ApiClient, *, local: bool) -> Connection:
    hello = api.call("hello")
    folder = hello["store_folder"]
    direct = local and folder and Path(folder).is_dir()
    files = LocalBlobStore(Path(folder)) if direct else RemoteFiles(api)
    return Connection(api, files, hello, local)


def _local(settings: Settings, own_token: str | None) -> Connection:
    home = Home.default(settings.project)
    load_dotenv(settings.project)
    wanted = fingerprint(settings.values)
    wanted_env = env_fingerprint(settings.values, start=settings.project)
    deadline = time.monotonic() + 40
    process: subprocess.Popen[bytes] | None = None
    while time.monotonic() < deadline:
        door = home.read_door()
        if door is not None and home.busy():
            api = ApiClient(dial_url(door["url"]), own_token or door["token"], "the coordinator")
            try:
                stale_settings = door.get("settings") != wanted
                stale_env = door.get("env") != wanted_env
                if (stale_settings or stale_env) and _stop_if_idle(api):
                    time.sleep(0.2)
                    continue
                if stale_env and own_token is None:
                    _refresh_env(api, relevant_env(settings.values, start=settings.project))
                return _open(api, local=True)
            except CoordinatorUnreachableError:
                time.sleep(0.2)
                continue
        if process is None or process.poll() is not None:
            if process is not None and process.returncode not in (0, 3):
                raise CoordinatorUnreachableError(
                    f"the coordinator could not start: {_last_words(home)}"
                )
            process = _start(home, settings)
        time.sleep(0.05)
    raise CoordinatorUnreachableError(f"no coordinator started. See {home.log}")


def _refresh_env(api: ApiClient, values: dict[str, str]) -> None:
    """Safely update provider/store env vars on a busy local daemon without touching active runs."""
    if not values:
        return
    with contextlib.suppress(CoordinatorError):
        api.call("refresh_env", values=values)


def _stop_if_idle(api: ApiClient) -> bool:
    """Make room for new settings, unless runs still depend on the old ones."""
    try:
        return api.call("stop_if_idle")["stopping"]
    except CoordinatorError:
        return False


def _start(home: Home, settings: Settings) -> subprocess.Popen[bytes]:
    command = [sys.executable, "-m", "sendit.adapters.daemon", "--home", str(home.root)]
    command += ["--project", str(settings.project), "--idle-exit", str(IDLE_SECONDS)]
    env = {name: value for name, value in os.environ.items() if name != "SENDIT_TOKEN"}
    with home.log.open("ab") as log:
        # Its own session, so closing the terminal does not end it.
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            cwd=settings.project,
            env=env,
        )


def _last_words(home: Home) -> str:
    lines = home.log.read_text(errors="replace").strip().splitlines()
    return lines[-1] if lines else "it said nothing"
