"""Creating, finding, moving and removing the coordinator a project names in `sendit.toml`."""

from __future__ import annotations

import json
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...domain.primitives import tuples
from ...domain.settings import CoordinatorSettings, ProviderSettings
from ...ports.hosts import CoordinatorHostPort, Door, HostError, HostPlan, HostSetup, HostState
from ...ports.storage import BlobStorePort
from ..api.client import (
    ApiClient,
    CoordinatorError,
    CoordinatorUnreachableError,
    dial_command,
    dial_url,
)
from ..config import ConfigError, Settings, load_targets
from ..files import write_atomic
from ..home import Home
from ..providers.registry import find_credential
from ..secrets import WORDS, Credentials
from .registry import HostContext, open_host


class NoCoordinatorError(CoordinatorUnreachableError):
    """The host named in the settings has no coordinator yet."""


@dataclass
class Outline:
    """What `coordinator up` is about to do, for a person to agree to."""

    host: str
    creates: list[str]
    credentials: list[str]
    warnings: list[str] = field(default_factory=list)

    def view(self) -> dict[str, Any]:
        """Return plain data."""
        return {
            "host": self.host,
            "creates": self.creates,
            "credentials": self.credentials,
            "warnings": self.warnings,
        }


class HostManager:
    """Everything the `sendit coordinator` commands do."""

    def __init__(self, settings: Settings, say: Callable[[str], None] = lambda text: None) -> None:
        """Read what this computer remembers about the coordinator."""
        chosen = settings.values.coordinator
        if chosen is None or chosen.host in (None, "local"):
            raise ConfigError(
                "sendit.toml names no coordinator host. Add [coordinator] with "
                'host = "ssh" and address = "me@machine", or host = "fly"'
            )
        self._settings = settings
        self._chosen = chosen
        self._say = say
        self._credentials = Credentials(settings.values.helpers)
        self._home = Home.default(settings.project)
        self._memory = self._home.root / "host.json"

    # Finding

    def _open(self, chosen: CoordinatorSettings) -> CoordinatorHostPort:
        project = re.sub(r"[^a-z0-9]+", "-", self._settings.project.name.lower()).strip("-")
        label = str(chosen.options.get("name") or f"{self._settings.owner}-{project}")[:40]
        context = HostContext(
            label=label.strip("-"),
            folder=self._home.root / "hosts" / str(chosen.host),
            credentials=self._credentials,
            credential=chosen.credential,
            address=chosen.address,
            region=chosen.region,
            options=chosen.options,
            store=self._store,
        )
        return open_host(str(chosen.host), context)

    def _store(self) -> BlobStorePort | None:
        from ..daemon import open_store

        if self._settings.values.store is None:
            return None
        return open_store(self._settings.values, self._home, self._credentials)

    def _remembered(self) -> dict[str, Any]:
        try:
            return json.loads(self._memory.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _remember(self, **facts: Any) -> None:
        merged = {**self._remembered(), **facts}
        write_atomic(self._memory, json.dumps(merged).encode(), mode=0o600)

    def _same_place(self) -> bool:
        """Whether the remembered coordinator is where the settings say it should be."""
        known = self._remembered().get("where")
        return known is None or _parsed(known) == self._chosen

    def client(self, token: str | None = None) -> ApiClient:
        """Connect to the coordinator, looking it up on its host when needed.

        Raises:
            NoCoordinatorError: If the host has none.
        """
        memory = self._remembered()
        if not self._same_place():
            raise NoCoordinatorError(
                f"sendit.toml now names another coordinator host ({self._chosen.host}). "
                "Run: sendit coordinator move"
            )
        if memory.get("door"):
            door = Door.model_validate(tuples(memory["door"]))
            api = _dial(door, token)
            try:
                api.call("hello")
                return api
            except (CoordinatorUnreachableError, CoordinatorError):
                api.close()  # It may have restarted with another token, so ask its host.
        host = self._open(self._chosen)
        door = host.door()
        if door is None or not door.token:
            state = host.describe()
            detail = f". Its last words:\n{state.detail}" if state.detail else ""
            raise NoCoordinatorError(
                f"no coordinator runs in {state.where}. Run: sendit coordinator up{detail}"
            )
        self._save_door(door)
        return _dial(door, token)

    def _save_door(self, door: Door) -> None:
        self._remember(
            where=self._chosen.model_dump(mode="json"),
            ledger=door.ledger,
            door={**door.model_dump(mode="json"), "token": door.token},
        )

    # Creating

    def _plan(self, ledger: str, token: str) -> tuple[HostPlan, list[str]]:
        """Rewrite every credential reference to one the host can resolve, and list them."""
        values = self._settings.values
        given = {"SENDIT_ADMIN_TOKEN": token, "SENDIT_VAULT_KEY": self._home.vault_key()}
        shown: list[str] = []
        ambient: list[str] = []

        def carry(where: str, reference: str | None) -> str | None:
            found = find_credential(where, reference, self._credentials)
            if found is None:
                if reference in WORDS:
                    ambient.append(f"{where} ({reference})")
                return reference
            name = "SENDIT_CRED_" + re.sub(r"[^A-Z0-9]", "_", where.upper())
            given[name] = found
            shown.append(f"{where} (from {reference or 'its own tools'})")
            return f"env:{name}"

        store = values.store
        if store is not None:
            store = store.model_copy(update={"credential": carry("store", store.credential)})
        providers = {
            name: ProviderSettings(
                credential=carry(f"providers.{name}", provider.credential),
                options=provider.options,
            )
            for name, provider in values.providers.items()
        }
        changes = {"store": store, "providers": providers, "coordinator": None, "helpers": {}}
        setup = HostSetup(
            ledger=ledger,
            owner=self._settings.owner,
            settings=values.model_copy(update=changes),
            targets=load_targets(self._settings.project / "targets"),
        )
        return HostPlan(setup=setup, secrets=given, ambient=tuple(ambient)), shown

    def outline(self) -> Outline:
        """Say what `up` would do, by name and without any secret."""
        plan, shown = self._plan("", "")
        host = self._open(self._chosen)
        warnings = [f"{name} must work on the host by itself" for name in plan.ambient]
        if self._settings.values.store is None:
            warnings.append(
                "there is no [store], so files and the ledger exist only on that machine's disk"
            )
        return Outline(str(self._chosen.host), host.outline(plan), shown, warnings)

    def up(self) -> ApiClient:
        """Make sure the coordinator runs with the current settings. Safe to repeat.

        Raises:
            HostError: If it cannot be started.
        """
        if not self._same_place():
            raise HostError("the coordinator runs on another host. Run: sendit coordinator move")
        return self._start(self._open(self._chosen))

    def _start(self, host: CoordinatorHostPort) -> ApiClient:
        door, memory = host.door(), self._remembered()
        token = (memory.get("door") or {}).get("token") or secrets.token_urlsafe(32)
        ledger = door.ledger if door else memory.get("ledger") or self._new_ledger()
        if door is not None and door.token:
            token = door.token
        vault = self._home.root / "vault.key"
        if door is not None and not memory and not vault.exists():
            self._say("this computer did not create the coordinator, so it keeps its own keys")
        plan, _ = self._plan(ledger, token)
        self._say(f"starting the coordinator on {self._chosen.host}")
        host.ensure(plan)
        door = host.door()
        if door is None:
            raise HostError("the host lost the coordinator it just started")
        self._save_door(door)
        api = _dial(door, None)
        _answering(api)
        return api

    def _new_ledger(self) -> str:
        """Continue this project's own ledger if the store has it, or begin a new one."""
        from ...application.copies import read_claims

        blobs = self._store()
        if blobs is not None and read_claims(blobs, self._home.id):
            return self._home.id
        if not self._home.ledger.exists():
            return self._home.id
        return secrets.token_hex(4)

    # Moving and removing

    def move(self) -> tuple[ApiClient, dict[str, Any]]:
        """Continue on the host the settings name now, then retire the old one.

        Raises:
            HostError: If there is nothing to move, or no store to move through.
        """
        memory = self._remembered()
        if self._settings.values.store is None:
            raise HostError("moving needs a [store], because the ledger travels through it")
        if self._same_place():
            raise HostError(
                "sendit.toml still names the host the coordinator runs on. Change [coordinator] "
                "first, then move"
            )
        old = self._open(_parsed(memory["where"]))
        new = self._open(self._chosen)
        door = old.door()
        entries = None
        if door is not None and door.token:
            self._say("copying the ledger and stopping the old coordinator")
            entries = _dial(door, None).call("hand_over")["entries"]
            _gone(old)
        else:
            self._say("the old coordinator does not answer, continuing from its last copy")
        api = self._start(new)
        self._say("removing the old coordinator")
        problem = ""
        try:
            old.destroy()
        except (HostError, OSError) as exc:
            problem = f"the old host could not be cleaned up: {exc}"
        return api, {"entries": entries, "problem": problem}

    def status(self) -> HostState:
        """Ask the host itself."""
        chosen = self._chosen
        if not self._same_place():
            chosen = _parsed(self._remembered()["where"])
        return self._open(chosen).describe()

    def down(self, *, force: bool = False) -> HostState:
        """Stop the coordinator and remove it from its host.

        Raises:
            CoordinatorError: If runs still need it and `force` is not set.
        """
        host = self._open(self._chosen)
        door = host.door()
        if door is not None and door.token:
            api = _dial(door, None)
            api.call("stop", force=force)
            _gone(host)
        host.destroy()
        memory = self._remembered()
        memory.pop("door", None)
        write_atomic(self._memory, json.dumps(memory).encode(), mode=0o600)
        return host.describe()


def _parsed(raw: dict[str, Any]) -> CoordinatorSettings:
    return CoordinatorSettings.model_validate(tuples(raw))


def _dial(door: Door, token: str | None) -> ApiClient:
    dial = dial_command(door.command) if door.command else dial_url(door.url or "")
    return ApiClient(dial, token or door.token or "", "the coordinator")


def _answering(api: ApiClient, patience: float = 60) -> None:
    deadline = time.monotonic() + patience
    while True:
        try:
            api.call("hello")
            return
        except CoordinatorUnreachableError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def _gone(host: CoordinatorHostPort, patience: float = 90) -> None:
    deadline = time.monotonic() + patience
    while host.describe().state in ("running", "starting"):
        if time.monotonic() > deadline:
            raise HostError("the old coordinator did not stop within 90 seconds")
        time.sleep(0.3)
