"""A coordinator on Fly.io: one app, one machine that never sleeps, one volume."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from ...domain.primitives import canonical_digest
from ...ports.hosts import Door, HostError, HostPlan, HostState
from ..fly import ENDPOINT, FlyApi, file, until
from ..http import ApiError
from ..images import find_digest
from .package import Package, build_package, unpack_script
from .registry import HostContext

IMAGE = "python:3.12"
_FOLDER = "/data/coordinator"
_NAME = "sendit-coordinator"
_VOLUME = "sendit_data"
_FETCH = (
    "import hashlib, sys, urllib.request as u; d = u.urlopen(sys.argv[1], timeout=300).read(); "
    'assert hashlib.sha256(d).hexdigest() == sys.argv[2], "the download was damaged"; '
    'open(sys.argv[3], "wb").write(d)'
)


class FlyHost:
    """Creates everything itself, because Fly.io's defaults would let the machine sleep."""

    def __init__(self, context: HostContext) -> None:
        """Connect to the organization. The token stays on this computer."""
        options = context.options
        token = context.credentials.resolve(context.credential or "env:FLY_API_TOKEN")
        self._api = FlyApi(
            token,
            endpoint=options.get("endpoint", ENDPOINT),
            pause=float(options.get("pause", 1.0)),
        )
        name = re.sub(r"[^a-z0-9-]", "-", context.label)
        self._app = str(options.get("app") or f"sendit-{name}")
        self._organization = str(options.get("organization", "personal"))
        self._region = context.region or "iad"
        self._size = (str(options.get("cpu_kind", "shared")), int(options.get("cpus", 1)))
        self._memory = int(options.get("memory_mb", 1024))
        self._volume_gb = int(options.get("volume_gb", 3))
        self._image = str(options.get("image", IMAGE))
        self._machine_type = str(options.get("processor", "x86_64"))
        self._url = str(options.get("url") or f"https://{self._app}.fly.dev")
        self._start_timeout = float(options.get("start_timeout", 420))
        self._store = context.store

    def outline(self, plan: HostPlan) -> list[str]:
        """Say what will exist on Fly.io, and roughly what it costs."""
        del plan
        kind, cpus = self._size
        return [
            f"the Fly.io app {self._app} in the organization {self._organization}",
            f"one machine there ({kind}, {cpus} processors, {self._memory} MB) that never sleeps, "
            "for a few dollars a month",
            f"a {self._volume_gb} GB volume in {self._region}, and a shared public address with "
            f"TLS: {self._url}",
        ]

    def _path(self, rest: str = "") -> str:
        return f"/apps/{self._app}{rest}"

    def _machine(self) -> dict[str, Any] | None:
        found = self._api.find(self._path("/machines")) or []
        ours = [
            m for m in found if m["name"] == _NAME and m["state"] not in ("destroying", "destroyed")
        ]
        return ours[0] if ours else None

    def ensure(self, plan: HostPlan) -> None:
        """Create what is missing, and replace the machine's settings if they changed."""
        try:
            self._ensure(plan)
        except (ApiError, ValueError) as exc:
            raise HostError(f"Fly.io: {exc}") from exc

    def _ensure(self, plan: HostPlan) -> None:
        store = self._store()
        if store is None or store.local_root is not None:
            raise HostError(
                "a coordinator on Fly.io needs a [store] in a bucket. Its volume lives on one "
                "server and is not a backup"
            )
        if plan.ambient:
            raise HostError(
                f"Fly.io has no login of its own for {', '.join(plan.ambient)}. Name the "
                "credential with env:, keychain:, file: or command:"
            )
        package = build_package("Linux", self._machine_type)
        setup = plan.setup.model_dump(mode="json")
        machine = self._machine()
        config = self._config(package, setup, plan, "")
        wanted = canonical_digest([config, sorted(plan.secrets.items())])
        if machine is not None and self._healthy(machine) and self._mark(machine) == wanted:
            return
        self._api.ensure_app(self._app, self._organization)
        self._ensure_address()
        version = self._api.call("POST", self._path("/secrets"), {"values": plan.secrets})[
            "version"
        ]
        link = store.download_link(store.put_bytes(package.data).sha256)
        config = self._config(package, setup, plan, link or "")
        config["metadata"] = {
            "sendit": "coordinator",
            "sendit_plan": wanted,
            "sendit_ledger": plan.setup.ledger,
        }
        body = {"config": config, "min_secrets_version": version, "region": self._region}
        if machine is not None and machine.get("host_status", "ok") != "ok":
            # Its server is gone, and the volume with it. The ledger comes back from the store.
            self._api.call("DELETE", self._path(f"/machines/{machine['id']}"), force="true")
            machine = None
        if machine is None:
            config["mounts"] = [{"volume": self._ensure_volume(), "path": "/data"}]
            self._api.call("POST", self._path("/machines"), {"name": _NAME, **body})
        else:
            config["mounts"] = (machine.get("config") or {}).get("mounts") or []
            self._api.call("POST", self._path(f"/machines/{machine['id']}"), body)
            if machine["state"] != "started":
                self._start(machine["id"])
        if not until(self._answers, self._start_timeout, 2.0):
            raise HostError(f"the coordinator did not start. See: fly logs -a {self._app}")

    def _start(self, machine: str) -> None:
        # A machine that is still being updated refuses, so ask a few times.
        def attempt() -> bool:
            try:
                self._api.call("POST", self._path(f"/machines/{machine}/start"))
                return True
            except ApiError as exc:
                if exc.status != 412:
                    raise
                found = self._machine()
                return found is not None and found["state"] == "started"

        until(attempt, 60, 2.0)

    def _ensure_address(self) -> None:
        there = self._api.call("GET", self._path("/ip_assignments"))["ips"] or []
        if not any(item["shared"] for item in there):
            self._api.call("POST", self._path("/ip_assignments"), {"type": "shared_v4"})
        if not any(":" in item["ip"] for item in there):
            self._api.call("POST", self._path("/ip_assignments"), {"type": "v6"})

    def _ensure_volume(self) -> str:
        for volume in self._api.find(self._path("/volumes")) or []:
            free = not volume.get("attached_machine_id") and volume["state"] == "created"
            right = volume["name"] == _VOLUME and volume["region"] == self._region
            if free and right and volume.get("host_status", "ok") == "ok":
                return volume["id"]
        body = {"name": _VOLUME, "region": self._region, "size_gb": self._volume_gb}
        return self._api.call("POST", self._path("/volumes"), body)["id"]

    def _config(
        self, package: Package, setup: dict[str, Any], plan: HostPlan, link: str
    ) -> dict[str, Any]:
        boot = [
            "set -e",
            f'mkdir -p "{_FOLDER}"',
            f'cp /sendit/setup.json "{_FOLDER}/setup.json"',
            "command -v uv >/dev/null || python3 -m pip install -q --root-user-action=ignore uv",
            f'[ -e "{_FOLDER}/app/{package.sha256[:16]}/ready" ] || '
            f"python3 -c '{_FETCH}' '{link}' {package.sha256} \"{_FOLDER}/new.tar.gz\"",
            unpack_script(_FOLDER, f'"{_FOLDER}/new.tar.gz"', package),
            f'rm -f "{_FOLDER}/new.tar.gz"',
        ]
        if "fly" in plan.setup.settings.providers:
            boot.append("command -v fly >/dev/null || curl -fsSL https://fly.io/install.sh | sh")
            boot.append('export PATH="$HOME/.fly/bin:$PATH"')
        boot.append(
            f'exec "{_FOLDER}/app/{package.sha256[:16]}/venv/bin/python" -m '
            f'sendit.adapters.hosts.keeper supervise "{_FOLDER}" --listen 0.0.0.0:8080 --behind-tls'
        )
        kind, cpus = self._size
        check = {"type": "http", "method": "GET", "path": "/healthz"}
        check |= {"interval": "15s", "timeout": "5s", "grace_period": "60s"}
        return {
            "image": find_digest(self._image) or self._image,
            "guest": {"cpu_kind": kind, "cpus": cpus, "memory_mb": self._memory},
            "files": [
                file("/sendit/setup.json", json.dumps(setup)),
                file("/sendit/boot.sh", "\n".join(boot) + "\n"),
            ],
            "init": {"exec": ["bash", "/sendit/boot.sh"]},
            "services": [
                {
                    "protocol": "tcp",
                    "internal_port": 8080,
                    "autostop": "off",
                    "autostart": False,
                    "min_machines_running": 1,
                    "ports": [
                        {"port": 443, "handlers": ["tls", "http"]},
                        {"port": 80, "handlers": ["http"], "force_https": True},
                    ],
                    "checks": [check],
                }
            ],
            "restart": {"policy": "on-failure", "max_retries": 20},
            "auto_destroy": False,
            "stop_config": {"signal": "SIGTERM", "timeout": "90s"},
        }

    @staticmethod
    def _mark(machine: dict[str, Any]) -> str:
        return ((machine.get("config") or {}).get("metadata") or {}).get("sendit_plan", "")

    @staticmethod
    def _healthy(machine: dict[str, Any]) -> bool:
        return machine["state"] == "started" and machine.get("host_status", "ok") == "ok"

    def _answers(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self._url}/healthz", timeout=10) as answer:
                return answer.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def describe(self) -> HostState:
        """Ask Fly.io, and check that nothing lets the machine sleep."""
        where = f"the Fly.io app {self._app}"
        machine = self._machine()
        if machine is None:
            return HostState(state="missing", where=where)
        services = (machine.get("config") or {}).get("services") or []
        sleepy = any(s.get("autostop") not in (None, False, "off") for s in services)
        warnings = ["automatic stop is on. Run: sendit coordinator up"] if sleepy else []
        if machine.get("host_status", "ok") != "ok":
            warnings.append("its server has a problem. Run: sendit coordinator up")
        state = "stopped"
        if machine["state"] == "started":
            state = "running" if self._answers() else "starting"
        elif machine["state"] in ("created", "starting", "replacing", "restarting", "stopping"):
            state = "starting"
        detail = "" if state == "running" else f"Fly.io says {machine['state']}"
        return HostState(state=state, where=where, detail=detail, warnings=tuple(warnings))

    def door(self) -> Door | None:
        """Whoever may manage the app may use its coordinator."""
        machine = self._machine()
        if machine is None:
            return None
        found: dict[str, Any] = {}
        if self._healthy(machine):
            command = {"command": ["cat", f"{_FOLDER}/home/coordinator.json"], "timeout": 20}
            try:
                answer = self._api.call(
                    "POST", self._path(f"/machines/{machine['id']}/exec"), command
                )
                if answer["exit_code"] == 0:
                    found = json.loads(answer["stdout"])
            except ApiError:
                found = {}
        metadata = (machine.get("config") or {}).get("metadata") or {}
        ledger = metadata.get("sendit_ledger")
        if ledger is None:
            return None
        return Door(ledger=ledger, url=self._url, token=found.get("token"))

    def destroy(self) -> None:
        """Delete the app if it holds only our coordinator, otherwise only our parts of it."""
        machines = self._api.find(self._path("/machines"))
        if machines is None:
            return
        for machine in machines:
            if machine["name"] == _NAME:
                self._api.call("DELETE", self._path(f"/machines/{machine['id']}"), force="true")
        volumes = self._api.find(self._path("/volumes")) or []
        strangers = [m for m in machines if m["name"] != _NAME]
        strangers += [v for v in volumes if v["name"] != _VOLUME]
        if not strangers:
            self._api.call("DELETE", self._path(), force="true")
            return
        for volume in volumes:
            if volume["name"] == _VOLUME:
                self._api.call("DELETE", self._path(f"/volumes/{volume['id']}"))
