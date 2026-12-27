"""GPU pods on Runpod, through its REST API version 2.

Facts about the API are in `docs/provider-apis.md`.
"""

from __future__ import annotations

import math
import os
import re
import threading
import tomllib
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import Field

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
from ..agent.remote import AgentStart, Installer, Reach, make_key, ssh_reach
from ..dotenv import read_dotenv
from ..http import ApiError, JsonApi
from ..secrets import CredentialError
from .common import hard_stop_seconds

ENDPOINT = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
GPUS = {
    "RTX3090": "NVIDIA GeForce RTX 3090",
    "RTX4090": "NVIDIA GeForce RTX 4090",
    "RTX5090": "NVIDIA GeForce RTX 5090",
    "RTXA6000": "NVIDIA RTX A6000",
    "L4": "NVIDIA L4",
    "L40S": "NVIDIA L40S",
    "A100": "NVIDIA A100-SXM4-80GB",
    "H100": "NVIDIA H100 80GB HBM3",
    "H200": "NVIDIA H200",
    "B200": "NVIDIA B200",
}
# Runpod answers 400 both for a bad request and for no capacity. Only the text differs.
_NO_STOCK = re.compile(
    r"no longer any instances available|does not have the resources|insufficient capacity"
    r"|no .{0,40}(instances|machines|gpus?).{0,20} available|out of stock",
    re.IGNORECASE,
)
# The main process ends when the agent says so, or at the hard stop. Runpod then deletes
# the pod, so nothing inside it needs an API key.
_MAIN = """
if [ -x /start.sh ]; then /start.sh & else
  mkdir -p /root/.ssh /run/sshd; echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; ssh-keygen -A; $(command -v sshd)
fi
until [ -e "${HOME:-/root}/.sendit/leave" ] || [ "$(date +%s)" -ge "$SENDIT_HARD_STOP" ]; do sleep 5; done
""".strip()
_LEAVE = 'touch "$HOME/.sendit/leave"'
# SSH sessions do not see the image's own settings, so they are read from the main process.
_PRELUDE = (
    "[ -r /proc/1/environ ] && while IFS= read -r -d '' v; do "
    'case "$v" in HOME=*|PWD=*) ;; *=*) export "$v" ;; esac; done < /proc/1/environ; '
)


class RunpodOptions(DomainModel):
    """The `[options]` table of a Runpod target."""

    cloud: tuple[str, ...] = ("SECURE",)
    gpu_id: str | None = None
    min_cuda_version: str | None = None
    data_centers: tuple[str, ...] = ()
    min_cpus_per_gpu: int | None = Field(default=None, ge=1)
    min_memory_gb_per_gpu: int | None = Field(default=None, ge=1)
    private_network: bool = False


class RunpodProvider:
    """Rents pods, starts an agent on each over SSH, and deletes them."""

    def __init__(
        self,
        credential: str,
        state: Path,
        *,
        endpoint: str = ENDPOINT,
        ssh: str = "ssh",
        installer: Installer | None = None,
        patience: float = 1.0,
    ) -> None:
        """Connect to one Runpod account."""
        headers = {"Authorization": f"Bearer {credential}"}
        self._api = JsonApi(endpoint, headers, patience=patience)
        self._state = state
        self._ssh = ssh
        self._installer = installer or Installer()

    def protections(self, target: Target) -> Protections:
        """Two timers work without us: one at Runpod and one in the pod's main process."""
        del target
        return Protections(
            paid=True,
            provider_timer=True,
            provider_timer_note="Runpod stops the pod, and its main process then deletes it",
        )

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """Report price and stock for every size the target allows."""
        options = self._options(target)
        found = []
        for gpus in target.sizes:
            for cloud in options.cloud:
                query = {"include": "AVAILABILITY", "product": "POD", "count": gpus, "cloud": cloud}
                path = f"/catalog/gpus/{quote(self._gpu_id(target, options), safe='')}"
                data = self._api.call("GET", path, query=query)
                if not isinstance(data, dict):
                    data = {}
                price = (data.get("price") or {}).get(cloud.lower())
                largest = (data.get("maxCount") or {}).get(cloud.lower())
                stock = str(data.get("availability", "unknown")).lower()
                if largest is not None and gpus > largest:
                    stock = "none"
                raw_cuda = data.get("cudaVersions") or data.get("supportedCudaVersions") or ()
                cuda_versions = tuple(
                    str(v).strip()
                    for v in (raw_cuda if isinstance(raw_cuda, list | tuple) else ())
                    if str(v).strip()
                )
                found.append(
                    Offer(
                        gpus=gpus,
                        hourly_usd=None if price is None else price * gpus,
                        stock=stock,
                        detail=cloud.lower(),
                        cuda_versions=cuda_versions,
                    )
                )
        return tuple(found)

    def request(self, request: NodeRequest) -> None:
        """Create a pod for each name.

        Raises:
            NotCreatedError: Gives a reason for each pod that was not created.
        """
        there = {pod["name"] for pod in self._pods() if _alive(pod)}
        public_key = make_key(self._state / "ssh_key")
        needs_uv = request.environment.lock is not None
        for name in request.names:
            start = AgentStart(request.lease_seconds, _LEAVE, needs_uv)
            self._installer.expect(name, start)
        refused: dict[str, str] = {}
        sold_out: dict[str, str] = {}
        lock = threading.Lock()

        def create(name: str) -> None:
            try:
                self._create(name, request, public_key)
            except ApiError as exc:
                # 409 is the account's own GPU limit, which frees up like stock does.
                full = exc.status == 409 or _sold_out(exc)
                with lock:
                    (sold_out if full else refused)[name] = exc.detail

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(create, [name for name in request.names if name not in there]))
        if refused or sold_out:
            raise NotCreatedError(refused, sold_out)

    def _create(self, name: str, request: NodeRequest, public_key: str) -> dict[str, Any]:
        target, options = request.target, self._options(request.target)
        stop = datetime.now(UTC) + timedelta(
            seconds=hard_stop_seconds(target, request.lease_seconds)
        )
        gpu: dict[str, Any] = {"id": self._gpu_id(target, options), "count": target.node.gpus}
        extra = {
            "minCudaVersion": options.min_cuda_version,
            "minVcpuCountPerGpu": options.min_cpus_per_gpu,
            "minRamPerGpu": options.min_memory_gb_per_gpu,
        }
        gpu |= {key: value for key, value in extra.items() if value is not None}
        body: dict[str, Any] = {
            "name": name,
            "image": request.environment.baked_image or request.environment.image or IMAGE,
            "gpu": gpu,
            "disk": target.node.disk_gb,
            "ports": ["22/tcp"],
            "env": {
                "PUBLIC_KEY": public_key,
                "SENDIT_HARD_STOP": str(int(stop.timestamp())),
            },
            "cmd": ["bash", "-c", _MAIN],
            "stopAt": stop.isoformat(timespec="seconds"),
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
        }
        if target.cache is not None and target.cache.volume_id:
            body["mounts"] = [
                {
                    "type": "NETWORK_VOLUME",
                    "volumeId": target.cache.volume_id,
                    "mountPath": target.cache.mount_path,
                }
            ]
        data_centers = list(options.data_centers)
        if not data_centers and target.cache is not None and target.cache.data_center:
            data_centers = [target.cache.data_center]
        if data_centers:
            body["dataCenterIds"] = data_centers
        if options.private_network:
            body["globalNetworking"] = True
        for index, cloud in enumerate(options.cloud):
            # The same key within 24 hours returns the same pod instead of a second one.
            key = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}/{cloud}"))
            try:
                return self._api.call(
                    "POST",
                    "/pods",
                    {**body, "cloud": cloud},
                    headers={"Idempotency-Key": key},
                    safe=True,
                )
            except ApiError as exc:
                if index == len(options.cloud) - 1 or not _sold_out(exc):
                    raise
        raise ValueError("options.cloud is empty")

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on pods, installing the agent on each once it answers."""
        wanted = set(names)
        found: dict[str, NodeReport] = {}
        for pod in self._pods():
            if pod["name"] in wanted and _alive(pod):
                found[pod["name"]] = self._describe(pod)
        return found

    def _describe(self, pod: dict[str, Any]) -> NodeReport:
        name = pod["name"]
        report = _report(pod)
        if pod["status"] != "RUNNING":
            return report
        # Lists leave out how to connect, so each running pod is fetched on its own.
        try:
            full = self._api.call("GET", f"/pods/{pod['id']}")
        except ApiError as exc:
            if exc.status == 404:
                return report.model_copy(
                    update={"state": NodeState.GONE, "detail": "Runpod says pod is gone"}
                )
            raise
        if not isinstance(full, dict):
            return report.model_copy(update={"detail": "waiting for pod details"})
        direct = (full.get("ssh") or {}).get("direct")
        if not isinstance(direct, dict) or not direct.get("host") or not direct.get("port"):
            return report.model_copy(update={"detail": "waiting for its SSH address"})
        private = (full.get("globalNetworking") or {}).get("ip")
        report = report.model_copy(update={"address": private or direct["host"]})
        return self._installer.report(report, self._reach(name, direct))

    def _reach(self, name: str, direct: dict[str, Any]) -> Reach:
        return ssh_reach(
            direct["host"],
            int(direct["port"]),
            direct.get("username") or "root",
            known_hosts=self._state / "known_hosts" / name,
            identity=self._state / "ssh_key",
            program=self._ssh,
            prelude=_PRELUDE,
        )

    def release(self, names: Sequence[str]) -> None:
        """Delete pods by name, however many share it."""
        wanted = set(names)
        for pod in self._pods():
            if pod["name"] in wanted and pod["status"] != "TERMINATED":
                try:
                    self._api.call("DELETE", f"/pods/{pod['id']}")
                except ApiError as exc:
                    if exc.status != 404:
                        raise
        for name in names:
            self._installer.forget(name)
            (self._state / "known_hosts" / name).unlink(missing_ok=True)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List pods by name. A stopped pod still costs money, so it counts."""
        pods = [pod for pod in self._pods() if pod["name"].startswith(prefix)]
        return [_report(pod) for pod in pods if pod["status"] != "TERMINATED"]

    def _pods(self) -> list[dict[str, Any]]:
        pods: list[dict[str, Any]] = []
        cursor = None
        while True:
            page = self._api.call("GET", "/pods", query={"limit": 100, "cursor": cursor})
            if not isinstance(page, dict) or not isinstance(page.get("pods"), list):
                raise ApiError(0, "unexpected /pods response from Runpod")
            pods += page["pods"]
            cursor = (page.get("pagination") or {}).get("nextCursor")
            if not cursor:
                return pods

    @staticmethod
    def _options(target: Target) -> RunpodOptions:
        return RunpodOptions.model_validate(tuples(target.options))

    @staticmethod
    def _gpu_id(target: Target, options: RunpodOptions) -> str:
        name = target.node.gpu or ""
        found = options.gpu_id or GPUS.get(name)
        if found is None:
            raise ValueError(f"no Runpod name is known for GPU {name!r}. Set options.gpu_id")
        return found


def _sold_out(error: ApiError) -> bool:
    return error.status == 400 and _NO_STOCK.search(error.detail) is not None


def _alive(pod: dict[str, Any]) -> bool:
    return pod["status"] not in ("TERMINATED", "EXITED")


def _report(pod: dict[str, Any]) -> NodeReport:
    status = str(pod.get("status") or "UNKNOWN")
    failed = status in ("ERROR", "EXITED")
    cost = pod.get("cost")
    hourly = (
        float(cost)
        if isinstance(cost, int | float) and not isinstance(cost, bool) and math.isfinite(cost)
        else None
    )
    return NodeReport(
        name=pod["name"],
        state=NodeState.FAILED if failed else NodeState.PENDING,
        hourly_usd=hourly,
        reference=str(pod.get("id") or ""),
        detail=f"Runpod says {status.lower()}",
    )


def find_key(start: Path | None = None) -> str:
    """Find the key in the environment, `.env`, or where Runpod's own tools keep it.

    Raises:
        CredentialError: If there is none.
    """
    if key := os.environ.get("RUNPOD_API_KEY"):
        return key.strip()
    if key := read_dotenv(start or Path.cwd()).get("RUNPOD_API_KEY"):
        return key.strip()
    path = Path.home() / ".runpod/config.toml"
    if path.is_file():
        found = tomllib.loads(path.read_text()).get("apikey")
        if isinstance(found, str) and found:
            return found
    raise CredentialError(
        "no Runpod key was found. Set RUNPOD_API_KEY, add it to .env, or run: runpodctl config"
    )
