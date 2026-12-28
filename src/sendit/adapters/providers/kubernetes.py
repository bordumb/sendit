"""Pods in a Kubernetes cluster, through the person's own `kubectl`."""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from .. import base_images
from ..agent.remote import AgentStart, Installer, Reach
from .common import hard_stop_seconds

IMAGE = base_images.KUBERNETES
_CPU_IMAGE = base_images.KUBERNETES_CPU
_LABEL = {"app.kubernetes.io/managed-by": "sendit"}
_LEAVE = 'touch "$HOME/.sendit/leave"'
_MAIN = 'until [ -e "${HOME:-/root}/.sendit/leave" ]; do sleep 2; done'
_FULL = re.compile(r"exceeded quota", re.IGNORECASE)
# Reasons a pod gives when waiting longer will not help.
_HOPELESS = {"ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError"}


class KubernetesOptions(DomainModel):
    """The `[options]` table of a Kubernetes target."""

    gpu_product: str | None = None
    gpu_resource: str = "nvidia.com/gpu"
    gpu_label: str = "nvidia.com/gpu.product"
    node_selector: dict[str, str] = Field(default_factory=dict)
    tolerations: tuple[dict[str, Any], ...] = ()
    shared_memory_gb: float | None = Field(default=None, gt=0)
    service_account: str | None = None
    hours: float = 24.0


class KubernetesProvider:
    """Creates one Job with one pod per machine, and starts an agent in each."""

    def __init__(
        self,
        state: Path,
        *,
        context: str | None = None,
        namespace: str = "default",
        kubectl: str = "kubectl",
        installer: Installer | None = None,
    ) -> None:
        """Use one cluster. Without `context`, whatever `kubectl` uses now is written down."""
        del state
        self._words = [kubectl]
        if context is None:
            # The person may switch clusters while a run is going, and we must not follow.
            context = self._kubectl("config", "current-context").strip()
        self._words += ["--context", context, "--namespace", namespace]
        self._installer = installer or Installer()

    def _kubectl(self, *words: str, send: Any = None) -> str:
        text = None if send is None else json.dumps(send).encode()
        try:
            done = subprocess.run(
                [*self._words, *words], input=text, capture_output=True, timeout=90
            )
        except FileNotFoundError as exc:
            raise ValueError("kubectl is not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise ConnectionError("the cluster did not answer in time") from exc
        if done.returncode != 0:
            raise ConnectionError(done.stderr.decode(errors="replace").strip()[-600:])
        return done.stdout.decode(errors="replace")

    def protections(self, target: Target) -> Protections:
        """The cluster ends each Job at its deadline, whatever happens to us."""
        del target
        return Protections(
            paid=False,
            provider_timer=True,
            provider_timer_note="Kubernetes ends each Job at its deadline",
        )

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """A cluster has no price, and does not say how much room it has."""
        return tuple(Offer(gpus=gpus, detail="cluster price unknown") for gpus in target.sizes)

    def request(self, request: NodeRequest) -> None:
        """Create a Job for each name.

        Raises:
            NotCreatedError: Gives a reason for each Job the cluster did not accept.
        """
        start = AgentStart(
            request.lease_seconds, _LEAVE, needs_uv=request.environment.lock is not None
        )
        jobs = {name: _job(name, request) for name in request.names}
        refused: dict[str, str] = {}
        full: dict[str, str] = {}
        for name, job in jobs.items():
            self._installer.expect(name, start)
            try:
                self._kubectl("create", "-f", "-", send=job)
            except ConnectionError as exc:
                if "AlreadyExists" not in str(exc):
                    (full if _FULL.search(str(exc)) else refused)[name] = str(exc)
        if refused or full:
            raise NotCreatedError(refused, full)

    def _items(self, kind: str) -> list[dict[str, Any]]:
        label = ",".join(f"{key}={value}" for key, value in _LABEL.items())
        return json.loads(self._kubectl("get", kind, "-l", label, "-o", "json"))["items"]

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on Jobs, installing the agent in each pod once it runs."""
        pods = {item["metadata"]["labels"].get("sendit/node"): item for item in self._items("pods")}
        return {
            job["metadata"]["name"]: self._describe(job, pods.get(job["metadata"]["name"]))
            for job in self._items("jobs")
            if job["metadata"]["name"] in names
        }

    def _describe(self, job: dict[str, Any], pod: dict[str, Any] | None) -> NodeReport:
        report = _report(job)
        if report.state is NodeState.FAILED or pod is None:
            return report
        status = pod.get("status", {})
        phase = status.get("phase", "Pending")
        if phase in ("Succeeded", "Failed"):
            text = status.get("message") or status.get("reason") or "its pod ended"
            return report.model_copy(update={"state": NodeState.FAILED, "detail": text})
        if phase != "Running":
            reason, text = _waiting(status)
            state = NodeState.FAILED if reason in _HOPELESS else NodeState.PENDING
            return report.model_copy(update={"state": state, "detail": text})
        name = pod["metadata"]["name"]
        words = (*self._words, "exec", "-i", name, "-c", "main", "--", "bash", "-c")
        report = report.model_copy(update={"address": status.get("podIP", "127.0.0.1")})
        return self._installer.report(report, Reach(words))

    def release(self, names: Sequence[str]) -> None:
        """Delete Jobs together with their pods."""
        if not names:
            return
        quick = ("--ignore-not-found", "--wait=false", "--cascade=background")
        self._kubectl("delete", "jobs", *names, *quick)
        for name in names:
            self._installer.forget(name)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List Jobs that are not finished, whoever asked for them."""
        jobs = [job for job in self._items("jobs") if job["metadata"]["name"].startswith(prefix)]
        reports = [_report(job) for job in jobs]
        return [report for report in reports if report.state is not NodeState.FAILED]


def _job(name: str, request: NodeRequest) -> dict[str, Any]:
    target, node = request.target, request.target.node
    options = KubernetesOptions.model_validate(tuples(target.options))
    leased = target.lease is not None
    seconds = hard_stop_seconds(target, request.lease_seconds) if leased else options.hours * 3600
    amounts: dict[str, Any] = {"ephemeral-storage": f"{node.disk_gb}Gi"}
    if node.cpus:
        amounts["cpu"] = str(node.cpus)
    if node.memory_gb:
        amounts["memory"] = f"{math.ceil(node.memory_gb * 1024)}Mi"
    selector = dict(options.node_selector)
    limits: dict[str, Any] = {}
    if node.gpus:
        limits[options.gpu_resource] = str(node.gpus)
        if options.gpu_product:
            selector[options.gpu_label] = options.gpu_product
        elif options.gpu_product is None and not selector:
            raise ValueError(
                "set options.gpu_product to your cluster's name for the GPU, so that a pod never "
                f"lands on another kind. To see them: kubectl get nodes -L {options.gpu_label}"
            )
    # Data loaders share memory between processes, and the usual 64 MB is far too small.
    memory: dict[str, Any] = {"medium": "Memory"}
    if options.shared_memory_gb:
        memory["sizeLimit"] = f"{math.ceil(options.shared_memory_gb * 1024)}Mi"
    pod: dict[str, Any] = {
        "restartPolicy": "Never",
        # Experiments must not be able to talk to the cluster.
        "automountServiceAccountToken": False,
        "containers": [
            {
                "name": "main",
                "image": request.environment.image or (IMAGE if node.gpus else _CPU_IMAGE),
                "command": ["bash", "-c", _MAIN],
                "resources": {"requests": {**amounts, **limits}, "limits": limits},
                "volumeMounts": [{"name": "shm", "mountPath": "/dev/shm"}],  # noqa: S108
            }
        ],
        "volumes": [{"name": "shm", "emptyDir": memory}],
        "nodeSelector": selector,
        "tolerations": list(options.tolerations),
    }
    if options.service_account:
        pod["serviceAccountName"] = options.service_account
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "labels": _LABEL},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": math.ceil(seconds),
            "ttlSecondsAfterFinished": 3600,
            "template": {"metadata": {"labels": {**_LABEL, "sendit/node": name}}, "spec": pod},
        },
    }


def _waiting(status: dict[str, Any]) -> tuple[str, str]:
    """Return the reason a pod is not running yet, as a code and as text."""
    for container in status.get("containerStatuses", []):
        waiting = container.get("state", {}).get("waiting")
        if waiting:
            reason = waiting.get("reason", "")
            return reason, waiting.get("message") or reason
    for condition in status.get("conditions", []):
        if condition.get("status") == "False" and condition.get("message"):
            return condition.get("reason", ""), condition["message"]
    return "", "the pod is starting"


def _report(job: dict[str, Any]) -> NodeReport:
    ended = [c for c in job.get("status", {}).get("conditions", []) if c.get("status") == "True"]
    ended = [c for c in ended if c["type"] in ("Complete", "Failed")]
    return NodeReport(
        name=job["metadata"]["name"],
        state=NodeState.FAILED if ended else NodeState.PENDING,
        hourly_usd=0.0,
        reference=job["metadata"].get("uid", ""),
        detail=ended[0].get("message") or "its Job ended" if ended else "waiting for its pod",
    )
