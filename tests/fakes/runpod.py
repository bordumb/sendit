"""A pretend Runpod that follows the published API and runs real agents in folders."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from sendit.adapters.agent.binary import agent_binary

# Every field of the published create request. Runpod answers 422 to anything else.
FIELDS = {
    "args", "cmd", "entrypoint", "disk", "env", "image", "ports", "registry", "name", "cloud",
    "cpu", "gpu", "dataCenterIds", "globalNetworking", "mounts", "startJupyter", "startSsh",
    "templateId", "queue", "stopAt", "restarts",
}  # fmt: skip
GPU_FIELDS = {
    "id", "count", "allowedCudaVersions", "minCudaVersion", "minRamPerGpu", "minVcpuCountPerGpu",
}  # fmt: skip
NO_STOCK = (
    "There are no longer any instances available with the requested specifications. "
    "Please refresh and try again."
)
SSH = """#!/bin/sh
# Stands in for ssh: the port picks the pod, and the last word is the command.
while [ $# -gt 1 ]; do [ "$1" = "-p" ] && port=$2; shift; done
[ -d "{root}/$port" ] || {{ echo "connection refused" >&2; exit 255; }}
export HOME="{root}/$port"
[ -f "$HOME/profile" ] && . "$HOME/profile"
exec bash -c "$1"
"""


class FakeRunpod:
    def __init__(self, root: Path, *, stock=None, price=1.39, key="test-key") -> None:
        self.root = root
        root.mkdir(parents=True)
        self.stock = stock if stock is not None else {}
        self.price = price
        self.key = key
        self.pods: dict[str, dict] = {}
        self.keys: dict[str, str] = {}
        self.calls: list[tuple[str, str, object]] = []
        self.failures: list[tuple[int, str]] = []
        self.lock = threading.Lock()
        self.ssh = root / "ssh"
        self.ssh.write_text(SSH.format(root=root))
        self.ssh.chmod(0o755)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle_any(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size)) if size else None
                with fake.lock:
                    status, answer = fake.answer(self, body)
                data = b"" if answer is None else json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v2"

    def answer(self, request, body):
        parts = urlsplit(request.path)
        path = unquote(parts.path).removeprefix("/v2")
        self.calls.append((request.command, path, body))
        if request.headers.get("Authorization") != f"Bearer {self.key}":
            return problem(401, "Unauthorized")
        if self.failures:
            return problem(*self.failures.pop(0))
        self.refresh()
        if path.startswith("/catalog/gpus/"):
            count = int(parse_qs(parts.query)["count"][0])
            level = "HIGH" if self.stock.get(count, 0) else "NONE"
            prices = {"secure": self.price, "community": self.price / 2}
            return 200, {
                "id": path.rsplit("/", 1)[-1],
                "price": prices,
                "maxCount": {"secure": 8, "community": 4},
                "availability": level,
            }
        if request.command == "POST" and path == "/pods":
            return self.create(body, request.headers.get("Idempotency-Key"))
        if path == "/pods":
            pods = [{**pod, "ssh": {"proxy": None, "direct": None}} for pod in self.pods.values()]
            start = int((parse_qs(parts.query).get("cursor") or ["0"])[0])
            following = str(start + 2) if start + 2 < len(pods) else None
            return 200, {"pods": pods[start : start + 2], "pagination": {"nextCursor": following}}
        pod = self.pods.get(path.rsplit("/", 1)[-1])
        if pod is None:
            return problem(404, "pod not found")
        if request.command == "DELETE":
            self.end(pod)
            return 204, None
        return 200, pod

    def create(self, body, key):
        if unknown := (set(body) - FIELDS) | (set(body["gpu"]) - GPU_FIELDS):
            return problem(422, f"unknown fields {sorted(unknown)}")
        if key in self.keys:
            return 201, self.pods[self.keys[key]]
        count = body["gpu"].get("count", 1)
        if self.stock.get(count, 0) <= 0:
            return problem(400, NO_STOCK)
        self.stock[count] -= 1
        number = len(self.pods) + 1
        port = 40000 + number
        home = self.root / str(port)
        home.mkdir()
        smi = home / "smi"
        rows = "\n".join(f"{n}, Fake RTX 5090, 32768, 100, 0, 1.0" for n in range(count))
        smi.write_text(f'#!/bin/sh\ncase "$1" in --query-gpu*) echo "{rows}" ;; esac\n')
        smi.chmod(0o755)
        (home / "profile").write_text(
            f'export SENDIT_NVIDIA_SMI="{smi}"\nexport SENDIT_FAKE_CPUS="{max(count, 8)}"\n'
        )
        pod = {
            "id": f"pod{number}",
            "name": body["name"],
            "status": "RUNNING",
            "cost": self.price * count,
            "ssh": {
                "proxy": None,
                "direct": {"host": "127.0.0.1", "port": port, "username": "root", "command": ""},
            },
            "globalNetworking": {"enabled": False},
        }
        self.pods[pod["id"]] = pod
        self.keys[key] = pod["id"]
        return 201, pod

    def refresh(self):
        # The pod's main process ends when the agent leaves this file. Runpod then deletes it.
        for pod in self.pods.values():
            if (self.home(pod) / ".sendit/leave").exists() and pod["status"] == "RUNNING":
                self.end(pod)

    def home(self, pod) -> Path:
        return self.root / str(pod["ssh"]["direct"]["port"])

    def end(self, pod):
        pod["status"] = "TERMINATED"
        for folder in (self.home(pod) / ".sendit/nodes").glob("*"):
            command = [agent_binary(), "status", "--dir", folder]
            found = subprocess.run(command, capture_output=True, text=True)
            if found.returncode == 0:
                os.kill(json.loads(found.stdout)["pid"], signal.SIGTERM)

    def running(self):
        return [pod for pod in self.pods.values() if pod["status"] == "RUNNING"]

    def close(self):
        for pod in self.running():
            self.end(pod)
        self.server.shutdown()


def problem(status, detail):
    return status, {"title": "Error", "status": status, "detail": detail}
