"""A pretend Fly.io that follows the published API and runs each machine in a folder."""

from __future__ import annotations

import base64
import json
import os
import platform
import re
import signal
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from fakes.aws import stop_agent
from fakes.shell import ask_uv

from sendit.adapters.hosts.package import Package, build_package, unpack_script

_CACHED_APP: tuple[Package, Path] | None = None


def cached_unpacked_app(root: Path) -> tuple[Package, Path]:
    """Build and unpack the real sendit package + uv venv once per pytest worker."""
    global _CACHED_APP
    if _CACHED_APP is not None and (_CACHED_APP[1] / "ready").is_file():
        return _CACHED_APP
    pkg = build_package(platform.system(), platform.machine())
    archive = root / "app.tar.gz"
    archive.write_bytes(pkg.data)
    script = unpack_script(str(root), f'"{archive}"', pkg)
    env = {
        "PATH": os.environ["PATH"],
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "HOME": str(root),
        "UV_CACHE_DIR": ask_uv("cache", "dir"),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_PYTHON_INSTALL_DIR": ask_uv("python", "dir"),
    }
    subprocess.run(["bash", "-c", f"set -e; {script}"], env=env, check=True)
    archive.unlink(missing_ok=True)
    app_dir = root / "app" / pkg.sha256[:16]
    assert (app_dir / "ready").is_file()
    _CACHED_APP = (pkg, app_dir)
    return _CACHED_APP

CREATE = {
    "config", "image_pins", "lease_ttl", "min_secrets_version", "name", "region", "skip_launch",
    "skip_secrets", "skip_service_registration",
}  # fmt: skip
CONFIG = {
    "auto_destroy", "checks", "containers", "env", "files", "guest", "image", "init", "metadata",
    "mounts", "restart", "services", "size", "stop_config",
}  # fmt: skip
# Stands in for the `fly` program: `ssh console ... --machine ID -C COMMAND`.
CLI = """#!/bin/bash
[ "$FLY_ACCESS_TOKEN" = "{token}" ] || {{ echo "Error: not authorized" >&2; exit 1; }}
while [ $# -gt 1 ]; do [ "$1" = "--machine" ] && id="$2"; shift; done
[ -d "{root}/$id" ] || {{ echo "Error: no such machine" >&2; exit 1; }}
unset FLY_ACCESS_TOKEN
export HOME="{root}/$id"
eval "exec $1"
"""


class FakeFly:
    def __init__(
        self, root: Path, *, token="fly-token", app_cache: dict[str, Path] | None = None
    ) -> None:
        self.root, self.token = root, token
        self.app_cache = dict(app_cache or {})
        root.mkdir(parents=True)
        self.apps: dict[str, dict] = {}
        self.stock = 100
        self.calls: list[tuple[str, str, object]] = []
        self.lock = threading.RLock()
        self.cli = root / "fly"
        self.cli.write_text(CLI.format(root=root, token=token))
        self.cli.chmod(0o755)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.public = free.getsockname()[1]
        self.public_url = f"http://127.0.0.1:{self.public}"
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle_any(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size)) if size else None
                parts = urlsplit(self.path)
                path = parts.path.removeprefix("/v1")
                with fake.lock:
                    fake.calls.append((self.command, path, body))
                    if self.headers.get("Authorization") != f"Bearer {fake.token}":
                        status, answer = 401, {"error": "Authenticate: token validation error"}
                    else:
                        query = dict(parse_qsl(parts.query))
                        words = path.strip("/").split("/")
                        status, answer = fake.answer(self.command, words, query, body)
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
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def answer(self, method, words, query, body):
        if words == ["apps"]:
            if body["name"] in self.apps:
                error = "Validation failed: Name has already been taken"
                return 422, {"error": error, "status": "name_taken"}
            made = {"machines": {}, "volumes": {}, "ips": [], "secrets": {}, "version": 0}
            self.apps[body["name"]] = made
            return 201, {"id": body["name"], "created_at": 1}
        app = self.apps.get(words[1])
        if app is None:
            return 404, {"error": "app not found"}
        if app.get("stranger"):
            return 403, {"error": "unauthorized"}
        rest = words[2:]
        if not rest:
            if method == "DELETE":
                for machine in list(app["machines"].values()):
                    self.end(app, machine)
                del self.apps[words[1]]
                return 202, None
            return 200, {"name": words[1], "status": "pending"}
        kind = rest[0]
        if kind == "ip_assignments":
            if method == "POST":
                shared = body["type"] == "shared_v4"
                ip = "66.241.125.240" if shared else "2a09:8280:1::1"
                app["ips"].append({"ip": ip, "shared": shared})
                return 200, app["ips"][-1]
            return 200, {"ips": app["ips"]}
        if kind == "secrets":
            app["secrets"] |= body["values"]
            app["version"] += 1
            return 200, {"version": app["version"], "secrets": []}
        if kind == "volumes":
            return self.volumes(method, app, rest[1:], body)
        return self.machines(method, app, rest[1:], query, body)

    def volumes(self, method, app, rest, body):
        if method == "POST":
            assert body["name"].replace("_", "").isalnum() and len(body["name"]) <= 30
            name = f"vol_{len(app['volumes']) + 1}"
            volume = {"id": name, "state": "created", "attached_machine_id": None, **body}
            app["volumes"][name] = volume
            return 200, volume
        if method == "DELETE":
            return 200, app["volumes"].pop(rest[0])
        return 200, list(app["volumes"].values())

    def machines(self, method, app, rest, query, body):
        for machine in list(app["machines"].values()):
            self.refresh(app, machine)
        if not rest:
            if method == "GET":
                return 200, [self.shown(m) for m in app["machines"].values()]
            if unknown := (set(body) - CREATE) | (set(body["config"]) - CONFIG):
                return 400, {"error": f"unknown fields {sorted(unknown)}"}
            if any(m["name"] == body["name"] for m in app["machines"].values()):
                error = "already_exists: unique machine name violation"
                return 409, {"error": error}
            if self.stock <= 0:
                error = "could not find a candidate host"
                return 422, {"error": error, "status": "insufficient_capacity"}
            self.stock -= 1
            name = f"m{os.urandom(4).hex()}"
            machine = {"id": name, "name": body["name"], "region": body["region"]}
            machine |= {"config": body["config"], "host_status": "ok", "private_ip": "127.0.0.1"}
            app["machines"][name] = machine
            self.launch(app, machine)
            return 200, self.shown(machine)
        machine = app["machines"].get(rest[0])
        if machine is None:
            return 404, {"error": "machine not found"}
        if method == "DELETE":
            if machine["state"] == "started" and query.get("force") != "true":
                return 412, {"error": "failed_precondition: machine is running"}
            self.end(app, machine)
            return 200, {"ok": True}
        if rest[1:] == ["exec"]:
            if machine["state"] != "started":
                return 412, {"error": "machine not running"}
            words = [self.local(app, machine, w) for w in body["command"]]
            done = subprocess.run(words, capture_output=True, text=True)
            answer = {"exit_code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}
            return 200, answer
        if rest[1:] == ["start"]:
            if machine["state"] == "started":
                error = "failed_precondition: machine still active, refusing to start"
                return 412, {"error": error}
            self.launch(app, machine)
            return 200, {"previous_state": "stopped"}
        if method == "POST":
            before = machine["state"]
            self.kill(machine)
            machine["config"] = body["config"]
            if before == "started":
                self.launch(app, machine)
            return 200, self.shown(machine)
        return 200, self.shown(machine)

    @staticmethod
    def shown(machine):
        shown = {k: v for k, v in machine.items() if k != "process"}
        services = [
            {**s, "autostop": False if s.get("autostop") == "off" else s.get("autostop", True)}
            for s in shown["config"].get("services", [])
        ]
        return {**shown, "config": {**shown["config"], "services": services}}

    def home(self, machine) -> Path:
        return self.root / machine["id"]

    def local(self, app, machine, text):
        """Turn paths inside the machine into paths in its folder."""
        home = self.home(machine)
        volumes = [m["volume"] for m in machine["config"].get("mounts") or []]
        data = self.root / (volumes[0] if volumes else machine["id"])
        text = text.replace("/data/", f"{data}/data/").replace("/sendit/setup", f"{home}/setup")
        text = text.replace("/sendit/boot", f"{home}/boot")
        text = text.replace("do sleep 5; done", "do sleep 0.1; done")
        return text.replace("0.0.0.0:8080", f"127.0.0.1:{self.public}")

    def _seed_app_cache(self, script: str) -> None:
        for sha16, cached in self.app_cache.items():
            match = re.search(rf'\[ -e "([^"]+/app/{re.escape(sha16)})/ready" \]', script)
            if match:
                target = Path(match.group(1))
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(cached)

    def launch(self, app, machine):
        config, home = machine["config"], self.home(machine)
        home.mkdir(exist_ok=True)
        for mount in config.get("mounts") or []:
            app["volumes"][mount["volume"]]["attached_machine_id"] = machine["id"]
        for item in config.get("files") or []:
            text = base64.b64decode(item["raw_value"]).decode()
            path = home / Path(item["guest_path"]).name
            if path.suffix == ".sh":
                text = self.local(app, machine, text)
                self._seed_app_cache(text)
            path.write_text(text)
        env = {"PATH": os.environ["PATH"], "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
        env |= {"UV_CACHE_DIR": ask_uv("cache", "dir"), "UV_PYTHON_PREFERENCE": "only-managed"}
        env |= {"UV_PYTHON_INSTALL_DIR": ask_uv("python", "dir")}
        if "SENDIT_TEST_FAST" in os.environ:
            env["SENDIT_TEST_FAST"] = os.environ["SENDIT_TEST_FAST"]
        env |= config.get("env") or {}
        env |= app["secrets"] | {"HOME": str(home)}
        command = [self.local(app, machine, word) for word in config["init"]["exec"]]
        with (home / "machine.log").open("ab") as log:
            machine["process"] = subprocess.Popen(
                command, env=env, stdout=log, stderr=log, cwd=home, start_new_session=True
            )
        machine["state"] = "started"

    def refresh(self, app, machine):
        process = machine.get("process")
        if machine["state"] == "started" and process.poll() is not None:
            machine["state"] = "stopped"
            if machine["config"].get("auto_destroy"):
                self.end(app, machine)

    def kill(self, machine):
        process = machine.get("process")
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=60)
        for folder in (self.home(machine) / ".sendit/nodes").glob("*"):
            stop_agent(folder)

    def end(self, app, machine):
        self.kill(machine)
        app["machines"].pop(machine["id"], None)
        for volume in app["volumes"].values():
            if volume["attached_machine_id"] == machine["id"]:
                volume["attached_machine_id"] = None

    def lose_server(self, name):
        """The physical server dies: the machine, its processes and its disk are gone."""
        with self.lock:
            app = self.apps[name]
            for machine in app["machines"].values():
                os.killpg(machine["process"].pid, signal.SIGKILL)
                machine["host_status"] = "unreachable"
                for mount in machine["config"]["mounts"]:
                    app["volumes"][mount["volume"]]["host_status"] = "unreachable"

    def close(self):
        with self.lock:
            for app in self.apps.values():
                for machine in list(app.get("machines", {}).values()):
                    self.end(app, machine)
        self.server.shutdown()
