"""Checking everything a run depends on, one line per check."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...application.reaper import provider_key
from ...domain.target import Target
from .. import environments
from ..agent.binary import agent_binary, check_version
from ..client import Client, Study


def connections(client: Client, target: Target | None) -> list[dict[str, Any]]:
    """Filter legacy full-inventory responses to the selected account and the store."""
    if target is None:
        return client.call("check_connections")
    checks = client.call("check_connections", target=target.model_dump(mode="json"))
    names = {item["name"] for item in checks}
    name = provider_key(target)
    if name not in names and target.backend in names:
        name = target.backend
    scoped = [item for item in checks if item["name"] in ("store", name)]
    for missing in ("store", name):
        if missing not in names:
            scoped.append({"name": missing, "ok": False, "detail": "missing connection check"})
    return scoped


def examine(
    target: str | None, *, local_only: bool = False, no_cache: bool = False
) -> list[dict[str, Any]]:
    """Run every check and keep going after a failure."""
    found: list[dict[str, Any]] = []

    def attempt(name: str, work: Callable[[], str]) -> bool:
        try:
            found.append({"name": name, "ok": True, "detail": work()})
            return True
        except Exception as exc:
            found.append({"name": name, "ok": False, "detail": str(exc) or type(exc).__name__})
            return False

    def timing(path: Path) -> str:
        # Foreign binaries cannot be executed locally. Inspect the version marker only.
        return (
            "timing v1"
            if b"sendit-timing-v1" in path.read_bytes()
            else "timing unavailable, rebuild agent for phase measurements"
        )

    def agent_here() -> str:
        path = agent_binary()
        check_version(path)
        return f"works on this computer, {timing(path)}"

    def tool(name: str, why: str) -> Callable[[], str]:
        def look() -> str:
            if shutil.which(name) is None:
                raise FileNotFoundError(f"not installed. {why}")
            return "installed"

        return look

    attempt("agent", agent_here)
    if not local_only:

        def cloud_agent() -> str:
            path = agent_binary("Linux", "x86_64")
            return f"{path.name}, {timing(path)}"

        attempt("agent for cloud machines", cloud_agent)
        attempt("ssh", tool("ssh", "It is needed to reach rented machines"))
    client = Client()

    def coordinator() -> str:
        hello = client.connection.hello
        where = "on this computer" if client.connection.local else "remote"
        where += ", timing v1" if hello.get("timing_version") else ", legacy timing"
        return f"{where}, you are {hello['you']['name']} ({', '.join(hello['powers'])})"

    if attempt("coordinator", coordinator):
        if not local_only:
            found += connections(client, client.target(target) if target is not None else None)
        if target is not None:

            def chosen() -> Target:
                resource = client.target(target)
                return resource.model_copy(update={"cache": None}) if no_cache else resource

            def offers() -> str:
                answer = client.call("offers", target=chosen().model_dump(mode="json"))
                if answer["problem"]:
                    raise RuntimeError(answer["problem"])
                sizes = [f"{o['gpus']} GPUs: stock {o['stock']}" for o in answer["offers"]]
                return ", ".join(sizes) or "reachable"

            attempt(f"target {target}", offers)
            if Path("study.toml").is_file():

                def environment() -> str:
                    study = Study.load("study.toml")
                    info = environments.inspect_environment(
                        study.root,
                        client.settings.project,
                        study.document,
                        chosen(),
                        automatic=not no_cache,
                    )
                    return environments.describe(info)

                attempt("environment", environment)
    client.close()
    return found
