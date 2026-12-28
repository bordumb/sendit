"""Checking everything a run depends on, one line per check."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...domain.target import Target
from .. import environments
from ..agent.binary import agent_binary, check_version
from ..client import Client, Study


def examine(target: str | None, *, local_only: bool = False, no_cache: bool = False) -> list[dict[str, Any]]:
    """Run every check and keep going after a failure."""
    found: list[dict[str, Any]] = []

    def attempt(name: str, work: Callable[[], str]) -> bool:
        try:
            found.append({"name": name, "ok": True, "detail": work()})
            return True
        except Exception as exc:
            found.append({"name": name, "ok": False, "detail": str(exc) or type(exc).__name__})
            return False

    def agent_here() -> str:
        path = agent_binary()
        check_version(path)
        return "works on this computer"

    def tool(name: str, why: str) -> Callable[[], str]:
        def look() -> str:
            if shutil.which(name) is None:
                raise FileNotFoundError(f"not installed. {why}")
            return "installed"

        return look

    attempt("agent", agent_here)
    if not local_only:
        attempt("agent for cloud machines", lambda: agent_binary("Linux", "x86_64").name)
        attempt("ssh", tool("ssh", "It is needed to reach rented machines"))
    client = Client()

    def coordinator() -> str:
        hello = client.connection.hello
        where = "on this computer" if client.connection.local else "remote"
        return f"{where}, you are {hello['you']['name']} ({', '.join(hello['powers'])})"

    if attempt("coordinator", coordinator):
        if not local_only:
            found += client.call("check_connections")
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
                        study.root, client.settings.project, study.document, chosen(), automatic=not no_cache
                    )
                    return environments.describe(info)

                attempt("environment", environment)
    client.close()
    return found
