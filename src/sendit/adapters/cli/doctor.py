"""Checking everything a run depends on, one line per check."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from typing import Any

from ..agent.binary import agent_binary, check_version
from ..client import Client


def examine(target: str | None) -> list[dict[str, Any]]:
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
    attempt("agent for cloud machines", lambda: agent_binary("Linux", "x86_64").name)
    attempt("ssh", tool("ssh", "It is needed to reach rented machines"))
    client = Client()

    def coordinator() -> str:
        hello = client.connection.hello
        where = "on this computer" if client.connection.local else "remote"
        return f"{where}, you are {hello['you']['name']} ({', '.join(hello['powers'])})"

    if attempt("coordinator", coordinator):
        found += client.call("check_connections")
        if target is not None:

            def offers() -> str:
                answer = client.call("offers", target=client.target(target).model_dump(mode="json"))
                if answer["problem"]:
                    raise RuntimeError(answer["problem"])
                sizes = [f"{o['gpus']} GPUs: stock {o['stock']}" for o in answer["offers"]]
                return ", ".join(sizes) or "reachable"

            attempt(f"target {target}", offers)
    client.close()
    return found
