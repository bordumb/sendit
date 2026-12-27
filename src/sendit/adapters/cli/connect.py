"""Commands that connect other tools: trackers and AI agents."""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from ...application.tracking import tracked
from ...domain.access import Grant
from ...domain.ledger import Entry
from ...domain.primitives import tuples
from ..client import Client
from ..config import ConfigError
from . import show

_WEEK = 7 * 86400.0


def options_of(words: list[str] | None) -> dict[str, str]:
    """Read `name=value` pairs."""
    found = {}
    for word in words or []:
        name, equals, value = word.partition("=")
        if not equals:
            raise ConfigError(f"--option takes name=value, not {word!r}")
        found[name] = value
    return found


def read_run(client: Client, run: str) -> Any:
    """Read all of a run's entries and turn them into something a tracker takes."""
    name = client.status(run)["run"]
    entries: list[Entry] = []
    while True:
        after = entries[-1].seq if entries else 0
        page = client.call("entries", run=name, after=after, limit=1000)
        entries += [Entry.model_validate(tuples(raw)) for raw in page]
        if len(page) < 1000:
            return tracked(entries)


def export(
    run: Annotated[str, typer.Argument(help="Run ID. Default: the newest run")] = "",
    to: Annotated[str, typer.Option(help="files, mlflow, wandb or a plugin")] = "files",
    option: Annotated[
        list[str] | None, typer.Option(help="name=value for the tracker, such as url=https://…")
    ] = None,
    json_: Annotated[bool, typer.Option("--json", help="Print JSON for programs")] = False,
) -> None:
    """Copy a run's settings and numbers to files or an experiment tracker."""
    del json_
    from ..trackers.registry import open_tracker

    tracker = open_tracker(to, options_of(option))
    with Client() as client:
        found = read_run(client, run)
    where = tracker.send(found)
    if show.Mode.json:
        show.data({"run": found.run, "jobs": len(found.jobs), "to": where})
    else:
        show.say(f"Copied {len(found.jobs)} jobs of {found.run} to {where}")


def mcp(
    folder: Annotated[Path, typer.Argument(help="The project the agent works in")] = Path(),
    allow_run: Annotated[bool, typer.Option(help="Let it start and stop runs")] = False,
    max_usd: Annotated[float, typer.Option(help="The most it may ever spend. Default: 0")] = 0.0,
    name: Annotated[str, typer.Option(help="How the agent is named in the record")] = "agent",
) -> None:
    """Serve an AI agent over MCP. It can only read, unless you allow more."""
    from ..mcp import McpServer, project_folder

    folder = project_folder(folder)
    if max_usd and not allow_run:
        raise ConfigError("--max-usd needs --allow-run")
    if "SENDIT_TOKEN" in os.environ:
        # Somebody already gave the agent a token, and its limits are the ones that count.
        McpServer(lambda: Client(folder), allow_run=allow_run).serve()
        return
    with Client(folder) as owner:
        if "admin" not in owner.connection.hello["powers"]:
            raise ConfigError(
                "you may not create tokens here, so ask an admin for one: sendit coordinator "
                f"token create {name} --agent. Then put it in SENDIT_TOKEN"
            )
        grant = Grant(
            name=name,
            kind="agent",
            role="submit" if allow_run else "read",
            max_usd=max_usd,
            expires=time.time() + _WEEK,
        )
        token = owner.call("token_create", grant=grant.model_dump(mode="json"))["token"]
        known = owner.call("token_list")
    digest = next(item["id"] for item in reversed(known) if item["name"] == name)
    os.environ["SENDIT_TOKEN"] = token
    try:
        McpServer(lambda: Client(folder), allow_run=allow_run).serve()
    finally:
        del os.environ["SENDIT_TOKEN"]
        with contextlib.suppress(Exception), Client(folder) as owner:
            owner.call("token_revoke", id=digest)
