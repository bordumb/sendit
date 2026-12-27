"""`sendit coordinator`: the always-on part, wherever it lives."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from ...domain.primitives import format_duration, parse_duration
from ..client import Client
from ..config import load_settings
from ..hosts.manage import HostManager
from . import show

group = typer.Typer()
token = typer.Typer()
group.add_typer(token, name="token", help="Create, list and revoke tokens.", no_args_is_help=True)

Json = Annotated[bool, typer.Option("--json", help="Print JSON for programs")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="Do not ask first")]


def _manager() -> HostManager:
    return HostManager(load_settings(Path()), say=show.say)


def agree(manager: HostManager, question: str, *, yes: bool) -> None:
    """Show what will be created and which credentials are copied, then ask.

    Raises:
        PermissionError: If nobody is there to answer and `--yes` was not given.
    """
    plan = manager.outline()
    if not show.Mode.json:
        show.say(f"Host: {plan.host}", "bold")
        for text in plan.creates:
            show.say(f"  creates {text}")
        for text in plan.credentials:
            show.say(f"  copies the credential for {text}")
        for text in plan.warnings:
            show.warn(text)
    if yes:
        return
    if show.Mode.json or not sys.stdin.isatty():
        raise PermissionError("nobody is here to agree. Add --yes if this is what you want")
    if not typer.confirm(question, err=True):
        raise typer.Abort


@group.command()
def up(yes: Yes = False, json_: Json = False) -> None:
    """Create the coordinator named in sendit.toml, or bring it up to date."""
    manager = _manager()
    agree(manager, "Create or update this coordinator?", yes=yes)
    hello = manager.up().call("hello")
    _answer(json_, {"state": "running", **manager.status().model_dump(), "owner": hello["owner"]},
            "The coordinator is running. Your computer may sleep now")  # fmt: skip


@group.command()
def status(json_: Json = False) -> int:
    """Ask the host whether the coordinator runs."""
    found = _manager().status()
    for text in found.warnings:
        show.warn(text)
    text = f"{found.state} in {found.where}" + (f"\n{found.detail}" if found.detail else "")
    _answer(json_, found.model_dump(), text)
    return 0 if found.state == "running" else 1


@group.command()
def move(yes: Yes = False, json_: Json = False) -> None:
    """Continue on the host that sendit.toml names now. Runs carry on."""
    manager = _manager()
    agree(manager, "Move the coordinator here?", yes=yes)
    _, found = manager.move()
    if found["problem"]:
        show.warn(found["problem"])
    with Client() as client:
        for run in client.call("runs", limit=200):
            if run["active"]:
                client.resend_secrets(client.status(run["run"]))
    _answer(json_, found, "Moved. The old coordinator can no longer give orders")


@group.command()
def down(
    force: Annotated[bool, typer.Option(help="Even if runs still need it")] = False,
    yes: Yes = False,
    json_: Json = False,
) -> None:
    """Stop the coordinator and remove it from its host."""
    manager = _manager()
    if not yes:
        if json_ or not sys.stdin.isatty():
            raise PermissionError("nobody is here to agree. Add --yes if this is what you want")
        if not typer.confirm(f"Remove the coordinator in {manager.status().where}?", err=True):
            raise typer.Abort
    found = manager.down(force=force)
    _answer(json_, found.model_dump(), "The coordinator is gone. Its ledger was kept")


@token.command("create")
def token_create(
    name: Annotated[str, typer.Argument(help="Who will use it")],
    role: Annotated[str, typer.Option(help="read, submit or admin")] = "submit",
    agent: Annotated[bool, typer.Option(help="For an AI agent, not a person")] = False,
    allow: Annotated[
        list[str] | None, typer.Option(help="One more permission, such as approve")
    ] = None,
    max_usd: Annotated[float | None, typer.Option(help="The most it may ever spend")] = None,
    expires: Annotated[str | None, typer.Option(help="For example 30d")] = None,
    json_: Json = False,
) -> None:
    """Create a token. It is shown once."""
    grant: dict[str, Any] = {"name": name, "role": role, "kind": "agent" if agent else "person"}
    grant |= {"extra": allow or [], "max_usd": max_usd}
    if expires:
        grant["expires"] = time.time() + float(str(parse_duration(expires)))
    with Client() as client:
        found = client.call("token_create", grant=grant)
    _answer(json_, found, f"{found['token']}\nThis is shown only once. Use it as SENDIT_TOKEN")


@token.command("list")
def token_list(json_: Json = False) -> None:
    """List tokens, without their values."""
    with Client() as client:
        found = client.call("token_list")
    if json_:
        show.data(found)
        return
    now = time.time()
    show.table(
        ("ID", "Name", "Kind", "Role", "Limit", "Expires in"),
        [
            (
                item["id"],
                item["name"],
                item["kind"],
                item["role"],
                f"${item['max_usd']:.2f}" if item["max_usd"] is not None else "",
                format_duration(max(0, item["expires"] - now)) if item["expires"] else "never",
            )
            for item in found
        ],
    )


@token.command("revoke")
def token_revoke(
    id_: Annotated[str, typer.Argument(metavar="ID", help="ID from `token list`")],
    json_: Json = False,
) -> None:
    """Make a token useless at once."""
    with Client() as client:
        found = client.call("token_revoke", id=id_)
    _answer(json_, found, "Revoked")


def _answer(json_: bool, value: Any, text: str) -> None:
    if json_:
        show.data(value)
    else:
        show.say(text)
