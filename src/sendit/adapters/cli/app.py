"""The `sendit` command.

Exit codes: 0 done, 1 the run or check failed, 2 a file or option is wrong, 3 refused by a
rule, a budget or a permission, 4 the coordinator or a credential could not be reached.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import uuid
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from ...application.compiler import SealedDataError, Selection
from ...application.operations import explain
from ...domain.study import Mode
from ...ports.anchors import AnchorError
from ...ports.hosts import HostError
from ...ports.trackers import TrackerError
from ..api.client import CoordinatorError, CoordinatorUnreachableError
from ..client import Client, NotReadyError, Report, Study
from ..config import ConfigError
from ..hosts.manage import HostManager, NoCoordinatorError
from ..secrets import CredentialError
from . import connect, coordinator, rigor, show
from .workspace import Template, add, find_workspace

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    help="Launch AI experiments, on one laptop or many machines.",
)

# Typer carries its own copy of click in new versions, so the class is found through it.
_UsageError: Any = typer.BadParameter.__bases__[0]

StudyFile = Annotated[Path, typer.Argument(help="Study file", show_default="study.toml")]
TargetName = Annotated[
    str | None, typer.Option("--target", "-t", help="Target file or name. Default: this computer")
]
RunName = Annotated[str, typer.Argument(help="Run ID. Default: the newest run")]
Seeds = Annotated[str | None, typer.Option(help="Only these seeds, such as 1,2,3")]
Arms = Annotated[str | None, typer.Option("--arm", help="Only these arms, such as slot,lfu")]
Json = Annotated[bool, typer.Option("--json", help="Print JSON for programs")]


def fail(kind: str, message: str, code: int) -> int:
    """Print an error for people or programs and return the exit code."""
    if show.Mode.json:
        show.data({"error": {"kind": kind, "message": message}})
    else:
        show.err.print("Error:", message, style="red", markup=False)
    return code


def main() -> None:
    """Run the command line and exit."""
    sys.exit(run(sys.argv[1:]))


def run(argv: list[str]) -> int:
    """Run one command and return its exit code."""
    show.Mode.json = "--json" in argv
    try:
        result = app(argv, standalone_mode=False, prog_name="sendit")
        return result if isinstance(result, int) else 0
    except typer.Exit as exc:
        return exc.exit_code
    except (typer.Abort, KeyboardInterrupt):
        return fail("interrupted", "stopped by you. Runs carry on: sendit status", 130)
    except _UsageError as exc:
        where = getattr(getattr(exc, "ctx", None), "command_path", "sendit")
        text = exc.format_message() if hasattr(exc, "format_message") else str(exc)
        return fail("usage", f"{text} See: {where} --help", 2)
    except NotReadyError as exc:
        return fail("not_ready", "\n       ".join(exc.problems), 3)
    except SealedDataError as exc:
        return fail("refused", str(exc), 3)
    except CoordinatorError as exc:
        return fail(exc.kind, str(exc), 4 if exc.kind == "unauthorized" else 3)
    except HostError as exc:
        return fail("host", str(exc), 4)
    except (TrackerError, AnchorError) as exc:
        return fail("unreachable", str(exc), 4)
    except PermissionError as exc:
        return fail("refused", str(exc), 3)
    except (CoordinatorUnreachableError, CredentialError) as exc:
        return fail("unreachable", str(exc), 4)
    except ValidationError as exc:
        return fail("invalid", explain(exc), 2)
    except (ConfigError, ValueError, OSError) as exc:
        return fail("invalid", str(exc), 2)


def pick_mode(*, practice: bool = False, confirm: bool = False) -> Mode:
    """Turn flags into a mode."""
    if practice and confirm:
        raise ConfigError("choose either --practice or --confirm")
    return Mode.PRACTICE if practice else Mode.CONFIRM if confirm else Mode.EXPLORE


def split(text: str | None) -> tuple[str, ...] | None:
    """Split a comma-separated option."""
    return tuple(part.strip() for part in text.split(",") if part.strip()) if text else None


def seed_list(text: str | None) -> tuple[int, ...] | None:
    """Read `--seeds`."""
    parts = split(text)
    try:
        return tuple(int(part) for part in parts) if parts else None
    except ValueError as exc:
        raise ConfigError(f"--seeds takes whole numbers such as 1,2,3, not {text!r}") from exc


def print_plan(report: Report) -> None:
    """Show a plan with its warnings and problems."""
    show.labelled(report.lines())
    for text in report.warnings:
        show.warn(text)


# Starting


@app.command()
def init(
    folder: Annotated[Path, typer.Argument(help="Where to create the study")] = Path(),
    name: Annotated[str | None, typer.Option(help="Study name. Default: the folder's")] = None,
    json_: Json = False,
) -> None:
    """Create a small study that runs as it is. Never overwrites a file."""
    from .templates import create

    made = create(folder, name)
    if json_:
        show.data({"created": [str(path) for path in made]})
        return
    for path in made:
        show.say(f"created {path}")
    where = f"cd {folder} && " if folder != Path() else ""
    show.say(f"Next: {where}sendit run study.toml --practice")


@app.command()
def new(
    name: Annotated[str, typer.Argument(help="Such as slot-vs-lfu, or memory/slot-vs-lfu")],
    template: Annotated[
        Template, typer.Option(help="basic: one small study. compare: rivals, a claim and an audit")
    ] = Template.BASIC,
    into: Annotated[
        Path | None, typer.Option("--in", help="Workspace. Default: the nearest experiments/")
    ] = None,
    json_: Json = False,
) -> None:
    """Add an experiment to the experiments/ folder, which is created the first time."""
    made = add(name, template, (into or find_workspace(Path())).resolve())
    if json_:
        show.data(
            {
                "study": made.name,
                "folder": str(made.folder),
                "workspace": str(made.workspace),
                "created": [str(path) for path in made.files],
            }
        )
        return
    for path in made.files:
        show.say(f"created {os.path.relpath(path)}")
    where = shlex.quote(os.path.relpath(made.folder))
    show.say(f"Next: cd {where} && sendit run study.toml --practice")


@app.command()
def doctor(target: TargetName = None, json_: Json = False) -> int:
    """Check tools, connections and credentials, without printing any secret."""
    from .doctor import examine

    found = examine(target)
    if json_:
        show.data(found)
    else:
        rows = [("ok" if i["ok"] else "PROBLEM", i["name"], i["detail"]) for i in found]
        show.table(("", "Check", "Detail"), rows)
    return 0 if all(item["ok"] for item in found) else 1


@app.command()
def plan(
    study: StudyFile = Path("study.toml"),
    target: TargetName = None,
    practice: Annotated[bool, typer.Option(help="Plan the small practice version")] = False,
    confirm: Annotated[bool, typer.Option(help="Plan the frozen confirm run")] = False,
    seeds: Seeds = None,
    arm: Arms = None,
    json_: Json = False,
) -> None:
    """Show jobs, reuse, time, cost and protections. Spends nothing."""
    mode = pick_mode(practice=practice, confirm=confirm)
    with Client(study.parent) as client:
        loaded = Study.load(study)
        chosen = client.target(target)
        if mode is Mode.CONFIRM:
            report = client.plan_confirm(loaded, chosen)
        else:
            selection = Selection(mode=mode, seeds=seed_list(seeds), arms=split(arm))
            report = client.plan(loaded, chosen, selection)
    if json_:
        show.data(report.view())
    else:
        print_plan(report)
    if report.problems:
        raise NotReadyError(report.problems)


@app.command("run")
def run_command(
    study: StudyFile = Path("study.toml"),
    target: TargetName = None,
    practice: Annotated[bool, typer.Option(help="Run the small practice version")] = False,
    confirm: Annotated[bool, typer.Option(help="Run the frozen plan")] = False,
    tune: Annotated[bool, typer.Option(help="Tune every arm equally")] = False,
    trials: Annotated[int | None, typer.Option(help="With --tune: trials for each arm")] = None,
    seeds: Seeds = None,
    arm: Arms = None,
    detach: Annotated[bool, typer.Option("--detach", "-d", help="Start it and leave")] = False,
    max_usd: Annotated[float | None, typer.Option(help="Never spend more than this")] = None,
    request_id: Annotated[
        str | None, typer.Option(help="Repeating a request with the same ID starts nothing new")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before spending")] = False,
    json_: Json = False,
) -> int:
    """Start a study, or continue it where it stopped."""
    mode = pick_mode(practice=practice, confirm=confirm)
    with Client(study.parent) as client:
        need_coordinator(client)
        loaded = Study.load(study)
        chosen = client.target(target)
        options: dict[str, Any] = {"max_usd": max_usd, "request_id": request_id}
        if tune:
            if mode is not Mode.EXPLORE:
                raise ConfigError("--tune explores, so it cannot be combined with another mode")
            report = client.plan_tuning(loaded, chosen, arms=split(arm), trials=trials, **options)
        elif mode is Mode.CONFIRM:
            report = client.plan_confirm(loaded, chosen, **options)
        else:
            selection = Selection(mode=mode, seeds=seed_list(seeds), arms=split(arm))
            report = client.plan(loaded, chosen, selection, **options)
        return launch(client, report, detach=detach, max_usd=max_usd, yes=yes, json_=json_)


@app.command()
def search(
    study: StudyFile = Path("study.toml"),
    target: TargetName = None,
    detach: Annotated[bool, typer.Option("--detach", "-d", help="Start it and leave")] = False,
    max_usd: Annotated[float | None, typer.Option(help="Never spend more than this")] = None,
    request_id: Annotated[
        str | None, typer.Option(help="Repeating a request with the same ID starts nothing new")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before spending")] = False,
    json_: Json = False,
) -> int:
    """Search for good settings, adding trials as results come in."""
    with Client(study.parent) as client:
        need_coordinator(client)
        options = {"max_usd": max_usd, "request_id": request_id}
        report = client.plan_search(Study.load(study), client.target(target), **options)
        code = launch(
            client, report, detach=detach, max_usd=max_usd, yes=yes, json_=json_, quiet=not detach
        )
        if not detach:
            show_trials(client.call("trials", run=client.newest(report.submission.request_id)))
    return code


@app.command()
def trials(run: RunName = "", json_: Json = False) -> None:
    """Show a search's trials, best first."""
    del json_
    with Client() as client:
        show_trials(client.call("trials", run=run))


def show_trials(found: dict[str, Any]) -> None:
    """Print trials as a table, or as JSON."""
    if show.Mode.json:
        show.data(found)
        return
    rows = []
    for item in found["trials"]:
        settings = " ".join(f"{name}={value}" for name, value in item["params"].items())
        value = "" if item["value"] is None else f"{item['value']:.6g}"
        rows.append((str(item["trial"]), item["arm"] or "", settings, value, item["status"]))
    show.table(("Trial", "Arm", "Settings", "Value", "Status"), rows)


def launch(
    client: Client,
    report: Report,
    *,
    detach: bool,
    max_usd: float | None,
    yes: bool,
    json_: bool,
    quiet: bool = False,
) -> int:
    """Check, ask before spending, start, and follow unless told to leave."""
    if not json_:
        print_plan(report)
    if report.problems:
        raise NotReadyError(report.problems)
    if report.paid:
        agree_to_spend(report, max_usd=max_usd, yes=yes)
    run_id = client.submit(report.submission)
    if detach:
        if json_:
            show.data({"run": run_id, "ceiling_usd": report.ceiling_usd})
        else:
            show.say(f"Started {run_id}. Watch it with: sendit attach {run_id}")
        return 0
    show.say(f"Started {run_id}. It carries on if you close this window")
    return follow(client, run_id, json_=json_, quiet=quiet)


def agree_to_spend(report: Report, *, max_usd: float | None, yes: bool) -> None:
    """Make sure a person or an explicit limit agreed to the cost."""
    if yes or max_usd is not None and not sys.stdin.isatty():
        if yes and not sys.stdin.isatty() and max_usd is None:
            raise NotReadyError(["a paid run without a terminal needs --max-usd"])
        return
    if not sys.stdin.isatty() or show.Mode.json:
        raise NotReadyError(
            [f"this can cost up to ${report.ceiling_usd:.2f}. Without a terminal, say so: "
             f"--max-usd {report.ceiling_usd:.2f}"]
        )  # fmt: skip
    if not typer.confirm(f"Spend up to ${report.ceiling_usd:.2f}?", err=True):
        raise typer.Abort


def follow(client: Client, run_id: str, *, json_: bool = False, quiet: bool = False) -> int:
    """Print progress until a run ends. Returns 0 only if every job finished."""
    seen: dict[str, str] = {}
    last = ""

    def say(line: dict[str, Any]) -> None:
        for text in line["text"].splitlines():
            show.say(f"{line['job']} | {text}")

    status: dict[str, Any] = {}
    for status in client.follow(run_id, say=say):
        for item in status["job_list"]:
            if seen.get(item["key"]) != item["status"] and item["status"] not in ("waiting",):
                note = " (already done)" if item["reused"] else ""
                show.say(f"{item['key']}: {item['status']}{note}")
            seen[item["key"]] = item["status"]
        line = show.run_line(status)
        if line != last:
            show.say(line, "dim")
            last = line
    if json_:
        if not quiet:
            show.data(status)
    else:
        show.failures(status)
        reason = f": {status['reason']}" if status["reason"] else ""
        show.say(f"{run_id} {status['outcome']}{reason}", "bold")
    return 0 if status.get("outcome") == "done" else 1


@app.command()
def smoke(
    study: StudyFile = Path("study.toml"),
    target: TargetName = None,
    max_usd: Annotated[float | None, typer.Option(help="Never spend more than this")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before spending")] = False,
    json_: Json = False,
) -> int:
    """Run the self-test and one tiny seed on one real machine, and measure it."""
    from .smoke import advice, plan_smoke

    with Client(study.parent) as client:
        report = plan_smoke(client, Study.load(study), client.target(target), max_usd)
        code = launch(
            client, report, detach=False, max_usd=max_usd, yes=yes, json_=json_, quiet=json_
        )
        found = advice(client.status(client.newest(report.submission.request_id)))
    if json_:
        show.data(found)
    else:
        for text in found["advice"]:
            show.say(text)
    return code


# Watching


@app.command()
def status(
    run: RunName = "",
    all_: Annotated[bool, typer.Option("--all", "-a", help="List every run")] = False,
    peek: Annotated[bool, typer.Option(help="Show a confirm run's scores early")] = False,
    json_: Json = False,
) -> None:
    """Show a run's jobs and machines, or list all runs."""
    with Client() as client:
        if all_:
            runs = client.call("runs", limit=200)
            if json_:
                show.data(runs)
                return
            rows = [
                (
                    r["run"],
                    r["study"],
                    r["mode"],
                    "running" if r["active"] else r["outcome"],
                    f"{r['jobs'].get('done', 0)}/{r['jobs']['total']}",
                    f"${r['spent_usd']:.2f}",
                    show.since(r["submitted_at"]) + " ago",
                )
                for r in runs
            ]
            show.table(("Run", "Study", "Mode", "Status", "Done", "Spent", "Started"), rows)
            return
        if peek:
            client.call("peek", run=run)
        found = client.status(run)
    if json_:
        show.data(found)
    else:
        show.run_status(found)


@app.command()
def logs(
    run: RunName = "",
    job: Annotated[str | None, typer.Argument(help="Job key or the start of its ID")] = None,
    follow_: Annotated[bool, typer.Option("--follow", "-f", help="Keep printing")] = False,
    json_: Json = False,
) -> None:
    """Print what jobs wrote."""

    def say(line: dict[str, Any]) -> None:
        if json_:
            sys.stdout.write(json.dumps(line) + "\n")
            return
        for text in line["text"].splitlines():
            show.say(text if job else f"{line['job']} | {text}")

    with Client() as client:
        for _ in client.follow(run, job=job, say=say):
            if not follow_:
                return


@app.command()
def attach(run: RunName = "", json_: Json = False) -> int:
    """Follow a run from any computer until it ends."""
    with Client() as client:
        return follow(client, client.status(run)["run"], json_=json_)


# Stopping


@app.command()
def cancel(
    run: Annotated[str, typer.Argument(help="Run ID")],
    jobs: Annotated[list[str] | None, typer.Argument(help="Only these jobs")] = None,
    reason: Annotated[str, typer.Option(help="Why, for the record")] = "",
    json_: Json = False,
) -> None:
    """Stop a run or some of its jobs. Finished results stay."""
    with Client() as client:
        found = client.call("cancel", run=run, jobs=jobs or [], reason=reason)
    if json_:
        show.data(found)
    else:
        what = f"{len(jobs)} jobs of {found['run']}" if jobs else found["run"]
        done = "was already finished" if not found["active"] and not jobs else "is stopping"
        show.say(f"{what} {done}")


@app.command()
def down(run: RunName = "", json_: Json = False) -> int:
    """Stop a run and wait until all of its machines are gone."""
    with Client() as client:
        found = client.status(run)
        if found["active"]:
            client.call("cancel", run=found["run"], reason="sendit down")
            found = client.wait(found["run"], timeout=600)
        left = [n["name"] for n in found["machines"] if n["status"] != "released"]
        strays = client.call("strays")
        mine = [s["name"] for s in strays["strays"] if f"-{found['run']}-" in s["name"]]
        if mine:
            client.call("reap", names=mine)
    released = len([n for n in found["machines"] if not n["no_stock"]])
    if json_:
        show.data({"run": found["run"], "left": left, "released": released, "strays": mine})
    else:
        show.say(f"{found['run']}: {released} machines released, {len(left)} left")
    return 1 if left else 0


@app.command()
def reap(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Release without asking")] = False,
    json_: Json = False,
) -> int:
    """Find machines of ours that no run needs, and release them."""
    with Client() as client:
        found = client.call("strays")
        names = [stray["name"] for stray in found["strays"]]
        if names and not json_:
            show.table(
                ("Machine", "Provider", "$/hour"),
                [(s["name"], s["provider"], s["hourly_usd"]) for s in found["strays"]],
            )
        released: list[str] = []
        ask = not yes and not json_ and sys.stdin.isatty()
        if names and (yes or ask and typer.confirm(f"Release {len(names)} machines?", err=True)):
            done = client.call("reap", names=names)
            released = [stray["name"] for stray in done["released"]]
    for name, problem in found["problems"].items():
        show.warn(f"could not ask {name}: {problem}")
    if json_:
        show.data({**found, "released": released})
    else:
        show.say(f"{len(names)} leftover machines found, {len(released)} released")
    return 1 if len(released) < len(names) or found["problems"] else 0


def request() -> str:
    """Return a fresh request ID."""
    return uuid.uuid4().hex


def need_coordinator(client: Client) -> None:
    """Connect, offering to create the coordinator that sendit.toml names if there is none."""
    try:
        _ = client.connection
    except NoCoordinatorError:
        # Without a terminal, nothing is ever created on its own.
        if show.Mode.json or not sys.stdin.isatty():
            raise
        manager = HostManager(client.settings, say=show.say)
        coordinator.agree(manager, "Create this coordinator now?", yes=False)
        manager.up()


rigor.register(app)
app.command("export")(connect.export)
app.command("mcp")(connect.mcp)
app.add_typer(
    coordinator.group,
    name="coordinator",
    help="Manage the always-on coordinator.",
    no_args_is_help=True,
)
