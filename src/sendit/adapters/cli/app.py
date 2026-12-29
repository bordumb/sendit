"""The `sendit` command.

Exit codes: 0 done, 1 the run or check failed, 2 a file or option is wrong, 3 refused by a
rule, a budget or a permission, 4 the coordinator or a credential could not be reached.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
import uuid
from pathlib import Path, PurePosixPath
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
from . import catalog, connect, coordinator, rigor, show
from .profile import record_time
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
    show.say(f"Next: {where}sendit run --practice")


@app.command()
def new(
    name: Annotated[str, typer.Argument(help="Such as slot-vs-lfu. A number is added in front")],
    template: Annotated[
        Template, typer.Option(help="basic: one small study. compare: rivals, a claim and an audit")
    ] = Template.BASIC,
    tag: Annotated[
        list[str] | None,
        typer.Option("--tag", help="Tag for filtering in `sendit list` (repeatable)"),
    ] = None,
    from_: Annotated[
        str | None,
        typer.Option("--from", help="Copy setup from an earlier experiment, e.g. 00001_base@v1"),
    ] = None,
    into: Annotated[
        Path | None, typer.Option("--in", help="Workspace. Default: the nearest experiments/")
    ] = None,
    json_: Json = False,
) -> None:
    """Add the next numbered experiment to experiments/, such as 00001_slot-vs-lfu."""
    workspace = (into or find_workspace(Path())).resolve()
    made = add(name, template, workspace, tags=tag or (), follows=from_)
    index_path = catalog.write_index(made.workspace)
    files = [*made.files, index_path]
    if json_:
        show.data(
            {
                "study": made.name,
                "folder": str(made.folder),
                "workspace": str(made.workspace),
                "tags": list(made.tags),
                "follows": made.follows,
                "index": str(index_path),
                "created": [str(path) for path in files],
            }
        )
        return
    for path in files:
        show.say(f"created {os.path.relpath(path)}")
    where = shlex.quote(os.path.relpath(made.folder))
    show.say(f"Next: cd {where} && sendit run --practice")


@app.command("list")
def list_experiments(
    tag: Annotated[str | None, typer.Option("--tag", help="Filter experiments by tag")] = None,
    into: Annotated[
        Path | None, typer.Option("--in", help="Workspace. Default: the nearest experiments/")
    ] = None,
    json_: Json = False,
) -> None:
    """List experiments with versions, kind, status, test touches, results, and refresh INDEX.md."""
    workspace = (into or find_workspace(Path())).resolve()
    rows = catalog.collect_catalog(workspace)
    if workspace.is_dir():
        catalog.write_index(workspace, rows)
    rows = catalog.filter_rows(rows, tag)
    if json_:
        show.data(rows)
        return
    if not rows:
        show.say("No experiments found.")
        return
    table_rows = [
        (
            row["number"],
            row["name"],
            row["version"],
            row["kind"],
            row["status"],
            catalog.format_touches(row["test_touches"]),
            row["result"] or "-",
            row["runs"],
            ", ".join(row["tags"]) if row["tags"] else "-",
            row["follows"] or "-",
        )
        for row in rows
    ]
    show.table(
        ("#", "Name", "Version", "Kind", "Status", "Test Touches", "Result", "Runs", "Tags", "Follows"),
        table_rows,
    )
    for row in rows:
        if row["hardware_mixed"]:
            show.warn(f"{row['study']} {row['version']} ran across mixed hardware/CUDA stacks")


@app.command()
def versions(
    experiment: Annotated[
        str | None,
        typer.Argument(help="Experiment name or number. Default: current folder's study.toml"),
    ] = None,
    into: Annotated[
        Path | None, typer.Option("--in", help="Workspace. Default: the nearest experiments/")
    ] = None,
    json_: Json = False,
) -> None:
    """Show immutable versions (v1, v2, ...) of an experiment with changes, hardware and results."""
    found = catalog.inspect_versions(experiment, cwd=Path.cwd(), workspace=into)
    if json_:
        show.data(found)
        return
    touches = found["test_touches"]
    header: list[tuple[str, str]] = [("Study", found["study"])]
    if found["follows"]:
        header.append(("Follows", found["follows"]))
    if found["tags"]:
        header.append(("Tags", ", ".join(found["tags"])))
    header.append(
        (
            "Test touches",
            f"{touches['total']} (own {touches['own']}, lineage {touches['inherited']})",
        )
    )
    show.labelled(header)
    if not found["versions"]:
        show.say("No real runs recorded yet (practice runs do not bump versions).")
        return
    show.say()
    rows = []
    for item in found["versions"]:
        hw_labels = ", ".join(item["hardware"]["labels"]) or "-"
        reused = (
            f"{item['reused_jobs']} ({', '.join(item['reused_from'])})"
            if item["reused_jobs"] and item["reused_from"]
            else (str(item["reused_jobs"]) if item["reused_jobs"] else "-")
        )
        rows.append(
            (
                item["version"],
                item["kind"],
                item["status"],
                ", ".join(item["changed"]),
                hw_labels,
                reused,
                "yes" if item["touched_test"] else "no",
                item["result"] or "-",
            )
        )
    show.table(
        ("Version", "Kind", "Status", "Changed", "Hardware", "Reused", "Test", "Result"),
        rows,
    )
    for item in found["versions"]:
        if item["hardware"]["mixed"]:
            show.warn(f"{item['version']}: {item['hardware']['warning']}")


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
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Disable automatic images and ignore target cache volume constraints")
    ] = False,
    json_: Json = False,
) -> None:
    """Show jobs, reuse, time, cost and protections. Spends nothing."""
    mode = pick_mode(practice=practice, confirm=confirm)
    with Client(study.parent) as client:
        loaded = Study.load(study)
        chosen = client.target(target)
        if no_cache and chosen.cache is not None:
            chosen = chosen.model_copy(update={"cache": None})
        if mode is Mode.CONFIRM:
            report = client.plan_confirm(loaded, chosen)
        else:
            selection = Selection(mode=mode, seeds=seed_list(seeds), arms=split(arm))
            report = client.plan(loaded, chosen, selection, auto_image=not no_cache)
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
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Disable automatic images and ignore target cache volume constraints")
    ] = False,
    json_: Json = False,
) -> int:
    """Start a study, or continue it where it stopped."""
    mode = pick_mode(practice=practice, confirm=confirm)
    with Client(study.parent) as client:
        need_coordinator(client)
        loaded = Study.load(study)
        chosen = client.target(target)
        if no_cache and chosen.cache is not None:
            chosen = chosen.model_copy(update={"cache": None})
        options: dict[str, Any] = {"max_usd": max_usd, "request_id": request_id}
        if tune:
            if mode is not Mode.EXPLORE:
                raise ConfigError("--tune explores, so it cannot be combined with another mode")
            report = client.plan_tuning(loaded, chosen, arms=split(arm), trials=trials, **options)
        elif mode is Mode.CONFIRM:
            report = client.plan_confirm(loaded, chosen, **options)
        else:
            selection = Selection(mode=mode, seeds=seed_list(seeds), arms=split(arm))
            report = client.plan(loaded, chosen, selection, auto_image=not no_cache, **options)
        return launch(client, report, detach=detach, max_usd=max_usd, yes=yes, json_=json_, refresh=study.parent)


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
    refresh: Path | None = None,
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
        code = 0
    else:
        show.say(f"Started {run_id}. It carries on if you close this window")
        code = follow(client, run_id, json_=json_, quiet=quiet)
    if refresh is not None:
        start = time.monotonic()
        catalog.refresh_index(refresh)
        record_time(refresh, run_id, "catalog", start)
    return code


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
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    study: StudyFile = Path("study.toml"),
    target: TargetName = None,
    max_usd: Annotated[float | None, typer.Option(help="Never spend more than this")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before spending")] = False,
    json_: Json = False,
) -> int:
    """Run the self-test and one tiny seed on one real machine, and measure it."""
    from .smoke import advice, plan_smoke, query_alternatives

    with Client(study.parent) as client:
        chosen_target = client.target(target)
        if no_cache:
            chosen_target = chosen_target.model_copy(update={"cache": None})
        report = plan_smoke(client, Study.load(study), chosen_target, max_usd, auto_image=not no_cache)
        code = launch(
            client, report, detach=False, max_usd=max_usd, yes=yes, json_=json_, quiet=json_
        )
        status = client.status(client.newest(report.submission.request_id))
        alts = query_alternatives(client, status, chosen_target)
        found = advice(status, alternatives=alts)
    if json_:
        show.data(found)
    else:
        for text in found["advice"]:
            show.say(text)
    return code


@app.command("pipeline")
def pipeline_command(
    target: TargetName = None,
    max_usd: Annotated[float | None, typer.Option(help="Combined smoke and main budget")] = None,
    config: Annotated[Path | None, typer.Option(help="Trusted local TOML checks")] = None,
    approve_smoke: Annotated[bool, typer.Option("--approve-smoke", help="Advance after all configured checks pass")] = False,
    verify_run: Annotated[str | None, typer.Option(help="Only verify an existing run ID")] = None,
    resume_smoke: Annotated[Path | None, typer.Option(help="Recheck a released smoke from an interrupted pipeline receipt")] = None,
    allow_verifier_change: Annotated[bool, typer.Option("--allow-verifier-change", help="Accept a changed local verify command or script on recovery")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Accept spending within the cap")] = False,
    json_: Json = False,
) -> None:
    """Practice, plan, verify smoke, run and review one exploratory study."""
    from .evidence import Checks, Journal
    from .pipeline import pipeline

    if resume_smoke is not None and config is None:
        raise ValueError("--resume-smoke requires an explicit trusted --config")
    checks = Checks.load(config)
    study = Study.load("study.toml")
    journal = Journal(study.root)
    def consent(report: Report) -> None:
        agree_to_spend(report, max_usd=report.submission.max_usd, yes=yes)

    try:
        with Client() as client:
            need_coordinator(client)
            pipeline(
                client, study, target, checks, journal, limit=max_usd, approve_smoke=approve_smoke,
                verify_run=verify_run, no_cache=no_cache, consent=consent,
                resume_smoke=resume_smoke, allow_verifier_change=allow_verifier_change,
            )
    except BaseException:
        show.warn(f"Workflow stopped. Inspect {journal.path}")
        raise
    if json_:
        show.data(journal.data)
    else:
        show.say(f"Research decision — {journal.data['decision']}")


@app.command("handoff")
def handoff_command(
    receipt: Annotated[Path, typer.Argument(help="Current study pipeline receipt")],
    config: Annotated[Path, typer.Option("--config", help="Trusted local task configuration")],
    wait_seconds: Annotated[int, typer.Option(min=0, max=86400, help="Prepare while waiting for verified main results")] = 0,
    json_: Json = False,
) -> None:
    """Prepare local follow-ups, then run independent analyses and reviews."""
    from .handoff import handoff

    packet = handoff(Study.load("study.toml").root, receipt, config, wait_seconds)
    if json_:
        show.data(packet)
    else:
        show.say(f"Review packet ready: {packet['folder']}")


@app.command("profile")
def profile_command(
    last: Annotated[int, typer.Option(min=1, max=500, help="Most recent runs")] = 20,
    json_: Json = False,
) -> None:
    """Show workflow time, estimated costs and startup comparisons."""
    from .profile import display, profile

    with Client() as client:
        report = profile(client, last)
    if json_:
        show.data(report)
    else:
        display(report)


# Watching


@app.command()
def status(
    run: RunName = "",
    all_: Annotated[bool, typer.Option("--all", "-a", help="List every run")] = False,
    peek: Annotated[bool, typer.Option(help="Show a confirm run's scores early")] = False,
    watch: Annotated[
        bool,
        typer.Option("--watch", "-w", help="Refresh live until the run finishes"),
    ] = False,
    interval: Annotated[
        float,
        typer.Option("--interval", help="Refresh interval in seconds for --watch"),
    ] = 2.0,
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
        if watch:
            _watch_status(client, run, interval=max(0.2, interval), json_=json_)
            return
        found = client.status(run)
    if json_:
        show.data(found)
    else:
        show.run_status(found)


def _watch_status(client: Client, run: str, *, interval: float, json_: bool) -> None:
    """Poll `status` until completion: live in-place Rich dashboard on TTY, plain lines otherwise."""
    import time as _time

    found = client.status(run)
    run_id = found["run"]
    if json_:
        show.data(found)
        while found.get("active"):
            _time.sleep(interval)
            found = client.status(run_id)
            show.data(found)
        return
    if not sys.stdout.isatty():
        last_line = ""
        while True:
            line = show.run_line(found)
            if line != last_line:
                show.say(line)
                last_line = line
            if not found.get("active"):
                show.run_status(found)
                return
            _time.sleep(interval)
            found = client.status(run_id)
    from rich.live import Live

    with Live(show.render_status(found), console=show.out, refresh_per_second=2) as live:
        while found.get("active"):
            _time.sleep(interval)
            found = client.status(run_id)
            live.update(show.render_status(found))


@app.command()
def metrics(
    run: RunName = "",
    metric: Annotated[
        list[str] | None,
        typer.Option("--metric", "-m", help="Filter to one or more metric names"),
    ] = None,
    group: Annotated[
        str | None,
        typer.Option("--group", "-g", help="Filter to a metric group or namespace prefix"),
    ] = None,
    arm: Annotated[str | None, typer.Option("--arm", help="Filter to one arm")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Filter to one seed")] = None,
    job: Annotated[str | None, typer.Option("--job", "-j", help="Only this job key or ID prefix")] = None,
    sparkline: Annotated[
        bool, typer.Option("--sparkline", help="Show per-job Unicode sparklines")
    ] = False,
    full: Annotated[
        bool, typer.Option("--full", help="Load full-resolution history from metrics.jsonl")
    ] = False,
    format_: Annotated[
        str, typer.Option("--format", help="Output format: text, csv, or json")
    ] = "text",
    peek: Annotated[bool, typer.Option(help="Show a confirm run's hidden metrics early")] = False,
    json_: Json = False,
) -> None:
    """Inspect live or completed metric histories across arms and seeds."""
    fmt = "json" if json_ else format_.lower()
    if fmt not in ("text", "csv", "json"):
        raise ConfigError(f"unknown format {format_!r}. Choose text, csv, or json")
    with Client() as client:
        if peek:
            client.call("peek", run=run)
        found = client.call(
            "metrics",
            run=run,
            metrics=list(metric or ()),
            group=group,
            arm=arm,
            seed=seed,
            job=job,
            full=full,
        )
    show.metrics_table(found, sparkline_flag=sparkline, format_name=fmt)


@app.command()
def logs(
    run: RunName = "",
    job: Annotated[str | None, typer.Argument(help="Job key or the start of its ID")] = None,
    follow_: Annotated[bool, typer.Option("--follow", "-f", help="Keep printing")] = False,
    events: Annotated[
        bool, typer.Option("--events", help="Print discrete ctx['event'] milestones instead of logs")
    ] = False,
    json_: Json = False,
) -> None:
    """Print what jobs wrote, or discrete milestone events with --events."""
    if events:
        with Client() as client:
            found = client.call("logs", run=run, job=job)
        items = found.get("events") or []
        if json_:
            show.data(items)
            return
        if not items:
            show.say("No milestone events recorded.")
            return
        rows = [
            (
                ev["job"],
                ev["name"],
                " ".join(f"{k}={v}" for k, v in (ev.get("data") or {}).items()),
            )
            for ev in items
        ]
        show.table(("Job", "Event", "Data"), rows)
        return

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


@app.command()
def ui(
    port: Annotated[
        int | None,
        typer.Option("--port", "-p", help="Local port on 127.0.0.1 (default 8484 or next free)"),
    ] = None,
    no_open: Annotated[
        bool,
        typer.Option("--no-open", help="Print the login URL without opening a browser tab"),
    ] = False,
) -> None:
    """Open the read-only localhost dashboard in your browser."""
    import time as _time
    import webbrowser

    from ..ui.server import ClientUIBackend, start_ui_server

    server = start_ui_server(
        ClientUIBackend(Path.cwd()),
        port=8484 if port is None else port,
        strict_port=port is not None,
    )
    try:
        show.say(f"Dashboard (read-only): {server.auth_url}", "bold")
        show.say("Press Ctrl+C to stop the dashboard (background runs continue).", "dim")
        if not no_open:
            webbrowser.open(server.auth_url)
        while True:
            _time.sleep(0.5)
    except KeyboardInterrupt:
        show.say("\nStopped dashboard.")
    finally:
        server.close()


_MAX_CAT_BYTES = 2 * 1024 * 1024


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _match_file(items: list[dict[str, Any]], query: str) -> dict[str, Any]:
    exact = [
        item
        for item in items
        if query in (item["path"], item["output"], PurePosixPath(item["path"]).name)
    ]
    if not exact:
        known = ", ".join(sorted({item["path"] for item in items})[:10]) or "none"
        raise ConfigError(f"no saved file matching {query!r}. Available: {known}")
    if len(exact) > 1:
        choices = ", ".join(f"{item['job']}:{item['path']}" for item in exact[:6])
        raise ConfigError(
            f"{query!r} matches {len(exact)} files ({choices}). Narrow with --job or full path"
        )
    return exact[0]


def _safe_relative(path: str) -> PurePosixPath:
    rel = PurePosixPath(path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ConfigError(f"unsafe file path {path!r}")
    return rel


@app.command()
def files(
    run: RunName = "",
    job: Annotated[str | None, typer.Option("--job", "-j", help="Only this job key or ID prefix")] = None,
    cat: Annotated[
        str | None,
        typer.Option("--cat", help="Print one saved file to stdout (by output name or path)"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Copy matching saved files into this folder"),
    ] = None,
    json_: Json = False,
) -> None:
    """Inspect or copy a run's saved job outputs, records and checkpoints (read-only)."""
    if cat is not None and out is not None:
        raise ConfigError("choose either --cat or --out")
    with Client() as client:
        found = client.call("files", run=run, job=job)
        items: list[dict[str, Any]] = found["files"]
        if cat is not None:
            chosen = _match_file(items, cat)
            if not chosen["stored"]:
                raise ConfigError(f"{chosen['path']} is no longer in the store (files were deleted)")
            if chosen["size"] > _MAX_CAT_BYTES:
                raise ConfigError(
                    f"{chosen['path']} is {_human_size(chosen['size'])}, too large for --cat. "
                    "Copy it to disk with --out DIR"
                )
            raw = client.connection.files.read(chosen["sha256"])
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ConfigError(
                    f"{chosen['path']} is binary data. Copy it to disk with --out DIR"
                ) from exc
            if json_:
                show.data({**chosen, "content": text})
            else:
                sys.stdout.write(text)
                if text and not text.endswith("\n"):
                    sys.stdout.write("\n")
            return
        if out is not None:
            start = time.monotonic()
            dest_root = out.resolve()
            dest_root.mkdir(parents=True, exist_ok=True)
            copied: list[str] = []
            jobs_seen = {item["job"] for item in items}
            for item in items:
                if not item["stored"]:
                    continue
                rel = _safe_relative(item["path"])
                target = (
                    dest_root / rel
                    if len(jobs_seen) == 1
                    else dest_root / _safe_relative(item["job"]) / rel
                )
                client.connection.files.fetch(item["sha256"], target)
                copied.append(str(target))
            record_time(Path.cwd(), found["run"], "export", start)
            if json_:
                show.data({"run": found["run"], "out": str(dest_root), "copied": copied})
            else:
                show.say(f"Copied {len(copied)} files of {found['run']} to {out}")
            return
    if json_:
        show.data(found)
        return
    if not items:
        show.say(f"{found['run']}: no saved files yet.")
        return
    rows = [
        (
            item["job"],
            item["output"],
            item["path"],
            item["kind"],
            _human_size(item["size"]),
            item["sha256"][:12] + ("" if item["stored"] else " (deleted)"),
        )
        for item in items
    ]
    show.table(("Job", "Output", "Path", "Kind", "Size", "SHA-256"), rows)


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


image_app = typer.Typer(
    no_args_is_help=True,
    help="Pre-bake and inspect content-addressed environment images.",
)


@image_app.command("bake")
def image_bake(
    target: TargetName = None,
    study: StudyFile = Path("study.toml"),
    registry: Annotated[
        str, typer.Option("--registry", help="Container registry repository (e.g. ghcr.io/user/sendit-envs)")
    ] = "",
    platform: Annotated[str, typer.Option(help="Target container platform")] = "linux/amd64",
    builder: Annotated[str, typer.Option(help="docker or remote")] = "docker",
    push: Annotated[bool, typer.Option("--push/--no-push", help="Push image to registry")] = True,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print Dockerfile and env_hash without building")
    ] = False,
    json_: Json = False,
) -> None:
    """Build or reuse a deterministic pre-baked container image for a study's lockfile."""
    from ..base_images import base_image
    from ..config import load_settings
    from ..home import Home
    from ..images import bake_image

    if not registry.strip():
        raise ConfigError("pass --registry (e.g. --registry ghcr.io/myuser/sendit-envs)")
    loaded = Study.load(study)
    settings = load_settings(study.parent)
    home = Home.default(settings.project)
    document = loaded.document
    if target is not None:
        with Client(study.parent) as client:
            base = base_image(client.target(target), document.environment.image)
        env = document.environment.model_copy(update={"image": base})
        document = document.model_copy(update={"environment": env})
    result = bake_image(
        loaded.root,
        document,
        registry.strip(),
        home_root=home.root,
        builder=builder,
        platform=platform,
        push=push,
        dry_run=dry_run,
    )
    if json_:
        show.data(result)
        return
    for note in result.get("warnings", ()):
        show.warn(note)
    status = "reused from registry" if result.get("cached") else ("dry-run" if dry_run else "baked")
    show.labelled(
        [
            ("Status", status),
            ("Env hash", result["env_hash"]),
            ("Baked image", result["baked_image"]),
        ]
    )
    if dry_run and result.get("dockerfile"):
        show.say()
        show.say(result["dockerfile"].rstrip())


@image_app.command("prepare")
def image_prepare(
    registry: Annotated[str, typer.Option(help="Trusted repository, without a tag or digest")],
    studies: Annotated[
        list[Path] | None, typer.Argument(help="Study files in one workspace")
    ] = None,
    target: Annotated[
        str, typer.Option("--target", "-t", help="Runpod target file or name")
    ] = "runpod",
    check: Annotated[
        bool, typer.Option(help="Exit 1 unless every image is registered and verified")
    ] = False,
    register: Annotated[
        str | None, typer.Option(help="Record a trusted REPO@sha256:... after checking its tag")
    ] = None,
    publish: Annotated[
        str | None, typer.Option(help="Build and push one missing environment by reviewed hash")
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Group pinned inputs without registry or catalog access"),
    ] = False,
    base_digest: Annotated[
        str | None,
        typer.Option(help="Pinned default Runpod base for --offline studies without image"),
    ] = None,
    json_: Json = False,
) -> None:
    """Check shared Runpod environments. Read-only unless you pass --register or --publish."""
    from ..environment_reuse import prepare

    if check and (register is not None or publish is not None):
        raise ConfigError("--check is read-only")
    if check and offline:
        raise ConfigError("--check requires online verification")
    groups = prepare(
        studies or [],
        target,
        registry,
        register=register,
        publish=publish,
        offline=offline,
        base_digest=base_digest,
    )
    if json_:
        show.data(groups)
    else:
        for group in groups:
            show.labelled(
                [
                    ("Status", group["status"]),
                    ("Studies", ", ".join(group["studies"])),
                    ("Environment", group["env_hash"]),
                    ("Base", group["base_image"]),
                    ("Python", group["python"]),
                    ("Lock SHA-256", group["lock_sha256"]),
                    ("Registry tag", group["tag"]),
                    ("Registry digest", group["baked_image"] or "unavailable"),
                ]
            )
            if group["status"] == "missing":
                for note in group["warnings"]:
                    show.warn(note)
                show.say(group["dockerfile"].rstrip())
                show.say(f"After reviewing the lock and build, add --publish {group['env_hash']}")
            elif group["status"] == "unverified":
                show.warn(
                    "Registry lookup failed. Check connectivity and public read access, then retry."
                )
            elif group["status"] == "unregistered":
                show.say(
                    "Verify the publisher's digest independently before using --register REPO@sha256:..."
                )
            elif group["status"] == "conflict":
                show.warn(
                    "Registry and catalog disagree. Check the recorded digest with sendit image list."
                )
    if check and any(group["status"] != "ready" for group in groups):
        raise typer.Exit(1)


@image_app.command("list")
def image_list(json_: Json = False) -> None:
    """List pre-baked environment images recorded for this workspace."""
    from ..config import load_settings
    from ..home import Home
    from ..images import load_baked_images

    settings = load_settings(Path.cwd())
    home = Home.default(settings.project)
    items = load_baked_images(home.root)
    if json_:
        show.data(items)
        return
    if not items:
        show.say("No baked images recorded yet. Run: sendit image bake --registry ...")
        return
    rows = [
        (item.get("env_hash", ""), item.get("study", ""), item.get("baked_image", ""))
        for item in items
    ]
    show.table(("Env Hash", "Study", "Baked Image"), rows)


rigor.register(app)
app.command("export")(connect.export)
app.command("mcp")(connect.mcp)
app.add_typer(image_app, name="image", help="Pre-bake and inspect environment container images.")
app.add_typer(
    coordinator.group,
    name="coordinator",
    help="Manage the always-on coordinator.",
    no_args_is_help=True,
)
