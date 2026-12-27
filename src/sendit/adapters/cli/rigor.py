"""Commands that keep a study honest, from code checks to the report."""

from __future__ import annotations

import csv
import io
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from ..client import Client, Study
from ..config import ConfigError
from . import catalog, show

StudyFile = Annotated[Path, typer.Argument(help="Study file", show_default="study.toml")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="Do not ask")]
Json = Annotated[bool, typer.Option("--json", help="Print JSON for programs")]

data = typer.Typer(no_args_is_help=True)


def day(at: float | None) -> str:
    """Return a date people can read."""
    return "" if at is None else datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%d")


def agreed(question: str, *, yes: bool) -> bool:
    """Ask, unless told not to. Without a terminal the answer is no."""
    if yes:
        return True
    if show.Mode.json or not sys.stdin.isatty():
        return False
    return typer.confirm(question, err=True)


def show_plan(plan: dict[str, Any]) -> None:
    """Print what a plan tests and what it can detect."""
    odds = {item["claim"]: item for item in plan["outlook"]}
    lines: list[tuple[str, str]] = [("Plan", plan["id"])]
    for text in plan["changes"]:
        lines.append(("Change", text))
    for claim in plan["claims"]:
        rivals = ", ".join(claim["baselines"])
        effect = f"on {claim['metric']} by at least {claim['min_effect']:g}"
        lines.append(("Claim", f"{claim['treatment']} beats {rivals} {effect}"))
        if len(claim["baselines"]) > 1:
            primary = claim["correction"] == "primary"
            text = f"{claim['primary']} alone, named now" if primary else claim["correction"]
            lines.append(("Decided by", text))
        lines += _odds(odds[claim["name"]], claim)
    lines.append(("Jobs", ", ".join(f"{n} {name}" for name, n in plan["jobs"].items())))
    for arm, pick in plan["picks"].items():
        chosen = " ".join(f"{k}={v}" for k, v in pick["params"].items())
        lines.append((f"Arm {arm}", f"{pick['trials']} trials. {chosen or pick['how']}"))
    if plan["sealed"]:
        lines.append(("Sealed data", ", ".join(plan["sealed"])))
    show.labelled(lines)
    show_labels(plan["labels"])


def _odds(item: dict[str, Any], claim: dict[str, Any]) -> list[tuple[str, str]]:
    seeds, effect = item["pairs"], claim["min_effect"]
    if seeds < item["fewest_possible"]:
        text = f"{seeds}, which can never pass. The fewest that can is {item['fewest_possible']}"
        return [("Seeds", text)]
    if item["noise"] is None:
        text = f"{seeds}. Odds unknown: run 3 or more seeds of every arm in explore mode first"
        return [("Seeds", text)]
    noise = f"{item['noise']:.3g} between paired seeds, from {item['noise_pairs']} explore pairs"
    text = f"{seeds}, giving about {item['odds']:.0%} odds of detecting a {effect:g} difference"
    if item["recommended"] is None:
        text += ". No practical number of seeds reaches 80%"
    elif item["recommended"] != seeds:
        text += f". {item['recommended']} seeds would give 80%"
    return [("Noise", noise), ("Seeds", text)]


def show_labels(labels: list[dict[str, Any]], levels: tuple[str, ...] = ()) -> None:
    """Print labels with their fixes and the author's replies."""
    colors = {"serious": "red", "caution": "yellow", "note": "dim"}
    for label in labels:
        if levels and label["level"] not in levels:
            continue
        name = label["level"].upper() if label["level"] == "serious" else label["level"].title()
        show.say(f"{name}  {label['title']}: {label['detail']}", colors[label["level"]])
        show.say(f"    Fix: {label['fix']}")
        for reply in label["replies"]:
            show.say(f"    Reply from {reply['by']}: {reply['text']}")


def freeze(
    study: StudyFile = Path("study.toml"),
    approve: Annotated[str | None, typer.Option(help="Freeze this drafted plan")] = None,
    yes: Yes = False,
    json_: Json = False,
) -> int:
    """Fix the plan before seeing results: claim, settings, seeds and test."""
    return _fix(study, "", approve, yes=yes, json_=json_)


def amend(
    study: StudyFile = Path("study.toml"),
    reason: Annotated[str, typer.Option(help="Why, for the report")] = "",
    approve: Annotated[str | None, typer.Option(help="Freeze this drafted change")] = None,
    yes: Yes = False,
    json_: Json = False,
) -> int:
    """Change the frozen plan. The report lists the change and the reason."""
    if not reason.strip() and approve is None:
        raise ConfigError("say why: --reason '...'")
    return _fix(study, reason, approve, yes=yes, json_=json_)


def _fix(path: Path, reason: str, approve: str | None, *, yes: bool, json_: bool) -> int:
    with Client(path.parent) as client:
        study = Study.load(path)
        name = study.document.study.name
        if approve is None:
            plan = client.draft(study, reason)
        else:
            plan = client.call("plan", study=name, plan=approve)
            if plan is None:
                raise ConfigError(f"there is no drafted plan {approve!r}")
            plan.pop("plan")
        if not json_:
            show_plan(plan)
        can = "approve" in client.connection.hello["powers"]
        question = "Freeze this plan? It can still be amended, and the report shows amendments."
        if can and (approve is not None or agreed(question, yes=yes)):
            plan = client.approve(study, plan["id"])
            proof = client.anchor(study, plan)
            if proof:
                show.say(f"Timestamp: {proof}")
            show.say(f"Frozen as {plan['id']}. Next: sendit run {path} --confirm")
        else:
            who = "Approve it" if can else "Ask a person to approve it"
            command = f"sendit {'amend' if reason else 'freeze'} {path} --approve {plan['id']}"
            show.say(f"Drafted, not frozen. {who}: {command}")
    if json_:
        show.data(plan)
    catalog.refresh_index(path.parent)
    return 0


def check(
    study: StudyFile = Path("study.toml"),
    target: Annotated[str | None, typer.Option("--target", "-t", help="Target")] = None,
    checkpoint: Annotated[
        bool, typer.Option("--checkpoint", help="Run only the kill-and-resume checkpoint parity check")
    ] = False,
    max_usd: Annotated[float | None, typer.Option(help="Never spend more than this")] = None,
    yes: Yes = False,
    json_: Json = False,
) -> int:
    """Test the experiment's own code for leaks, broken scoring, hidden randomness and resume parity."""
    from ...application.checks import judge_checkpoint_check
    from .app import launch

    with Client(study.parent) as client:
        loaded = Study.load(study)
        chosen_target = client.target(target)
        found: list[dict[str, Any]] = []
        if not checkpoint:
            report = client.plan_checks(loaded, chosen_target, max_usd=max_usd)
            launch(client, report, detach=False, max_usd=max_usd, yes=yes, json_=json_, quiet=True)
            found = client.call("check_results", study=loaded.document.study.name)
        if checkpoint or any(s.checkpoint is not None for s in loaded.document.stages):
            ckpt_report = client.plan_checkpoint_check(loaded, chosen_target, max_usd=max_usd)
            launch(
                client,
                ckpt_report,
                detach=False,
                max_usd=max_usd,
                yes=yes,
                json_=json_,
                quiet=True,
            )
            ckpt_status = client.status(client.newest(ckpt_report.submission.request_id))
            found.append(judge_checkpoint_check(ckpt_status).view())
    if json_:
        show.data(found)
    else:
        words = {True: "ok", False: "FAILED", None: "skipped"}
        show.table(
            ("", "Check", "Detail"), [(words[i["ok"]], i["name"], i["detail"]) for i in found]
        )
    return 1 if any(item["ok"] is False for item in found) else 0


def audit(
    study: StudyFile = Path("study.toml"),
    target: Annotated[str | None, typer.Option("--target", "-t", help="Target")] = None,
    max_usd: Annotated[float | None, typer.Option(help="Never spend more than this")] = None,
    json_: Json = False,
) -> int:
    """Recompute the main metric with code that shares nothing with the experiment."""
    from .app import follow

    with Client(study.parent) as client:
        loaded, chosen = Study.load(study), client.target(target)
        if chosen.backend not in ("local", "ssh") and max_usd is None:
            raise ConfigError("an audit on paid machines needs --max-usd")
        started = client.audit(loaded, chosen, max_usd=max_usd)
        follow(client, started["run"], json_=json_, quiet=True)
        found = client.call("audit_result", study=loaded.document.study.name)
    if json_:
        show.data({**found, "gone": started["gone"]})
    else:
        for text in found["failures"]:
            show.say(f"FAILED  {text}", "red")
        for key in started["gone"]:
            show.warn(f"{key} could not be checked, because its files were deleted")
        hw = found.get("hardware") or {}
        if hw.get("mixed"):
            show.warn(hw.get("warning") or "Mixed hardware/CUDA stacks within this version")
        touches = found.get("test_touches")
        if touches is not None:
            show.say(
                f"Test touches: {touches['total']} "
                f"(own {touches['own']}, lineage {touches['inherited']})"
            )
        verdict = "Audit passed" if found["passed"] else "Audit did not pass"
        show.say(
            f"{verdict}: {found['covered']} of {found['total']} results checked, "
            f"{found['items']} items, largest difference {found['largest_difference']:g}",
            "bold",
        )
    catalog.refresh_index(study.parent)
    return 0 if found["passed"] else 1


def report(
    study: StudyFile = Path("study.toml"),
    verify: Annotated[str | None, typer.Option(help="Check a report's ID")] = None,
    format_: Annotated[
        str, typer.Option("--format", help="text, csv or latex. All carry the same ID")
    ] = "text",
    json_: Json = False,
) -> int:
    """Build the report from the ledger, with everything that was tried."""
    if format_ not in ("text", "csv", "latex"):
        raise ConfigError("--format takes text, csv or latex")
    with Client(study.parent) as client:
        if verify is not None:
            found = client.call("verify", id=verify)
            if json_:
                show.data(found)
            else:
                word = "OK" if found["ok"] else "DOES NOT MATCH"
                show.say(f"{word}  {found['id']}: {found['detail']}")
            return 0 if found["ok"] else 1
        loaded = Study.load(study)
        found = client.call("report", study=loaded.document.study.name)
        analysis = client.analysis(loaded, found)
    if json_:
        show.data({**found, "authors_analysis": analysis})
    elif format_ == "csv":
        sys.stdout.write(as_csv(found))
    elif format_ == "latex":
        sys.stdout.write(as_latex(found))
    else:
        print_report(found)
        if analysis is not None:
            show.say()
            show.say("Author's analysis (not checked by sendit)", "bold")
            show.say(analysis)
    return 0


def reply(
    label: Annotated[str, typer.Argument(help="Label ID, from report --json")],
    text: Annotated[str, typer.Argument(help="Your reply")],
    study: Annotated[Path, typer.Option(help="Study file")] = Path("study.toml"),
    json_: Json = False,
) -> None:
    """Print your reply next to a label. The label stays."""
    with Client(study.parent) as client:
        name = Study.load(study).document.study.name
        found = client.call("reply", study=name, label=label, text=text)
    if json_:
        show.data(found)
    else:
        show.say(f"Added a reply to {label}")


# The report


def _signed(value: float | None) -> str:
    return "?" if value is None else f"{value:+.3f}"


def print_report(found: dict[str, Any]) -> None:
    """Print a report for people."""
    if found["kind"] == "exploratory":
        _exploratory(found)
    else:
        _confirmed(found)
    show.labelled([("Check", f"sendit report --verify {found['id']}")])


def _count(item: dict[str, Any]) -> str:
    names = ("planned", "finished", "failed", "cancelled", "missing")
    return " · ".join(f"{item[name]} {name}" for name in names)


def _exploratory(found: dict[str, Any]) -> None:
    show.say(f"{found['study']}: exploratory. No claim was fixed in advance, so none is tested")
    show.say()
    rows = [
        (
            item["task"],
            item["arm"],
            item["axes"] or item["settings"],
            item["seeds"],
            "  ".join(f"{k}={v:.6g}" for k, v in list(item["means"].items())[:4]),
        )
        for item in found["summary"]
    ]
    show.table(("Task", "Arm", "Settings", "Seeds", "Means"), rows)
    show.say()
    lines = [
        ("Runs", _count(found["runs"]["explore"])),
        ("Other", f"{_count(found['runs']['practice_and_checks'])} in practice and checks"),
    ]
    if found.get("versions"):
        latest = found["versions"][-1]
        lines.append(("Version", f"{latest['version']} ({latest['kind']})"))
    if touches := found.get("test_touches"):
        lines.append(
            ("Test touches", f"{touches['total']} (own {touches['own']}, lineage {touches['inherited']})")
        )
    if hw := found.get("hardware"):
        if hw.get("labels"):
            lines.append(("Hardware", ", ".join(hw["labels"])))
        if hw.get("mixed"):
            show.warn(hw.get("warning") or "Mixed hardware/CUDA stacks within this version")
    show.labelled(lines)


def _confirmed(found: dict[str, Any]) -> None:
    for claim in found["claims"]:
        _claim(claim, [i for i in found["labels"] if claim["name"] in i["claims"]])
    show_labels(found["labels"], ("caution",))
    show.say()
    runs, tried = found["runs"], found["tried"]
    lost = runs["confirm"]["restarted_after_losing_a_machine"]
    explore = _count(runs["explore_before_freeze"])
    lines = [
        ("Confirm", f"{_count(runs['confirm'])} · {lost} restarted after losing a machine"),
        ("Explore", f"{explore}, before the freeze"),
    ]
    if runs["explore_after_freeze"]["planned"]:
        lines.append(("", f"{_count(runs['explore_after_freeze'])}, after the freeze"))
    lines.append(
        (
            "Tried",
            f"{tried['claims']} confirmed claims, {tried['comparisons']} comparisons. "
            f"{len(tried['other_metrics'])} other metrics were logged and not tested",
        )
    )
    tuning = " · ".join(f"{arm} {item['trials']}" for arm, item in found["tuning"].items())
    lines.append(("Tuning", f"trials: {tuning}"))
    for item in found["sealed"]:
        others = item["opened_by_other_plans"]
        by = f"this plan and {others} others" if others else "this plan only"
        lines.append(("Sealed", f"{item['name']} on {day(item['sealed_at'])}, opened by {by}"))
    if found["audit"]:
        item = found["audit"]
        lines.append(("Audit", f"{item['covered']} of {item['total']} results checked"))
    if found.get("versions"):
        latest = found["versions"][-1]
        lines.append(("Version", f"{latest['version']} ({latest['kind']})"))
    if touches := found.get("test_touches"):
        lines.append(
            ("Test touches", f"{touches['total']} (own {touches['own']}, lineage {touches['inherited']})")
        )
    if hw := found.get("hardware"):
        if hw.get("labels"):
            lines.append(("Hardware", ", ".join(hw["labels"])))
        if hw.get("mixed"):
            show.warn(hw.get("warning") or "Mixed hardware/CUDA stacks within this version")
    frozen = day(found["plan"]["frozen_at"])
    lines.append(("Changes", "" if found["changes"] else f"none since the freeze on {frozen}"))
    show.labelled(lines)
    for change in found["changes"]:
        show.say(f"  {day(change['at'])}  {change['reason']}")
        for text in change["changed"]:
            show.say(f"      {text}")
        for claim in change.get("earlier_result", []):
            show.say("      The plan before this change gave:")
            for item in claim["comparisons"]:
                difference = _signed((item["estimate"] or {}).get("mean"))
                show.say(f"        {item['baseline']} {difference} {item['verdict']}")
    for item in found["failures"][:20]:
        show.say(f"  {item['status']}  {item['job']}: {item['why']}", "yellow")
    if len(found["failures"]) > 20:
        show.say(f"  and {len(found['failures']) - 20} more, all in --json")
    for run, item in found["files_deleted"].items():
        show.say(f"  files deleted  {run}: {item['files']} files. Results are kept")
    show_labels(found["labels"], ("note",))


def _claim(claim: dict[str, Any], labels: list[dict[str, Any]]) -> None:
    show.say(f"{claim['name']}: {claim['question']}", "bold")
    show.say(f"{claim['answer']}")
    show.say()
    rows = []
    for item in claim["comparisons"]:
        estimate = item["estimate"] or {}
        rows.append(
            (
                item["baseline"],
                _signed(estimate.get("mean")),
                f"{_signed(item['low'])} to {_signed(item['high'])}" if estimate else "",
                item["verdict"],
                "" if item["decides"] else "supporting",
            )
        )
    show.table(("Against", "Difference", "Range", "Verdict", ""), rows)
    for task, means in claim["tasks"].items():
        text = "  ".join(f"{arm}={value:.4g}" for arm, value in means.items())
        show.say(f"  {task}: {text}", "dim")
    show_labels(labels, ("serious",))
    levels = sorted({i["estimate"]["level"] for i in claim["comparisons"] if i["estimate"]})
    percents = " and ".join(f"{100 * (1 - level):.4g}%" for level in levels)
    if percents:
        pairs = f"{claim['pairs']} paired {claim['unit']}s"
        show.say(f"Method: {pairs}, {claim['test']}, {percents} ranges. Positive means better")
    show.say()


def _rows(found: dict[str, Any]) -> list[tuple[Any, ...]]:
    serious = {
        name: "; ".join(
            i["title"] for i in found["labels"] if name in i["claims"] and i["level"] == "serious"
        )
        for name in (claim["name"] for claim in found.get("claims", []))
    }
    return [
        (
            claim["name"],
            claim["treatment"],
            item["baseline"],
            (item["estimate"] or {}).get("mean"),
            item["low"],
            item["high"],
            item["verdict"],
            serious[claim["name"]],
        )
        for claim in found.get("claims", [])
        for item in claim["comparisons"]
    ]


_HEADERS = ("claim", "treatment", "baseline", "difference", "low", "high", "verdict", "serious")


def as_csv(found: dict[str, Any]) -> str:
    """Return the comparisons as CSV, with counts and the report ID in every row."""
    text = io.StringIO()
    writer = csv.writer(text)
    runs = found["runs"].get("confirm") or found["runs"]["explore"]
    names = ("planned", "finished", "failed", "cancelled", "missing")
    writer.writerow([*_HEADERS, *names, "report"])
    for row in _rows(found):
        writer.writerow([*row, *(runs[name] for name in names), found["id"]])
    return text.getvalue()


def _tex(value: Any) -> str:
    text = _signed(value) if isinstance(value, float) or value is None else str(value)
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(special.get(c, f"\\{c}" if c in "&%$#_{}" else c) for c in text)


def as_latex(found: dict[str, Any]) -> str:
    """Return the comparisons as a LaTeX table whose caption holds the counts and the ID."""
    runs = found["runs"].get("confirm") or found["runs"]["explore"]
    lines = [r"\begin{table}", r"\begin{tabular}{llrrrl}", r"\hline"]
    lines.append(r"Treatment & Baseline & Difference & Low & High & Verdict \\ \hline")
    for row in _rows(found):
        verdict = f"{row[6]} ({row[7]})" if row[7] else row[6]
        lines.append(" & ".join(_tex(cell) for cell in (*row[1:6], verdict)) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    caption = f"{_count(runs).replace(' · ', ', ')}. sendit report {found['id']}"
    lines += [rf"\caption{{{_tex(caption)}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# Test data


def _names(study: Study, name: str | None) -> list[str]:
    found = [item.name for item in study.document.datasets if item.sealed]
    if name is not None and name not in found:
        raise ConfigError(f"the study has no sealed dataset called {name!r}")
    if not found:
        raise ConfigError("no dataset has sealed = true")
    return [name] if name else found


@data.command("seal")
def seal(
    study: StudyFile = Path("study.toml"),
    name: Annotated[str | None, typer.Option(help="Only this dataset")] = None,
    remove: Annotated[bool, typer.Option(help="Delete the originals afterwards")] = False,
    json_: Json = False,
) -> None:
    """Encrypt test data, so that only a frozen confirm run can open it."""
    with Client(study.parent) as client:
        loaded = Study.load(study)
        found = [client.seal(loaded, item) for item in _names(loaded, name)]
    for item in found:
        show.say(f"{item['name']} is {'now' if item['new'] else 'already'} sealed")
        for overlap in item["overlap"]:
            shared = overlap["shared"]
            if shared is None:
                show.warn(f"could not compare rows with {overlap['with']}")
            elif shared:
                show.warn(f"{shared} of {overlap['rows']} rows are also in {overlap['with']}")
        files = item["files"]
        question = f"Delete {', '.join(files)}? The encrypted copy was checked and stays"
        if files and (remove or agreed(question, yes=False)):
            for path in files:
                Path(path).unlink()
            show.say(f"Deleted {len(files)} original files")
        elif files:
            show.say(f"The original stays readable: {', '.join(files)}")
    if json_:
        show.data(found)


@data.command("unseal")
def unseal(
    name: Annotated[str, typer.Argument(help="Dataset")],
    reason: Annotated[str, typer.Option(help="Why, for the record")],
    study: Annotated[Path, typer.Option(help="Study file")] = Path("study.toml"),
    yes: Yes = False,
    json_: Json = False,
) -> None:
    """End sealing for good. No later claim can call this data sealed."""
    if not agreed(f"Unseal {name} for good?", yes=yes):
        raise ConfigError("nothing changed. Unsealing cannot be undone, so it needs --yes")
    with Client(study.parent) as client:
        files = client.unseal(Study.load(study), name, reason)
    if json_:
        show.data({"name": name, "files": [str(path) for path in files]})
    else:
        show.say(f"{name} is ordinary data now. Remove sealed = true from the study file")


@data.command("history")
def history(study: StudyFile = Path("study.toml"), json_: Json = False) -> None:
    """List when test data was sealed, opened and unsealed, and by whom."""
    with Client(study.parent) as client:
        found = client.call("data_history", study=Study.load(study).document.study.name)
    if json_:
        show.data(found)
        return
    for item in found:
        end = f", unsealed {day(item['unsealed_at'])}" if item["unsealed_at"] else ""
        show.say(f"{item['name']}  sealed {day(item['sealed_at'])} by {item['sealed_by']}{end}")
        rows = [(i["plan"], i["run"], i["job"], day(i["at"]), i["by"]) for i in item["openings"]]
        show.table(("Plan", "Run", "Job", "Opened", "By"), rows)


def register(app: typer.Typer) -> None:
    """Add these commands to the main program."""
    for command in (check, freeze, amend, audit, report, reply):
        app.command()(command)
    app.add_typer(data, name="data", help="Protect test data and list every opening.")
