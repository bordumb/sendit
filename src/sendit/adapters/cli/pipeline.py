"""Capped exploration with explicit decision gates and local evidence."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import typer

from ...application.compiler import Selection
from ...domain.study import Mode, Resources
from ...domain.target import Target
from ..client import Client, NotReadyError, Report, Study
from . import catalog, doctor, show, smoke
from .evidence import Checks, Journal, check, export


def allocations(
    target: Target, limit: float | None, smoke_usd: float | None
) -> tuple[float | None, float | None]:
    """Reserve non-overlapping leases. Never recycle first-run savings."""
    lease = target.lease
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("--max-usd must be finite and positive")
    if not lease:
        return None, None
    if limit is None:
        raise ValueError("pipeline requires a positive finite --max-usd for leased targets")
    rate = lease.hourly(target.total_gpus or target.node.gpus) * (
        1 if target.total_gpus else target.nodes
    )
    minimum = rate * lease.length / 3600
    first = smoke_usd if smoke_usd is not None else min(limit - minimum, lease.max_budget_usd)
    main = min(limit - first, lease.max_budget_usd)
    if first <= 0 or main <= 0 or main + 1e-9 < minimum or first > lease.max_budget_usd:
        raise NotReadyError(
            [f"reserve a smoke allowance plus a full lease of ${minimum:.4f} within --max-usd"]
        )
    return first, main


def resize(study: Study, advice: dict[str, Any]) -> Study:
    """Apply only measured one-GPU packing, respecting explicit resource bounds."""
    stages = []
    for stage in study.document.stages:
        r = stage.resources
        measurement = advice["stages"].get(stage.name, {})
        if r.gpus == 1 and r.nodes == 1 and "vram_gb" in measurement:
            memory = max(r.vram_gb or 0, measurement["vram_gb"])
            count = min(r.max_jobs_per_gpu or 64, measurement["max_jobs_per_gpu"])
            if memory > measurement["vram_gb"]:
                count = min(count, int(measurement["vram_gb"] * count / memory) or 1)
            resources = Resources.model_validate(
                {
                    **r.model_dump(),
                    "vram_gb": memory,
                    "max_jobs_per_gpu": count,
                }
            )
            stage = stage.model_copy(update={"resources": resources})
        stages.append(stage)
    return replace(study, document=study.document.model_copy(update={"stages": tuple(stages)}))


def ready(report: Report) -> None:
    """Apply normal plan checks and require a bounded paid submission."""
    if report.problems:
        raise NotReadyError(report.problems)
    if report.paid and not (report.submission.target.lease and report.submission.max_usd):
        raise NotReadyError(["a paid pipeline requires a lease and --max-usd"])


def finished(journal: Journal, status: dict[str, Any]) -> None:
    """A completed job, a released lease and a valid result are separate facts."""
    run = status["run"]
    with journal.phase("completion", run=run, outcome=status["outcome"]) as event:
        if status["active"] or status["outcome"] != "done":
            event["status"] = "failed"
    with journal.phase("release", run=run, spent_usd=status["spent_usd"]):
        if any(m["status"] != "released" for m in status["machines"]):
            raise NotReadyError([f"{run} has unreleased machines, inspect sendit status {run}"])
    if event["status"] == "failed":
        raise NotReadyError([f"{run} did not finish successfully, inspect sendit logs {run}"])
    if status["scores_hidden"] or status["mode"] == Mode.CONFIRM:
        raise NotReadyError(["pipeline accepts only visible exploratory or practice runs"])


def execute(
    client: Client, report: Report, label: str, journal: Journal, consent: Callable[[Report], None]
) -> dict[str, Any]:
    """Submit once, persist the exact run ID, and follow that run alone."""
    ready(report)
    with journal.phase(label, request_id=report.submission.request_id) as event:
        if not show.Mode.json:
            show.labelled(report.lines())
            for warning in report.warnings:
                show.warn(warning)
        if report.paid:
            consent(report)
        run = client.submit(report.submission)
        journal.data["runs"][label] = run
        event["run"] = run
        journal.save()
        show.say(f"Started {run}")
        last = ""
        for current in client.follow(run):
            line = show.run_line(current)
            if line != last:
                show.say(line)
                last = line
        status = client.status(run)
        if status["run"] != run:
            raise ValueError("coordinator returned the wrong run")
    finished(journal, status)
    return status


def assess(client: Client, journal: Journal, checks: Checks, status: dict[str, Any]) -> None:
    """Check existing outputs without submitting any more work."""
    run = status["run"]
    inputs = export(client, journal, run)
    if status["purpose"] == "smoke":
        check("verify", checks, journal, run, *inputs)
        return
    replayed = check("replay", checks, journal, run, *inputs)
    check("analyze", checks, journal, run, *inputs)
    reviewed = check("review", checks, journal, run, *inputs)
    if reviewed and replayed:
        journal.data["decision"] = "review gate passed"
        journal.save()


def _approve(approved: bool) -> bool:
    if approved:
        return True
    if show.Mode.json or not sys.stdin.isatty():
        return False
    return typer.confirm("Accept the smoke evidence and advance to the main run?", err=True)


def pipeline(
    client: Client,
    study: Study,
    target_name: str | None,
    checks: Checks,
    journal: Journal,
    *,
    limit: float | None,
    approve_smoke: bool,
    verify_run: str | None,
    no_cache: bool,
    consent: Callable[[Report], None],
) -> None:
    """Run one exploration or verify an existing run without spending."""
    if verify_run:
        status = client.status(verify_run)
        if status["study"] != study.document.study.name or status["run"] != verify_run:
            raise ValueError("choose an exact run ID in the current study")
        journal.data["runs"]["existing"] = verify_run
        finished(journal, status)
        assess(client, journal, checks, status)
        return

    target = client.target(target_name)
    if no_cache:
        target = target.model_copy(update={"cache": None})
    first, main = allocations(target, limit, checks.smoke_usd)
    journal.data["budget"] = {"limit": limit, "smoke": first, "main": main}
    practice = client.plan(study, Target(backend="local"), Selection(mode=Mode.PRACTICE))
    if practice.paid:
        raise NotReadyError(["practice must be local and free"])
    execute(client, practice, "practice", journal, consent)
    with journal.phase("doctor") as event:
        found = doctor.examine(target_name, local_only=target.backend == "local", no_cache=no_cache)
        event["checks"] = {item["name"]: item["ok"] for item in found}
        if failed := [f"{i['name']} {i['detail']}" for i in found if not i["ok"]]:
            raise NotReadyError(failed)

    def plan(candidate: Study) -> Report:
        report = client.plan(candidate, target, Selection(), max_usd=main, auto_image=not no_cache)
        ready(report)
        return report

    with journal.phase("plan") as event:
        original = plan(study)
        test = smoke.plan_smoke(client, study, target, first, auto_image=not no_cache)
        ready(test)
        if original.submission.document.environment != test.submission.document.environment:
            raise NotReadyError(["smoke and main environments differ"])
        event.update(smoke_ceiling=test.ceiling_usd, main_ceiling=original.ceiling_usd)
        show.say(f"Smoke up to ${test.ceiling_usd:.4f}, main up to ${original.ceiling_usd:.4f}")
        if not (checks.smoke_gate or approve_smoke) and (show.Mode.json or not sys.stdin.isatty()):
            raise NotReadyError(["configure a smoke_gate or explicitly pass --approve-smoke"])
    status = execute(client, test, "smoke", journal, consent)
    if first is not None and status["spent_usd"] > first + 0.00005:
        raise NotReadyError(["smoke exceeded its allocation"])
    run = status["run"]
    inputs = export(client, journal, run)
    # A local coordinator can stop while the offline replay runs. Reconnect on replan.
    client.close()
    measured = smoke.advice(status)
    journal.data["sizing"] = measured
    for line in measured["advice"]:
        show.say(line)
    check("verify", checks, journal, run, *inputs)
    if not check("smoke_gate", checks, journal, run, *inputs):
        with journal.phase("approval", run=run):
            if not _approve(approve_smoke):
                raise NotReadyError(["smoke has no approval to advance"])
    with journal.phase("replan") as event:
        if Study.load(study.path).document != study.document:
            raise NotReadyError(["study changed after practice"])
        final = plan(resize(study, measured) if checks.auto_size else study)
        if [j.id for j in original.submission.plan.jobs] != [
            j.id for j in final.submission.plan.jobs
        ]:
            raise NotReadyError(["job inputs changed since planning"])
        if final.submission.document.environment != test.submission.document.environment:
            raise NotReadyError(["environment changed after smoke"])
        event.update(
            ceiling=final.ceiling_usd, auto_size=checks.auto_size, packing=final.forecast.at_once
        )
        if limit is not None and (first or 0) + final.ceiling_usd > limit + 1e-9:
            raise NotReadyError(["replanned run exceeds reserved budget"])
    status = execute(client, final, "main", journal, consent)
    with journal.phase("catalog", run=status["run"]):
        catalog.refresh_index(Path.cwd())
    assess(client, journal, checks, status)
