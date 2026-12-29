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
from ...application.timing import details, transfer
from ...domain.primitives import canonical_digest
from ...domain.study import Mode, Resources
from ...domain.target import Target
from ..client import Client, NotReadyError, Report, Study
from . import catalog, doctor, recovery, resources, show, smoke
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
        event["workers"] = [m.get("runtime", {}) for m in status["machines"]]
        event["timing"] = []
        for job in status.get("job_list", []):
            if job.get("reused") or not job.get("usage"):
                continue
            seconds = (job.get("ended_at") or 0) - (job.get("started_at") or 0)
            _, info = details(job["usage"], max(0.0, seconds))
            event["timing"].append(
                dict(
                    job_id=job.get("id"),
                    attempt=job.get("attempt"),
                    **info,
                    transfers=[t for s in job.get("transfers", []) if (t := transfer(s))],
                )
            )

        if status["active"] or status["outcome"] != "done":
            event["status"] = "failed"
    with journal.phase("release", run=run, spent_usd=status["spent_usd"]) as release:
        if status.get("purpose") == "smoke":
            release["evidence"] = recovery.snapshot(status)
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
        event["environment"] = {
            key: report.environment.get(key)
            for key in (
                "lock_sha256",
                "base_digest",
                "python",
                "platform",
                "volume_configured",
                "selected",
                "verified",
                "matching_locks",
                "candidate_count",
                "reason",
                "env_hash",
            )
        }
        event["environment"]["chosen_digest"] = report.submission.document.environment.baked_image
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
    resume_smoke: Path | None = None,
    allow_verifier_change: bool = False,
) -> None:
    """Run one exploration or verify an existing run without spending."""
    if allow_verifier_change and resume_smoke is None:
        raise ValueError("--allow-verifier-change requires --resume-smoke")
    if resume_smoke is not None and verify_run is not None:
        raise ValueError("choose either --verify-run or --resume-smoke")
    if verify_run:
        status = client.status(verify_run)
        if status["study"] != study.document.study.name or status["run"] != verify_run:
            raise ValueError("choose an exact run ID in the current study")
        journal.data["runs"]["existing"] = verify_run
        finished(journal, status)
        assess(client, journal, checks, status)
        return

    with recovery.exclusive(journal, resume_smoke) as path:
        prior = None
        if path is not None:
            with journal.phase("recover"):
                prior = recovery.Previous.read(path)
                journal.data["recovery"] = {
                    "receipt": str(path),
                    "sha256": prior.digest,
                    "requested_limit": limit,
                    "binding": prior.binding,
                }
                journal.data["runs"].update(practice=prior.binding["practice_run"], smoke=prior.run)
                limit = prior.limit(limit)
        _advance(
            client,
            study,
            target_name,
            checks,
            journal,
            prior,
            limit=limit,
            approve_smoke=approve_smoke,
            no_cache=no_cache,
            allow_verifier_change=allow_verifier_change,
            consent=consent,
        )


def _advance(
    client: Client,
    study: Study,
    target_name: str | None,
    checks: Checks,
    journal: Journal,
    prior: recovery.Previous | None,
    *,
    limit: float | None,
    approve_smoke: bool,
    no_cache: bool,
    allow_verifier_change: bool,
    consent: Callable[[Report], None],
) -> None:
    def current_target() -> Target:
        selected = client.target(target_name)
        return selected.model_copy(update={"cache": None}) if no_cache else selected

    def file_limit() -> int:
        connection = client.connection
        limit = connection.hello.get("largest_file")
        if limit is None and connection.files.local_root:
            return connection.files.largest_file
        if type(limit) is not int or limit <= 0:
            raise NotReadyError(["missing artifact store file limit, upgrade the coordinator"])
        return limit

    target = current_target()
    reserve = prior.binding["budget"]["smoke"] if prior else checks.smoke_usd
    first, main = allocations(target, limit, reserve)
    journal.data["budget"] = {"limit": limit, "smoke": first, "main": main}
    practice = client.plan(study, Target(backend="local"), Selection(mode=Mode.PRACTICE))
    if practice.paid:
        raise NotReadyError(["practice must be local and free"])
    if not prior:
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
        if checks.reduced_smoke and resources.environment_id(test) != resources.environment_id(
            original
        ):
            raise NotReadyError(["smoke and main runtime identities differ"])
        event.update(smoke_ceiling=test.ceiling_usd, main_ceiling=original.ceiling_usd)
        show.say(f"Smoke up to ${test.ceiling_usd:.4f}, main up to ${original.ceiling_usd:.4f}")
        if not (checks.smoke_gate or approve_smoke) and (show.Mode.json or not sys.stdin.isatty()):
            raise NotReadyError(["configure a smoke_gate or explicitly pass --approve-smoke"])
    if prior:
        with journal.phase("recover", run=prior.run):
            prior.validate(
                journal, checks, practice, test, original, no_cache, allow_verifier_change
            )
            status = prior.check_live(client, test, original)
            journal.data["budget"]["spent_usd"] = status["spent_usd"]
        finished(journal, status)
    else:
        if checks.verify:
            binding = recovery.binding(journal, checks, practice, test, original, no_cache)
            journal.data["smoke_binding"] = binding
            recovery.request_id(test, canonical_digest(binding))
        status = execute(client, test, "smoke", journal, consent)
    if first is not None and status["spent_usd"] > first + 0.00005:
        raise NotReadyError(["smoke exceeded its allocation"])
    run = status["run"]
    inputs = export(
        client,
        journal,
        run,
        jobs={job.key for job in test.submission.plan.jobs} if prior else None,
    )
    if prior and prior.manifest and canonical_digest(inputs[1]) != prior.manifest:
        raise NotReadyError(["smoke artifacts differ from the original export"])
    # A local coordinator can stop while the offline replay runs. Reconnect on replan.
    client.close()
    measured = smoke.advice(status)
    journal.data["sizing"] = measured
    for line in measured["advice"]:
        show.say(line)
    check("verify", checks, journal, run, *inputs)
    expected = None
    if checks.reduced_smoke:
        with journal.phase("resource_request", run=run):
            candidate = plan(resize(study, measured)) if checks.auto_size else original
            expected = resources.request(
                journal,
                test,
                candidate,
                status,
                *inputs,
                largest_file=file_limit(),
                max_output_bytes=checks.max_output_bytes,
            )
            client.close()
    if not check("smoke_gate", checks, journal, run, *inputs):
        with journal.phase("approval", run=run):
            if not _approve(approve_smoke):
                raise NotReadyError(["smoke has no approval to advance"])
    with journal.phase("replan") as event:
        if Study.load(study.path).document != study.document:
            raise NotReadyError(["study changed after practice"])
        if (prior or expected) and current_target() != target:
            raise NotReadyError(["target changed after smoke"])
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
        if prior:
            prior.recheck(client, journal, checks, test, final)
        if expected:
            resources.admit(journal, checks, final, expected, file_limit())
            event["resource_report"] = "passed"

    def approve_main(report: Report) -> None:
        consent(report)
        if prior:
            # A person may have been at the spending prompt for some time.
            if current_target() != target or Study.load(study.path).document != study.document:
                raise NotReadyError(["study or target changed while awaiting approval"])
            refreshed = plan(resize(study, measured) if checks.auto_size else study)
            if resources.plan_id(report) != resources.plan_id(refreshed):
                raise NotReadyError(["main plan changed while awaiting approval"])
            prior.recheck(client, journal, checks, test, refreshed)

    recovery.request_id(final, canonical_digest(["pipeline-main", test.submission.request_id]))
    status = execute(client, final, "main", journal, approve_main)
    with journal.phase("catalog", run=status["run"]):
        catalog.refresh_index(Path.cwd())
    assess(client, journal, checks, status)
