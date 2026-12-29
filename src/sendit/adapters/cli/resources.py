"""Admission for a reduced smoke. The trusted gate supplies the scaling model."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from ...domain.primitives import (
    DomainModel,
    Name,
    NonNegativeFloat,
    PositiveFloat,
    Sha256,
    canonical_digest,
    sha256_bytes,
)
from ..client import NotReadyError, Report
from ..files import create_only
from .evidence import Checks, Journal, unique_fields

_GIB = 1 << 30
_MAX_REPORT = 256 * 1024
type Bytes = Annotated[int, Field(ge=0, le=2**63 - 1)]


class Bounds(DomainModel):
    """Per job and per machine. Retained outputs are additional to RAM and scratch."""

    cpus: PositiveFloat
    host_gib: PositiveFloat
    vram_gib: NonNegativeFloat
    scratch_bytes: Bytes
    output_bytes: Bytes
    seconds: PositiveFloat
    transfer_seconds: NonNegativeFloat


class StageEvidence(DomainModel):
    """Worst case across all tasks, arms and partitions of a stage."""

    observed: Bounds
    projected: Bounds
    cold_transfer_seconds: PositiveFloat | None = None


class ResourceReport(DomainModel):
    """The local gate's versioned response to one invocation's resource request."""

    version: Literal["1"]
    binding: Sha256
    coverage: Literal["passed", "failed", "unknown"]
    basis: Literal["analytical", "second_size", "unsupported"]
    assumptions: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    missing: list[Name]
    stages: dict[Name, StageEvidence]
    startup_seconds: NonNegativeFloat
    teardown_seconds: NonNegativeFloat
    lease_usd: NonNegativeFloat


def environment_id(report: Report) -> str:
    """Hash the resolved runtime, including build inputs even for an unchanged lock path."""
    sub = report.submission
    fields = ("lock_sha256", "base_image", "base_digest", "env_hash", "platform", "selected")
    return canonical_digest(
        [
            sub.document.environment.model_dump(mode="json"),
            sub.environment.model_dump(mode="json") if sub.environment else None,
            sub.python,
            {key: report.environment.get(key) for key in fields},
        ]
    )


def plan_id(report: Report) -> str:
    """Identify a specific executable plan, including forecast, offers and environment."""
    sub = report.submission
    return canonical_digest(
        [
            sub.model_dump(mode="json", exclude={"request_id", "actor"}),
            environment_id(report),
            sorted(report.done),
            [offer["shape"] for offer in report.offers["offers"] if offer.get("shape")],
            asdict(report.forecast),
            report.ceiling_usd,
        ]
    )


def _observed(
    status: dict[str, Any], folder: Path, hashes: dict[str, str]
) -> dict[str, dict[str, float]]:
    jobs = status["job_list"]
    sizes: Counter[str] = Counter()
    for name in hashes:
        key = name.split("/", 1)[0] if len(jobs) > 1 else jobs[0]["key"]
        sizes[key] += (folder / name).stat().st_size
    observed: dict[str, dict[str, float]] = {}
    for job in jobs:
        if job["status"] != "done" or job["reused"] or not sizes[job["key"]]:
            raise NotReadyError(["reduced smoke needs a fresh export from every job"])
        usage = job.get("usage") or {}
        metrics = {
            "seconds": usage.get("seconds"),
            "vram_gib": usage.get("peak_gpu_gb"),
            "transfer_seconds": usage.get("artifact_seconds"),
            "output_bytes": sizes[job["key"]],
        }
        row = observed.setdefault(job["stage"], {})
        for key, number in metrics.items():
            if number is not None:
                row[key] = max(row.get(key, 0), number)
    return observed


def _coverage(
    status: dict[str, Any], folder: Path, hashes: dict[str, str]
) -> dict[str, dict[str, int]]:
    """Count verified exported bytes attributable to this smoke's own transfers."""
    jobs = status["job_list"]
    files: dict[str, Counter[tuple[str, int]]] = {job["key"]: Counter() for job in jobs}
    for name, digest in hashes.items():
        key = name.split("/", 1)[0] if len(jobs) > 1 else jobs[0]["key"]
        files[key][digest, (folder / name).stat().st_size] += 1
    coverage: dict[str, dict[str, int]] = {}
    for job in jobs:
        expected = files[job["key"]]
        total = sum(size * n for (_, size), n in expected.items())
        for row in job.get("transfers") or []:
            # Relay GET pulls results. Direct PUT uploads them to the store.
            if (row.get("mode"), row.get("direction")) not in (
                ("serial", "get"),
                ("pipelined", "get"),
                ("direct", "put"),
            ):
                continue
            digest, size = row.get("sha256"), row.get("bytes")
            if (
                row.get("ok") is True
                and isinstance(digest, str)
                and type(size) in (int, float)
                and 0 <= size < 2**63
                and size == int(size)
                and expected[digest, int(size)] > 0
            ):
                expected[digest, int(size)] -= 1
        missing = sum(size * n for (_, size), n in expected.items())
        entry = coverage.setdefault(job["stage"], {"export_bytes": 0, "unmatched_bytes": 0})
        entry["export_bytes"] += total
        entry["unmatched_bytes"] += missing
    return coverage


def check_runtime(
    test: Report, machines: list[dict[str, Any]], *, require_known: bool = False
) -> None:
    """Check the smoke workers against the resolved Python and dependency plan."""
    sub = test.submission
    lock = test.environment.get("lock_sha256")
    if not machines:
        raise NotReadyError(["missing smoke machine evidence"])
    for machine in machines:
        runtime = machine.get("runtime") or {}
        if require_known and not lock and runtime.get("source") != "system":
            raise NotReadyError(["missing or inconsistent smoke runtime"])
        if lock and (
            runtime.get("lock_sha256") != lock
            or runtime.get("source") not in {"baked", "cached", "installed"}
            or runtime.get("python") != sub.document.environment.python
        ):
            raise NotReadyError(["smoke runtime did not verify the planned lock and Python"])
        if bool(sub.document.environment.baked_image) != (runtime.get("source") == "baked"):
            raise NotReadyError(["smoke runtime did not match the selected image"])


def request(
    journal: Journal,
    test: Report,
    candidate: Report,
    status: dict[str, Any],
    directory: Path,
    hashes: dict[str, str],
    *,
    largest_file: int,
    max_output_bytes: int | None,
) -> dict[str, Any]:
    """Give the gate an opaque fresh binding and the quantities it must cover."""
    sub = test.submission
    if (
        status["purpose"] != "smoke"
        or status["request_id"] != sub.request_id
        or set(j["id"] for j in status["job_list"]) != set(sub.plan.by_id)
        or status["target"] != sub.target.model_dump(mode="json", exclude_defaults=True)
    ):
        raise NotReadyError(["smoke run does not match the planned jobs or target"])
    if environment_id(test) != environment_id(candidate):
        raise NotReadyError(["smoke and main runtime identities differ"])
    machines = [m for m in status["machines"] if m["ready_at"] is not None]
    check_runtime(test, machines)
    verify = next(p for p in journal.data["phases"] if p["name"] == "verify")
    if verify["status"] != "passed" or verify["run"] != status["run"]:
        raise NotReadyError(["missing successful smoke verification"])
    jobs = candidate.submission.plan.jobs
    counts = Counter(j.stage for j in jobs)
    data = {
        "version": "1",
        "workflow": journal.folder.name,
        "run": status["run"],
        "manifest": canonical_digest(hashes),
        "verifier": verify["verifier"],
        "verifier_version": verify["version"],
        "smoke": plan_id(test),
        "main": plan_id(candidate),
        "environment": environment_id(candidate),
        "runtime": canonical_digest([m.get("runtime") for m in machines]),
        "smoke_machines": [
            {k: m[k] for k in ("cpus", "memory_gb", "gpus", "vram_gb")} for m in machines
        ],
        "largest_file": largest_file,
        "max_output_bytes": max_output_bytes,
        "budget": journal.data["budget"],
        "main_ceiling_usd": candidate.ceiling_usd,
        "packing": asdict(candidate.forecast),
        "stages": {
            j.stage: {
                "jobs": counts[j.stage],
                "resources": j.resources.model_dump(mode="json"),
                "timeout": j.timeout,
            }
            for j in jobs
        },
        "observed": _observed(status, directory, hashes),
        "transfer_coverage": (
            {} if sub.target.backend == "local" else _coverage(status, directory, hashes)
        ),
        "startup_seconds": max(
            (m.get("boot_seconds") or 0) + (m.get("prepare_seconds") or 0) for m in machines
        ),
    }
    data["binding"] = canonical_digest(data)
    path = journal.folder / "resource-report.json"
    if (
        path.exists()
        or path.is_symlink()
        or not create_only(
            journal.folder / "resource-request.json",
            json.dumps(data, indent=2, allow_nan=False).encode(),
            mode=0o600,
        )
    ):
        raise NotReadyError(["resource evidence already exists before the gate"])
    journal.data["resource_request"] = data
    return data


def _read(path: Path) -> tuple[ResourceReport, str]:
    if path.is_symlink() or not path.is_file():
        raise NotReadyError(["smoke_gate must write resource-report.json in the workflow"])
    with path.open("rb") as stream:
        raw = stream.read(_MAX_REPORT + 1)
    if len(raw) > _MAX_REPORT:
        raise NotReadyError(["resource-report.json exceeds 256 KiB"])
    try:
        evidence = ResourceReport.model_validate(json.loads(raw, object_pairs_hook=unique_fields))
    except ValidationError as exc:
        field = ".".join(map(str, exc.errors()[0]["loc"]))
        raise NotReadyError([f"invalid resource-report.json field {field[:150]}"]) from exc
    except (ValueError, RecursionError, OverflowError) as exc:
        raise NotReadyError(["invalid resource-report.json"]) from exc
    return evidence, sha256_bytes(raw)


def admit(
    journal: Journal,
    checks: Checks,
    final: Report,
    expected: dict[str, Any],
    largest_file: int,
) -> None:
    """Check fresh evidence against the actual replan before any main submission."""
    report, digest = _read(journal.folder / "resource-report.json")
    journal.data["resource_report"] = {"sha256": digest, **report.model_dump(mode="json")}
    if report.binding != expected["binding"]:
        raise NotReadyError(["stale resource report or mismatched smoke evidence"])
    if largest_file != expected["largest_file"]:
        raise NotReadyError(["artifact store limit changed after smoke"])
    if plan_id(final) != expected["main"]:
        raise NotReadyError(["main plan, environment or packing changed after smoke"])
    if report.coverage != "passed" or report.basis == "unsupported" or report.missing:
        raise NotReadyError(["incomplete coverage, unsupported scaling or missing measurements"])
    if (
        report.stages.keys() != expected["stages"].keys()
        or report.stages.keys() != expected["observed"].keys()
    ):
        raise NotReadyError(["resource evidence must cover every smoke and main stage"])
    if report.startup_seconds < expected["startup_seconds"]:
        raise NotReadyError(["projected startup is shorter than smoke startup"])
    for name, stage in report.stages.items():
        coverage = expected["transfer_coverage"].get(name)
        cold = stage.cold_transfer_seconds
        if coverage and coverage["unmatched_bytes"] and cold is None:
            raise NotReadyError(
                [
                    f"{name} lacks cold transfer evidence for some exported bytes. "
                    "Supply an independent cold_transfer_seconds bound or repeat with fresh outputs"
                ]
            )
        if cold is not None and stage.projected.transfer_seconds < cold:
            raise NotReadyError([f"{name} projects less than the cold transfer bound"])
        observed = stage.observed.model_dump()
        for key, value in expected["observed"][name].items():
            if observed[key] < value:
                raise NotReadyError([f"{name} understates measured {key}"])
        for key, bound in stage.projected.model_dump().items():
            if bound < observed[key]:
                raise NotReadyError([f"{name} projects {key} below its smoke maximum"])
    _limits(report, final, expected, journal.folder, checks.max_output_bytes)


def _limits(
    report: ResourceReport,
    final: Report,
    expected: dict[str, Any],
    folder: Path,
    max_output_bytes: int | None,
) -> None:
    target = final.submission.target
    node = target.node
    jobs = final.submission.plan.jobs
    machines = expected["smoke_machines"] + [
        offer["shape"] for offer in final.offers["offers"] if offer.get("shape")
    ]
    # Include every possible machine size. A timeout simulation is not a concurrency cap.
    gpus = max(*target.sizes, final.forecast.gpus, *(m["gpus"] for m in machines))
    cpu = min([node.cpus or float("inf"), *(m["cpus"] or 0 for m in machines)])
    ram = min([node.memory_gb or float("inf"), *(m["memory_gb"] or 0 for m in machines)])
    vram = min(
        [node.gpu_memory_gb or float("inf"), *(m["vram_gb"] or 0 for m in machines if m["gpus"])]
    )
    if cpu <= 0 or ram <= 0:
        raise NotReadyError(["missing smoke host capacity"])
    if any(j.resources.gpus for j in jobs) and not any(
        m["gpus"] for m in expected["smoke_machines"]
    ):
        raise NotReadyError(["missing smoke GPU capacity"])
    limits = {name: stage.projected for name, stage in report.stages.items()}
    output = sum(limits[j.stage].output_bytes for j in jobs)
    if max_output_bytes and output > max_output_bytes:
        raise NotReadyError(["main exceeds max_output_bytes"])
    if output > shutil.disk_usage(folder).free:
        raise NotReadyError(["insufficient space for the main export"])
    elapsed = report.startup_seconds + report.teardown_seconds
    for job in jobs:
        r = job.resources
        p = limits[job.stage]
        if p.cpus > min(cpu, r.cpus):
            raise NotReadyError([f"{job.stage} exceeds CPU reservation"])
        if p.host_gib + p.output_bytes / _GIB > min(ram, r.memory_gb or ram):
            raise NotReadyError([f"{job.stage} exceeds host RAM including retained output"])
        if p.output_bytes > expected["largest_file"]:
            raise NotReadyError([f"{job.stage} exceeds artifact store file limit"])
        if r.gpus and (
            not report.stages[job.stage].observed.vram_gib
            or p.vram_gib > min(vram, r.vram_gb or vram)
        ):
            raise NotReadyError([f"{job.stage} missing VRAM or exceeds VRAM reservation"])
        if not r.gpus and p.vram_gib:
            raise NotReadyError([f"{job.stage} requires VRAM on a CPU stage"])
        if p.seconds + p.transfer_seconds > job.timeout or (
            p.output_bytes and not p.transfer_seconds
        ):
            raise NotReadyError([f"{job.stage} exceeds stage timeout or lacks transfer time"])
        elapsed += p.seconds + p.transfer_seconds

    # Charge the largest possible simultaneous set on one host, including mixed stages.
    # CPU reservations and GPU seats bound actual concurrency even when jobs finish early.
    seats = max((j.resources.max_jobs_per_gpu or 1 for j in jobs), default=1)
    count = min(
        node.cpus // min(j.resources.cpus for j in jobs) if node.cpus else len(jobs),
        gpus * seats + sum(not j.resources.gpus for j in jobs),
    )
    host = sorted(
        (limits[j.stage].host_gib + limits[j.stage].output_bytes / _GIB for j in jobs), reverse=True
    )
    if sum(host[:count]) > ram:
        raise NotReadyError(["packing exceeds host RAM including retained outputs"])
    scratch = sorted((limits[j.stage].scratch_bytes for j in jobs), reverse=True)
    if output + sum(scratch[:count]) > node.disk_gb * 10**9:
        raise NotReadyError(["main scratch and retained outputs exceed worker disk"])
    lease = target.lease
    if lease:
        if not report.startup_seconds or not report.teardown_seconds:
            raise NotReadyError(["leased main requires startup and teardown allowances"])
        if not lease.renew and elapsed > lease.length:
            raise NotReadyError(["projected main duration exceeds lease length"])
        rate = lease.hourly(target.total_gpus or node.gpus) * (
            1 if target.total_gpus else target.nodes
        )
        if elapsed * rate / 3600 > report.lease_usd + 1e-9:
            raise NotReadyError(["projected lease cost does not cover the main duration"])
    if report.lease_usd > final.ceiling_usd + 1e-9:
        raise NotReadyError(["projected lease cost exceeds main ceiling"])
