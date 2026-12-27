"""Measuring one small run, to replace guesses about memory and speed with readings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ...application.compiler import Selection
from ...domain.study import Mode, Resources, Stage, StudyDocument
from ...domain.target import Target
from ..client import Client, Report, Study


def _fit_smoke_lease(
    target: Target, document: StudyDocument, max_usd: float | None
) -> tuple[Target, int | None]:
    if target.lease is None or max_usd is None:
        return target, None
    cap = min(target.lease.max_budget_usd, max_usd)
    rate = target.lease.hourly(target.node.gpus)
    if rate <= 0:
        return target, None
    affordable = int(math.floor(cap / rate * 3600))
    if affordable < 60:
        needed = rate / 60
        raise ValueError(
            f"--max-usd ${max_usd:.2f} cannot afford 1 minute at ${rate:.2f}/h "
            f"(need at least ${needed:.2f})"
        )
    lease_len = min(target.lease.length, affordable)
    fitted = target.model_copy(
        update={
            "lease": target.lease.model_copy(
                update={"max_budget_usd": cap, "length": lease_len}
            )
        }
    )
    n_steps = len(document.stages) + (1 if document.evaluator is not None else 0)
    per_step = lease_len // max(1, n_steps)
    timeout_cap = max(1, min(per_step, max(60, int(lease_len * 0.75 // max(1, n_steps)))))
    return fitted, timeout_cap


def plan_smoke(client: Client, study: Study, target: Target, max_usd: float | None) -> Report:
    """Plan one small seed of one representative arm on one real machine, alone on its GPU.

    Uses `[smoke]` overrides when present (so GPU smoke tests can keep real model dimensions
    for accurate VRAM/speed readings while `[practice]` stays tiny for laptop CPU checks),
    falling back to `[practice]` otherwise.
    """
    smoke_cfg = study.document.smoke or study.document.practice
    seeds = (smoke_cfg.seeds or study.document.practice.seeds or study.document.matrix.seeds)[:1]
    arms = (study.document.arms[0].name,) if study.document.arms else None
    most = max(stage.resources.gpus for stage in study.document.stages)
    small = target
    if target.total_gpus:
        size = min((s for s in target.sizes if s >= most), default=max(target.sizes))
        small = target.sized(1, size)
    elif target.nodes > 1 and not _wide(study.document):
        small = target.model_copy(update={"nodes": 1})
    small, stage_timeout_cap = _fit_smoke_lease(small, study.document, max_usd)

    def _smoke_stage(stage: Stage) -> Stage:
        upd: dict[str, Any] = {"resources": _alone(stage.resources)}
        if stage_timeout_cap is not None:
            upd["timeout"] = min(stage.timeout, stage_timeout_cap)
        return stage.model_copy(update=upd)

    doc_updates: dict[str, Any] = {
        "stages": tuple(_smoke_stage(stage) for stage in study.document.stages),
        "practice": smoke_cfg,
    }
    if stage_timeout_cap is not None and study.document.evaluator is not None:
        doc_updates["evaluator"] = study.document.evaluator.model_copy(
            update={"timeout": min(study.document.evaluator.timeout, stage_timeout_cap)}
        )
    alone = study.document.model_copy(update=doc_updates)
    quick = Study(study.path, study.root, alone)
    selection = Selection(mode=Mode.PRACTICE, seeds=seeds, arms=arms)
    return client.plan(quick, small, selection, max_usd=max_usd, purpose="smoke")


def _alone(need: Resources) -> Resources:
    return need.model_copy(update={"vram_gb": None, "max_jobs_per_gpu": None})


def _wide(document: StudyDocument) -> bool:
    return any(stage.resources.nodes > 1 for stage in document.stages)


SMOKE_VRAM_HEADROOM = 1.35
LOW_UTILIZATION_PERCENT = 30.0


def _machine_envelope(
    machines: Sequence[dict[str, Any]],
) -> tuple[float | None, float | None, float | None, str | None, float | None]:
    gpu_machines = [n for n in machines if n.get("vram_gb")]
    room = min((n["vram_gb"] for n in gpu_machines), default=None)
    cpus_per_gpu = min(
        (n["cpus"] / max(1, n.get("gpus") or 1) for n in gpu_machines if n.get("cpus") is not None),
        default=None,
    )
    ram_per_gpu = min(
        (
            n["memory_gb"] / max(1, n.get("gpus") or 1)
            for n in gpu_machines
            if n.get("memory_gb") is not None
        ),
        default=None,
    )
    hourly_rates = [
        n["hourly_usd"] / max(1, n.get("gpus") or 1)
        for n in gpu_machines
        if n.get("hourly_usd") is not None
    ]
    current_hourly = max(hourly_rates, default=None)
    current_gpu = next((n.get("gpu_model") for n in gpu_machines if n.get("gpu_model")), None)
    return room, cpus_per_gpu, ram_per_gpu, current_gpu, current_hourly


def _collect_stage_readings(job_list: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = {}
    for job in job_list:
        usage = job["usage"]
        if job["status"] != "done" or not usage:
            continue
        resources = job.get("resources") or {}
        found = stages.setdefault(
            job["stage"],
            {
                "seconds": 0.0,
                "peak_gpu_gb": 0.0,
                "busy": 0.0,
                "job_cpus": resources.get("cpus"),
                "job_memory_gb": resources.get("memory_gb"),
            },
        )
        found["seconds"] = max(found["seconds"], usage["seconds"])
        found["peak_gpu_gb"] = max(found["peak_gpu_gb"], usage["peak_gpu_gb"])
        found["busy"] = max(found["busy"], usage.get("gpu_percent") or 0.0)
        if resources.get("cpus") is not None:
            found["job_cpus"] = max(found["job_cpus"] or 0, int(resources["cpus"]))
        if resources.get("memory_gb") is not None:
            found["job_memory_gb"] = max(found["job_memory_gb"] or 0.0, float(resources["memory_gb"]))
    return stages


def _advise_stage(
    name: str,
    found: dict[str, Any],
    *,
    room: float | None,
    cpus_per_gpu: float | None,
    ram_per_gpu: float | None,
) -> tuple[list[str], float]:
    base = f"{name}: slowest job took {found['seconds']:.0f}s"
    if found["peak_gpu_gb"] <= 0:
        return [base], 0.0
    job_cpus, job_ram = found.get("job_cpus"), found.get("job_memory_gb")
    suggested = suggest(
        found["peak_gpu_gb"],
        found["busy"],
        room,
        cpus_per_gpu=cpus_per_gpu,
        job_cpus=job_cpus,
        memory_gb_per_gpu=ram_per_gpu,
        job_memory_gb=job_ram,
        headroom=SMOKE_VRAM_HEADROOM,
    )
    found.update(suggested)
    limit_note = _limit_note(
        suggested,
        peak_gb=found["peak_gpu_gb"],
        busy=found["busy"],
        room=room,
        cpus_per_gpu=cpus_per_gpu,
        job_cpus=job_cpus,
        ram_per_gpu=ram_per_gpu,
        job_ram=job_ram,
    )
    if limit_note:
        found["limited_by"] = limit_note[0]
    suffix = f" ({limit_note[1]})" if limit_note else ""
    lines = [
        f"{base}, used {found['peak_gpu_gb']:.1f} GB of GPU memory and kept the GPU "
        f"{found['busy']:.0f}% busy. Try vram_gb = {suggested['vram_gb']:g}, "
        f"max_jobs_per_gpu = {suggested['max_jobs_per_gpu']}{suffix}"
    ]
    if found["busy"] < LOW_UTILIZATION_PERCENT:
        found["low_gpu_utilization"] = True
        hint = (
            f"or pack up to {suggested['max_jobs_per_gpu']} jobs per GPU"
            if suggested["max_jobs_per_gpu"] > 1
            else "(check dataloader workers or batch size)"
        )
        lines.append(
            f"{name}: GPU utilization was low ({found['busy']:.0f}%) — possible "
            f"CPU/data-loading bottleneck, {hint}"
            if suggested["max_jobs_per_gpu"] > 1
            else f"{name}: GPU utilization was low ({found['busy']:.0f}%) — possible "
            f"CPU/data-loading bottleneck {hint}"
        )
    return lines, float(suggested["vram_gb"])


def _alternatives_line(
    alternatives: Sequence[dict[str, Any]],
    max_needed_vram: float,
    current_gpu: str | None,
    current_hourly: float | None,
) -> str | None:
    if not alternatives or max_needed_vram <= 0:
        return None
    picks = ", ".join(
        f"{a['gpu']} ({a['vram_gb']:g} GB, ${a['hourly_usd']:.2f}/h, stock {a['stock']})"
        for a in alternatives[:3]
    )
    vs = ""
    if current_gpu and current_hourly is not None:
        vs = f" vs {current_gpu} at ${current_hourly:.2f}/h"
    elif current_hourly is not None:
        vs = f" vs ${current_hourly:.2f}/h"
    return (
        f"Cheaper in-stock GPUs that fit {max_needed_vram:g} GB VRAM{vs}: {picks}. "
        "Edit your target file to switch"
    )


def _startup_advice(
    machines: Sequence[dict[str, Any]],
) -> tuple[dict[str, float] | None, list[str]]:
    measured = [
        n
        for n in machines
        if not n.get("local")
        and (n.get("boot_seconds") is not None or n.get("prepare_seconds") is not None)
    ]
    if not measured:
        return None, []
    boot_s = max(float(n.get("boot_seconds") or 0.0) for n in measured)
    prep_s = max(float(n.get("prepare_seconds") or 0.0) for n in measured)
    total_s = boot_s + prep_s
    summary = {"boot_seconds": round(boot_s, 2), "prepare_seconds": round(prep_s, 2)}
    if total_s < 1.0:
        return summary, []
    rate = sum(float(n.get("hourly_usd") or 0.0) for n in measured)
    cost_note = f", ${rate * total_s / 3600:.2f}" if rate > 0 else ""
    lines = [
        f"Startup: boot {boot_s:.0f}s · install {prep_s:.0f}s "
        f"({total_s:.0f}s before first job{cost_note})"
    ]
    if prep_s >= 30.0 and rate > 0:
        lines.append(
            f"Tip: install took {prep_s:.0f}s on every pod — run 'sendit image bake' "
            "or attach a [cache] volume to save ~1m/pod"
        )
    return summary, lines


def advice(
    status: dict[str, Any],
    *,
    alternatives: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Turn readings into CPU- and VRAM-aware settings plus right-sizing suggestions."""
    room, cpus_per_gpu, ram_per_gpu, current_gpu, current_hourly = _machine_envelope(
        status["machines"]
    )
    stages = _collect_stage_readings(status["job_list"])
    lines: list[str] = []
    max_needed_vram = 0.0
    for name, found in stages.items():
        stage_lines, needed = _advise_stage(
            name, found, room=room, cpus_per_gpu=cpus_per_gpu, ram_per_gpu=ram_per_gpu
        )
        lines.extend(stage_lines)
        max_needed_vram = max(max_needed_vram, needed)
    if alt_line := _alternatives_line(alternatives, max_needed_vram, current_gpu, current_hourly):
        lines.append(alt_line)
    startup_summary, startup_lines = _startup_advice(status.get("machines", ()))
    lines.extend(startup_lines)
    if any(found["peak_gpu_gb"] > 0 for found in stages.values()):
        lines.append("Practice/smoke settings may use less memory than real ones. Leave some room")
    return {
        "run": status["run"],
        "outcome": status["outcome"],
        "stages": stages,
        "startup": startup_summary,
        "gpu_alternatives": list(alternatives),
        "advice": lines,
    }


def _limit_note(
    suggested: dict[str, Any],
    *,
    peak_gb: float,
    busy: float,
    room: float | None,
    cpus_per_gpu: float | None,
    job_cpus: int | None,
    ram_per_gpu: float | None,
    job_ram: float | None,
) -> tuple[str, str] | None:
    del peak_gb
    vram = suggested["vram_gb"]
    by_memory = max(1, int((room or vram) // vram))
    by_compute = max(1, int(100 // max(busy, 1.0)))
    by_cpu = (
        max(1, int(cpus_per_gpu // max(1, job_cpus)))
        if cpus_per_gpu is not None and job_cpus
        else None
    )
    by_ram = (
        max(1, int(ram_per_gpu // job_ram))
        if ram_per_gpu is not None and job_ram and job_ram > 0
        else None
    )
    chosen = suggested["max_jobs_per_gpu"]
    if by_cpu is not None and chosen == by_cpu and by_cpu < min(by_memory, by_compute):
        return ("cpu", f"CPU-limited: {cpus_per_gpu:g} CPUs/GPU ÷ {job_cpus} CPUs/job")
    if by_ram is not None and chosen == by_ram and by_ram < min(by_memory, by_compute):
        return ("ram", f"RAM-limited: {ram_per_gpu:g} GB/GPU ÷ {job_ram:g} GB/job")
    if room is not None and chosen == by_memory and by_memory <= by_compute:
        return ("vram", f"VRAM-limited on {room:g} GB GPU")
    return None


def suggest(
    peak_gb: float,
    busy: float,
    room: float | None,
    *,
    cpus_per_gpu: float | None = None,
    job_cpus: int | None = None,
    memory_gb_per_gpu: float | None = None,
    job_memory_gb: float | None = None,
    headroom: float = 1.2,
) -> dict[str, Any]:
    """Pick a memory request with headroom, and cap packing by VRAM, compute, CPU, and RAM."""
    vram = math.ceil(peak_gb * headroom * 2) / 2
    by_memory = max(1, int((room or vram) // vram))
    by_compute = max(1, int(100 // max(busy, 1.0)))
    caps = [by_memory, by_compute, 64]
    if cpus_per_gpu is not None and job_cpus:
        caps.append(max(1, int(cpus_per_gpu // max(1, job_cpus))))
    if memory_gb_per_gpu is not None and job_memory_gb and job_memory_gb > 0:
        caps.append(max(1, int(memory_gb_per_gpu // job_memory_gb)))
    return {"vram_gb": vram, "max_jobs_per_gpu": min(caps)}


def query_alternatives(
    client: Client, status: dict[str, Any], target: Target
) -> list[dict[str, Any]]:
    """Ask the provider catalog for cheaper in-stock GPUs when peak VRAM is much smaller than rented.

    Never raises: network, auth, or unsupported-provider errors return an empty list.
    """
    if target.backend == "local" or not target.node.gpu:
        return []
    gpu_machines = [n for n in status.get("machines", ()) if n.get("vram_gb")]
    room = min((n["vram_gb"] for n in gpu_machines), default=None)
    if room is None:
        return []
    peaks = [
        job["usage"]["peak_gpu_gb"]
        for job in status.get("job_list", ())
        if job.get("status") == "done" and (job.get("usage") or {}).get("peak_gpu_gb", 0) > 0
    ]
    if not peaks:
        return []
    needed_vram = math.ceil(max(peaks) * SMOKE_VRAM_HEADROOM * 2) / 2
    if needed_vram > room * 0.75:
        return []
    rates = [
        n["hourly_usd"]
        for n in gpu_machines
        if n.get("hourly_usd") is not None and n["hourly_usd"] > 0
    ]
    max_hourly = max(rates, default=None)
    min_cuda = next((n.get("cuda") for n in gpu_machines if n.get("cuda")), None)
    try:
        answer = client.call(
            "gpu_alternatives",
            target=target.model_dump(mode="json"),
            min_vram_gb=needed_vram,
            max_hourly_usd=max_hourly,
            min_cuda=min_cuda,
        )
        items = answer.get("alternatives", [])
        return items if isinstance(items, list) else []
    except Exception:
        return []


__all__ = [
    "LOW_UTILIZATION_PERCENT",
    "SMOKE_VRAM_HEADROOM",
    "advice",
    "plan_smoke",
    "query_alternatives",
    "suggest",
]
