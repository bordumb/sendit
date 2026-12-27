"""Measuring one small run, to replace guesses about memory and speed with readings."""

from __future__ import annotations

import math
from typing import Any

from ...application.compiler import Selection
from ...domain.study import Mode, Resources, StudyDocument
from ...domain.target import Target
from ..client import Client, Report, Study


def plan_smoke(client: Client, study: Study, target: Target, max_usd: float | None) -> Report:
    """Plan the practice version of one seed on one machine, each job alone on its GPU."""
    alone = study.document.model_copy(
        update={
            "stages": tuple(
                stage.model_copy(update={"resources": _alone(stage.resources)})
                for stage in study.document.stages
            )
        }
    )
    seeds = (study.document.practice.seeds or study.document.matrix.seeds)[:1]
    most = max(stage.resources.gpus for stage in study.document.stages)
    small = target
    if target.total_gpus:
        size = min((s for s in target.sizes if s >= most), default=max(target.sizes))
        small = target.sized(1, size)
    elif target.nodes > 1 and not _wide(study.document):
        small = target.model_copy(update={"nodes": 1})
    quick = Study(study.path, study.root, alone)
    selection = Selection(mode=Mode.PRACTICE, seeds=seeds)
    return client.plan(quick, small, selection, max_usd=max_usd, purpose="smoke")


def _alone(need: Resources) -> Resources:
    return need.model_copy(update={"vram_gb": None, "max_jobs_per_gpu": None})


def _wide(document: StudyDocument) -> bool:
    return any(stage.resources.nodes > 1 for stage in document.stages)


def advice(status: dict[str, Any]) -> dict[str, Any]:
    """Turn readings into suggested settings for each stage."""
    memory = [n["vram_gb"] for n in status["machines"] if n["vram_gb"]]
    room = min(memory, default=None)
    stages: dict[str, dict[str, Any]] = {}
    for job in status["job_list"]:
        usage = job["usage"]
        if job["status"] != "done" or not usage:
            continue
        found = stages.setdefault(job["stage"], {"seconds": 0.0, "peak_gpu_gb": 0.0, "busy": 0.0})
        found["seconds"] = max(found["seconds"], usage["seconds"])
        found["peak_gpu_gb"] = max(found["peak_gpu_gb"], usage["peak_gpu_gb"])
        found["busy"] = max(found["busy"], usage.get("gpu_percent") or 0.0)
    lines = []
    for name, found in stages.items():
        text = f"{name}: slowest job took {found['seconds']:.0f}s"
        if found["peak_gpu_gb"] > 0:
            suggested = suggest(found["peak_gpu_gb"], found["busy"], room)
            found.update(suggested)
            text += (
                f", used {found['peak_gpu_gb']:.1f} GB of GPU memory and kept the GPU "
                f"{found['busy']:.0f}% busy. Try vram_gb = {suggested['vram_gb']:g}, "
                f"max_jobs_per_gpu = {suggested['max_jobs_per_gpu']}"
            )
        lines.append(text)
    if any(found["peak_gpu_gb"] > 0 for found in stages.values()):
        lines.append("Practice settings may use less memory than real ones. Leave some room")
    return {"run": status["run"], "outcome": status["outcome"], "stages": stages, "advice": lines}


def suggest(peak_gb: float, busy: float, room: float | None) -> dict[str, Any]:
    """Pick a memory request with headroom, and how many jobs can share before compute is full."""
    vram = math.ceil(peak_gb * 1.2 * 2) / 2
    by_memory = max(1, int((room or vram) // vram))
    by_compute = max(1, int(100 // max(busy, 1.0)))
    return {"vram_gb": vram, "max_jobs_per_gpu": min(by_memory, by_compute, 64)}
