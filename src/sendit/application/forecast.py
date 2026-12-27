"""Estimating how long a plan takes by placing its jobs on pretend machines."""

from __future__ import annotations

import heapq
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from ..domain.jobs import Job
from ..domain.placement import NodeLoad, NodeShape, Running, load_of, place
from ..domain.target import Target

_UNKNOWN_CPUS = 1 << 20


@dataclass(frozen=True)
class Forecast:
    """The result of playing a plan forward with every job at its timeout."""

    seconds: float
    machines: int
    gpus: int
    at_once: int
    per_gpu: int
    impossible: tuple[str, ...] = ()


def shape_of(target: Target, gpus: int, vram_gb: float | None = None) -> NodeShape:
    """Return what a machine of this target will have, as far as anyone knows yet."""
    node = target.node
    return NodeShape(
        gpus=gpus,
        vram_gb=node.gpu_memory_gb or vram_gb,
        cpus=node.cpus or _UNKNOWN_CPUS,
        memory_gb=node.memory_gb,
        gpu_model=node.gpu,
    )


def forecast(
    jobs: Iterable[Job],
    target: Target,
    *,
    done: Collection[str] = (),
    gpus: int | None = None,
    here: NodeShape | None = None,
) -> Forecast:
    """Play the plan forward with the coordinator's own placement rules.

    Args:
        jobs: Every job, parents first.
        target: Machines to pretend with.
        done: Jobs that are already finished.
        gpus: GPUs per machine, when the target allows several sizes.
        here: The real shape of the machine, when it is known.
    """
    size = target.sizes[0] if gpus is None else gpus
    machines = target.count // max(1, size) if target.total_gpus else target.nodes
    shape = here or shape_of(target, size)
    names = [f"m{n}" for n in range(machines)]
    pending = {job.id: job for job in jobs if job.id not in done}
    finished = set(done)
    chain = _chains(pending)
    running: dict[str, Running] = {}
    clock, ends = 0.0, []
    at_once = per_gpu = 0
    impossible = tuple(
        job.key
        for job in pending.values()
        if not shape.fits(job.resources) or job.resources.nodes > machines
    )
    if impossible:
        return Forecast(0.0, machines, size, 0, 0, impossible)
    order = {job_id: index for index, job_id in enumerate(pending)}
    while pending or running:
        ready = [
            job
            for job in pending.values()
            if all(parent.job_id in finished for parent in job.parents)
        ]
        loads: dict[str, NodeLoad] = {n: load_of(n, shape, running.values()) for n in names}
        for job in sorted(ready, key=lambda j: (-chain[j.id], order[j.id])):
            spots = place(job.resources, loads)
            if spots is None:
                continue
            running[job.id] = Running(job.resources, exclusive=False, assignments=spots)
            for spot in spots:
                loads[spot.node] = loads[spot.node].adding(
                    job.resources, spot.gpus, exclusive=False
                )
            heapq.heappush(ends, (clock + job.timeout, job.id))
            del pending[job.id]
        at_once = max(at_once, len(running))
        per_gpu = max([per_gpu, *(n for load in loads.values() for n in load.gpu_jobs.values())])
        clock, job_id = heapq.heappop(ends)
        del running[job_id]
        finished.add(job_id)
        while ends and ends[0][0] <= clock:
            job_id = heapq.heappop(ends)[1]
            del running[job_id]
            finished.add(job_id)
    return Forecast(clock, machines, size, at_once, per_gpu)


def _chains(jobs: dict[str, Job]) -> dict[str, int]:
    longest = {job_id: job.timeout for job_id, job in jobs.items()}
    for job in reversed(list(jobs.values())):
        for parent in job.parents:
            if parent.job_id in jobs:
                longest[parent.job_id] = max(
                    longest[parent.job_id], jobs[parent.job_id].timeout + longest[job.id]
                )
    return longest
