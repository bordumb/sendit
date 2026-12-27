"""Deciding which machine and GPU each job uses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from .primitives import DomainModel
from .study import Resources


class NodeShape(DomainModel):
    """What a machine really has."""

    gpus: int = 0
    vram_gb: float | None = None
    cpus: int = 1
    memory_gb: float | None = None
    gpu_model: str | None = None

    def fits(self, need: Resources) -> bool:
        """Whether an empty machine of this shape can host one rank of the job."""
        return NodeLoad(self).try_place(need) is not None


class Assignment(DomainModel):
    """GPUs given to a job on one machine."""

    node: str
    gpus: tuple[int, ...] = ()
    shared: bool = False


@dataclass(frozen=True)
class NodeLoad:
    """Free capacity on one machine."""

    shape: NodeShape
    cpus_used: int = 0
    memory_used: float = 0.0
    gpu_share: Mapping[int, float] = field(default_factory=dict)
    gpu_jobs: Mapping[int, int] = field(default_factory=dict)
    gpu_cap: Mapping[int, int] = field(default_factory=dict)

    def _has_seat(self, gpu: int, cap: int) -> bool:
        """Whether one more job fits under the lowest limit of every job on the GPU."""
        return self.gpu_jobs.get(gpu, 0) < min(cap, self.gpu_cap.get(gpu, cap))

    def adding(self, need: Resources, gpus: Iterable[int], *, exclusive: bool) -> NodeLoad:
        """Return the load with one more job on it."""
        share, cap = self._share(need, exclusive=exclusive), _seats(need, exclusive=exclusive)
        shares, jobs, caps = dict(self.gpu_share), dict(self.gpu_jobs), dict(self.gpu_cap)
        for gpu in gpus:
            shares[gpu] = shares.get(gpu, 0.0) + share
            jobs[gpu] = jobs.get(gpu, 0) + 1
            caps[gpu] = min(cap, caps.get(gpu, cap))
        return replace(
            self,
            cpus_used=self.cpus_used + need.cpus,
            memory_used=self.memory_used + (need.memory_gb or 0.0),
            gpu_share=shares,
            gpu_jobs=jobs,
            gpu_cap=caps,
        )

    def _share(self, need: Resources, *, exclusive: bool) -> float:
        if need.vram_gb is None or exclusive or not self.shape.vram_gb:
            return 1.0
        return need.vram_gb / self.shape.vram_gb

    def try_place(
        self, need: Resources, *, exclusive: bool = False
    ) -> tuple[tuple[int, ...], NodeLoad] | None:
        """Return chosen GPUs and the new load, or `None` when the job does not fit."""
        shape = self.shape
        if self.cpus_used + need.cpus > shape.cpus:
            return None
        memory = need.memory_gb or 0.0
        if shape.memory_gb is not None and self.memory_used + memory > shape.memory_gb:
            return None
        if need.vram_gb is not None and (shape.vram_gb is None or need.vram_gb > shape.vram_gb):
            return None
        share, cap = self._share(need, exclusive=exclusive), _seats(need, exclusive=exclusive)
        chosen: list[int] = []
        if need.gpus:
            free = {gpu: 1.0 - self.gpu_share.get(gpu, 0.0) for gpu in range(shape.gpus)}
            roomy = sorted(
                (g for g, room in free.items() if room + 1e-9 >= share and self._has_seat(g, cap)),
                key=lambda gpu: (-free[gpu], gpu),
            )
            if len(roomy) < need.gpus:
                return None
            chosen = sorted(roomy[: need.gpus])
        return tuple(chosen), self.adding(need, chosen, exclusive=exclusive)


def _seats(need: Resources, *, exclusive: bool) -> int:
    """Return how many jobs this one tolerates on its GPU, counting itself."""
    return 1 if exclusive or need.vram_gb is None else need.max_jobs_per_gpu or 1


@dataclass(frozen=True)
class Running:
    """A job occupying machines."""

    resources: Resources
    exclusive: bool
    assignments: tuple[Assignment, ...]


def load_of(name: str, shape: NodeShape, running: Iterable[Running]) -> NodeLoad:
    """Work out a machine's load from the jobs on it."""
    load = NodeLoad(shape)
    for job in running:
        for spot in job.assignments:
            if spot.node == name:
                load = load.adding(job.resources, spot.gpus, exclusive=job.exclusive)
    return load


def place(
    need: Resources,
    loads: Mapping[str, NodeLoad],
    *,
    exclusive: bool = False,
    avoid: Iterable[str] = (),
    models: Iterable[str] | None = None,
) -> tuple[Assignment, ...] | None:
    """Pick machines for one job, or return `None` if it must wait.

    The emptiest machines come first. A job spanning several machines starts only when
    all of them have room. Machines in `avoid` are used only as a last resort.
    """
    shunned = set(avoid)
    allowed = None if models is None else set(models)
    options: list[tuple[tuple[float, ...], str, tuple[int, ...], bool]] = []
    for name, load in loads.items():
        if allowed is not None and (load.shape.gpu_model or "") not in allowed:
            continue
        found = load.try_place(need, exclusive=exclusive)
        if found is None:
            continue
        gpus, _ = found
        busy = max((load.gpu_share.get(gpu, 0.0) for gpu in gpus), default=0.0)
        rank = (float(name in shunned), busy, load.cpus_used / load.shape.cpus)
        shared = need.vram_gb is not None and not exclusive
        options.append((rank, name, gpus, shared))
    if len(options) < need.nodes:
        return None
    options.sort(key=lambda option: (option[0], option[1]))
    if need.nodes > 1 and any(name in shunned for _, name, _, _ in options[: need.nodes]):
        return None
    return tuple(
        Assignment(node=name, gpus=gpus, shared=shared)
        for _, name, gpus, shared in options[: need.nodes]
    )
