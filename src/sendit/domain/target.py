"""Target files: the machines a run may use, and what they may cost."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .primitives import (
    DomainModel,
    NonNegativeFloat,
    PluginName,
    PositiveFloat,
    Seconds,
    tuples,
)
from .shapes import default_shapes, parse_shape

GPU_MEMORY_GB: dict[str, float] = {
    "T4": 16,
    "V100": 16,
    "L4": 24,
    "A10G": 24,
    "RTX3090": 24,
    "RTX4090": 24,
    "RTX5090": 32,
    "A100-40GB": 40,
    "L40S": 48,
    "RTXA6000": 48,
    "A100": 80,
    "H100": 80,
    "RTXPRO6000": 96,
    "H200": 141,
    "B200": 180,
}


class NodeSpec(DomainModel):
    """The machine to request. Unset amounts are learned from the real machine."""

    gpu: str | None = None
    gpus: int = Field(default=0, ge=0, le=64)
    vram_gb: PositiveFloat | None = None
    cpus: int | None = Field(default=None, ge=1)
    memory_gb: PositiveFloat | None = None
    disk_gb: int = Field(default=50, ge=1)
    size: str | None = None

    @model_validator(mode="after")
    def _known_gpu(self) -> Self:
        if self.gpus and self.gpu is None and self.vram_gb is None:
            raise ValueError("node.gpus needs node.gpu or node.vram_gb")
        if self.gpu and self.vram_gb is None and self.gpu not in GPU_MEMORY_GB:
            raise ValueError(f"unknown GPU {self.gpu!r}: set node.vram_gb as well")
        return self

    @property
    def gpu_memory_gb(self) -> float | None:
        """Memory of one GPU."""
        return self.vram_gb or GPU_MEMORY_GB.get(self.gpu or "")


class Lease(DomainModel):
    """How long machines may live and how much they may cost."""

    length: Seconds = Field(ge=60)
    renew: bool = False
    max_budget_usd: PositiveFloat
    max_hourly_usd_per_node: NonNegativeFloat | None = None
    max_hourly_usd_per_gpu: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _one_price(self) -> Self:
        if (self.max_hourly_usd_per_node is None) == (self.max_hourly_usd_per_gpu is None):
            raise ValueError("set either max_hourly_usd_per_node or max_hourly_usd_per_gpu")
        return self

    def hourly(self, gpus: int) -> float:
        """Return the highest hourly price allowed for a machine with this many GPUs."""
        if self.max_hourly_usd_per_node is not None:
            return self.max_hourly_usd_per_node
        return (self.max_hourly_usd_per_gpu or 0.0) * gpus


class CacheConfig(DomainModel):
    """Persistent package and compiler cache attached to machines (Layer A)."""

    volume_id: str | None = None
    name: str | None = None
    data_center: str | None = None
    mount_path: str = "/sendit-cache"
    uv_cache: bool = True
    compiler_cache: bool = True
    max_gb: PositiveFloat = 40.0


class Target(DomainModel):
    """Where to run. Changing this file moves a study without changing its results."""

    backend: PluginName
    infra: str | None = None
    region: str | None = None
    nodes: int = Field(default=1, ge=1, le=1000)
    total_gpus: int | None = Field(default=None, ge=1, le=8000)
    shapes: tuple[str, ...] = ()
    wait_for_stock: Seconds = 1800
    spot: bool = False
    retries: int = Field(default=1, ge=0, le=20)
    max_replacements: int | None = Field(default=None, ge=0)
    node: NodeSpec = NodeSpec()
    lease: Lease | None = None
    cache: CacheConfig | None = None
    isolation: Literal["declared", "enforced"] = "declared"
    cpu_stages: Literal["auto", "local", "remote"] = "auto"
    options: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> Target:
        """Parse plain TOML or JSON data."""
        return cls.model_validate(tuples(raw))

    @property
    def count(self) -> int:
        """How much to rent: GPUs when `total_gpus` is set, otherwise machines."""
        return self.total_gpus or self.nodes

    @property
    def replacements(self) -> int:
        """How many extra machines (or GPUs, with `total_gpus`) may be requested."""
        return 2 * self.count if self.max_replacements is None else self.max_replacements

    @property
    def sizes(self) -> tuple[int, ...]:
        """GPUs per machine, in the order to try."""
        if self.total_gpus is None:
            return (self.node.gpus,)
        shapes = self.shapes or default_shapes(self.total_gpus)
        return tuple(dict.fromkeys(parse_shape(shape)[1] for shape in shapes))

    def weight(self, gpus: int) -> int:
        """How much one machine with this many GPUs adds to `count`."""
        return gpus if self.total_gpus else 1

    def sized(self, machines: int, gpus: int) -> Target:
        """Return the plain request a provider sees: some machines of one exact size."""
        if self.total_gpus is None:
            return self.model_copy(update={"nodes": machines})
        lease = self.lease
        if lease is not None:
            price = {"max_hourly_usd_per_node": lease.hourly(gpus), "max_hourly_usd_per_gpu": None}
            lease = lease.model_copy(update=price)
        node = self.node.model_copy(update={"gpus": gpus})
        changes = {"nodes": machines, "node": node, "lease": lease, "total_gpus": None}
        return self.model_copy(update={**changes, "shapes": ()})

    @model_validator(mode="after")
    def _one_way_to_size(self) -> Self:
        if self.total_gpus is None:
            if self.shapes:
                raise ValueError("shapes needs total_gpus")
            return self
        set_too = [f"node.{n}" for n in ("gpus", "cpus", "memory_gb") if getattr(self.node, n)]
        if self.nodes != 1 or set_too:
            names = ", ".join((["nodes"] if self.nodes != 1 else []) + set_too)
            raise ValueError(f"total_gpus picks the machine size, so remove {names}")
        if self.node.gpu_memory_gb is None:
            raise ValueError("total_gpus needs node.gpu")
        if self.lease is not None and self.lease.max_hourly_usd_per_gpu is None:
            raise ValueError("total_gpus can rent any size, so set lease.max_hourly_usd_per_gpu")
        for shape in self.shapes:
            machines, gpus = parse_shape(shape)
            if machines * gpus != self.total_gpus:
                raise ValueError(
                    f"shape {shape!r} has {machines * gpus} GPUs, not {self.total_gpus}"
                )
        return self

    @model_validator(mode="after")
    def _within_budget(self) -> Self:
        if self.lease is not None:
            rate = self.lease.hourly(self.total_gpus or self.node.gpus)
            ceiling = rate * (1 if self.total_gpus else self.nodes) * self.lease.length / 3600
            if ceiling > self.lease.max_budget_usd + 1e-9:
                raise ValueError(
                    f"one lease can cost ${ceiling:.2f}, which is over the "
                    f"${self.lease.max_budget_usd:.2f} budget"
                )
        return self
