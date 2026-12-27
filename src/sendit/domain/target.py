"""Target files: the machines a run may use, and what they may cost."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .primitives import DomainModel, NonNegativeFloat, PluginName, PositiveFloat, Seconds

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
    max_hourly_usd_per_node: NonNegativeFloat

    def period_usd(self, nodes: int) -> float:
        """Return the highest cost of one lease period."""
        return nodes * self.max_hourly_usd_per_node * self.length / 3600


class Target(DomainModel):
    """Where to run. Changing this file moves a study without changing its results."""

    backend: PluginName
    infra: str | None = None
    region: str | None = None
    nodes: int = Field(default=1, ge=1, le=1000)
    spot: bool = False
    retries: int = Field(default=1, ge=0, le=20)
    max_replacements: int | None = Field(default=None, ge=0)
    node: NodeSpec = NodeSpec()
    lease: Lease | None = None
    isolation: Literal["declared", "enforced"] = "declared"
    options: dict[str, Any] = Field(default_factory=dict)

    @property
    def replacements(self) -> int:
        """How many extra machines may be requested."""
        return 2 * self.nodes if self.max_replacements is None else self.max_replacements

    @model_validator(mode="after")
    def _within_budget(self) -> Self:
        if self.lease is not None:
            ceiling = self.lease.period_usd(self.nodes)
            if ceiling > self.lease.max_budget_usd + 1e-9:
                raise ValueError(
                    f"one lease can cost ${ceiling:.2f}, which is over the "
                    f"${self.lease.max_budget_usd:.2f} budget"
                )
        return self
