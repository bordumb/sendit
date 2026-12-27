"""Device topologies, multi-slot GPU sharing hygiene, and lease-capped cost envelopes."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .primitives import (
    DomainModel,
    EnvMap,
    HostAddress,
    InstanceId,
    NonNegativeUsd,
    PortNumber,
    PositiveSeconds,
    PositiveUsdRate,
    RemotePosixPath,
    SshUser,
)


class CpuSlotTopology(DomainModel):
    """Multi-slot CPU node topology enforcing thread isolation per worker process."""

    accelerator: Literal["cpu"] = "cpu"
    slots_per_node: int = Field(default=1, ge=1, le=256)
    threads_per_slot: int = Field(default=1, ge=1, le=64)
    pin_jax_cpu: bool = True

    @property
    def total_slots_per_node(self) -> int:
        """Return total concurrent worker slots on one compute node."""
        return self.slots_per_node

    def slot_environment(self, *, device_index: int, slot_index: int) -> EnvMap:
        """Build deterministic environment variables isolating one CPU worker slot.

        Args:
            device_index: Logical CPU device index (must be zero for CPU nodes).
            slot_index: Worker slot index within the node.

        Returns:
            Validated `EnvMap` preventing BLAS and XLA thread oversubscription.
        """
        if device_index != 0 or not (0 <= slot_index < self.slots_per_node):
            raise ValueError("invalid CPU slot coordinates")
        threads = str(self.threads_per_slot)
        pairs: dict[str, str] = {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "VECLIB_MAXIMUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
        }
        if self.pin_jax_cpu:
            pairs["JAX_PLATFORMS"] = "cpu"
            if self.threads_per_slot == 1:
                pairs["XLA_FLAGS"] = (
                    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
                )
        return EnvMap.from_pairs(pairs)


class GpuSlotTopology(DomainModel):
    """Multi-GPU and shared-GPU slot topology with shared persistent compiler caching.

    Makes VRAM preallocation combined with multi-slot GPU sharing unrepresentable,
    preventing deterministic out-of-memory failures when packing stages onto one GPU.
    """

    accelerator: Literal["gpu"] = "gpu"
    gpus_per_node: int = Field(default=1, ge=1, le=16)
    slots_per_gpu: int = Field(default=1, ge=1, le=16)
    host_threads_per_slot: int = Field(default=1, ge=1, le=32)
    compiler_cache_dir: RemotePosixPath = "/tmp/sendit_compiler_cache"
    preallocate_vram: bool = False
    pin_jax_cuda: bool = False

    @model_validator(mode="after")
    def _forbid_preallocation_when_sharing_gpu(self) -> Self:
        if self.slots_per_gpu > 1 and self.preallocate_vram:
            raise ValueError(
                "preallocate_vram cannot be enabled when slots_per_gpu > 1 on a shared GPU"
            )
        return self

    @property
    def total_slots_per_node(self) -> int:
        """Return total concurrent worker slots across all GPUs on one node."""
        return self.gpus_per_node * self.slots_per_gpu

    def slot_environment(self, *, device_index: int, slot_index: int) -> EnvMap:
        """Build environment hygiene for a specific `(gpu_index, slot_index)` pair.

        Args:
            device_index: Zero-based GPU index on the host (`CUDA_VISIBLE_DEVICES`).
            slot_index: Zero-based concurrent worker index on that GPU.

        Returns:
            Validated `EnvMap` configuring GPU visibility, shared compiler caches,
            allocator fragmentation hygiene, and CPU thread caps.
        """
        if not (0 <= device_index < self.gpus_per_node):
            raise ValueError(f"device_index {device_index} outside 0..{self.gpus_per_node - 1}")
        if not (0 <= slot_index < self.slots_per_gpu):
            raise ValueError(f"slot_index {slot_index} outside 0..{self.slots_per_gpu - 1}")
        threads = str(self.host_threads_per_slot)
        pairs: dict[str, str] = {
            "PYTHONUNBUFFERED": "1",
            "CUDA_VISIBLE_DEVICES": str(device_index),
            "OMP_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "JAX_COMPILATION_CACHE_DIR": f"{self.compiler_cache_dir}/jax",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
            "TRITON_CACHE_DIR": f"{self.compiler_cache_dir}/triton_g{device_index}_s{slot_index}",
            "TORCHINDUCTOR_CACHE_DIR": f"{self.compiler_cache_dir}/inductor",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        if not self.preallocate_vram:
            pairs["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        if self.pin_jax_cuda:
            pairs["JAX_PLATFORMS"] = "cuda"
        return EnvMap.from_pairs(pairs)


type NodeTopology = Annotated[CpuSlotTopology | GpuSlotTopology, Field(discriminator="accelerator")]


class SlotCoordinate(DomainModel):
    """Exact placement address of one execution slot on a local or remote node."""

    node_id: InstanceId
    node_index: int = Field(ge=0)
    device_index: int = Field(ge=0)
    slot_index: int = Field(ge=0)

    @property
    def label(self) -> str:
        """Return compact human-readable slot identifier."""
        return f"{self.node_id}:d{self.device_index}:s{self.slot_index}"


def expand_round_robin_slots(
    node_ids: tuple[InstanceId, ...], topology: NodeTopology
) -> tuple[SlotCoordinate, ...]:
    """Order execution slots across nodes and devices first before stacking shared slots.

    Spreading initial jobs across distinct hosts and distinct GPUs maximizes memory
    headroom and bandwidth before co-locating multiple slots onto the same device.

    Args:
        node_ids: Ordered tuple of unique node identifiers in the fleet.
        topology: Validated CPU or GPU node topology.

    Returns:
        Tuple of `SlotCoordinate` entries in round-robin dispatch priority order.
    """
    if not node_ids or len(set(node_ids)) != len(node_ids):
        raise ValueError("node_ids must be non-empty and unique")
    if isinstance(topology, CpuSlotTopology):
        return tuple(
            SlotCoordinate(
                node_id=node_id,
                node_index=node_idx,
                device_index=0,
                slot_index=slot_idx,
            )
            for slot_idx in range(topology.slots_per_node)
            for node_idx, node_id in enumerate(node_ids)
        )
    return tuple(
        SlotCoordinate(
            node_id=node_id,
            node_index=node_idx,
            device_index=gpu_idx,
            slot_index=slot_idx,
        )
        for slot_idx in range(topology.slots_per_gpu)
        for gpu_idx in range(topology.gpus_per_node)
        for node_idx, node_id in enumerate(node_ids)
    )


class SshEndpoint(DomainModel):
    """Direct SSH connection target for one provisioned compute node."""

    instance_id: InstanceId
    host: HostAddress
    port: PortNumber = 22
    user: SshUser = "root"


class LeasePolicy(DomainModel):
    """Hard wall-clock lease and cost ceiling for ephemeral cloud compute.

    Enforces `job_timeout_seconds <= lease_seconds` and verifies any optional
    hard budget ceiling at parse time so runaway configurations cannot be built.
    """

    lease_seconds: int = Field(ge=60, le=86400)
    job_timeout_seconds: PositiveSeconds
    hourly_rate_usd_per_node: PositiveUsdRate
    max_budget_usd: PositiveUsdRate | None = None

    @model_validator(mode="after")
    def _check_timeout_within_lease(self) -> Self:
        if self.job_timeout_seconds > self.lease_seconds:
            raise ValueError("job_timeout_seconds must not exceed lease_seconds")
        return self

    def total_hourly_rate_usd(self, node_count: int) -> NonNegativeUsd:
        """Compute combined hourly burn rate across `node_count` instances.

        Args:
            node_count: Number of provisioned nodes (`>= 1`).

        Returns:
            Hourly USD burn rate across the fleet.
        """
        if node_count < 1:
            raise ValueError("node_count must be at least 1")
        return round(node_count * self.hourly_rate_usd_per_node, 6)

    def max_compute_usd(self, node_count: int) -> NonNegativeUsd:
        """Compute worst-case spend if every node runs until lease expiration.

        Args:
            node_count: Number of provisioned nodes (`>= 1`).

        Returns:
            Maximum possible compute cost in USD under the hard lease cap.
        """
        return round(self.total_hourly_rate_usd(node_count) * (self.lease_seconds / 3600.0), 4)

    def assert_within_budget(self, node_count: int) -> None:
        """Verify worst-case fleet spend against `max_budget_usd` if configured.

        Args:
            node_count: Number of nodes to provision.

        Raises:
            ValueError: If `max_compute_usd(node_count)` exceeds `max_budget_usd`.
        """
        if self.max_budget_usd is not None:
            worst_case = self.max_compute_usd(node_count)
            if worst_case > self.max_budget_usd:
                raise ValueError(
                    f"worst-case lease spend ${worst_case:.4f} exceeds budget cap "
                    f"${self.max_budget_usd:.4f}"
                )

    def estimate_spend_usd(self, node_count: int, elapsed_seconds: float) -> NonNegativeUsd:
        """Estimate actual USD spend for `node_count` nodes over `elapsed_seconds`.

        Args:
            node_count: Number of provisioned nodes (`>= 1`).
            elapsed_seconds: Wall-clock duration in seconds (`>= 0`).

        Returns:
            Estimated USD spend rounded to 4 decimal places.
        """
        clamped = max(0.0, elapsed_seconds)
        return round(self.total_hourly_rate_usd(node_count) * (clamped / 3600.0), 4)

    def for_practice(self, max_lease_seconds: int = 900) -> LeasePolicy:
        """Derive a bounded practice-mode lease policy capped to `max_lease_seconds`.

        Args:
            max_lease_seconds: Maximum lease duration in seconds (`>= 60`).

        Returns:
            New `LeasePolicy` with clamped lease and job timeout values.
        """
        if max_lease_seconds < 60:
            raise ValueError("max_lease_seconds must be at least 60")
        capped_lease = min(self.lease_seconds, max_lease_seconds)
        return self.model_copy(
            update={
                "lease_seconds": capped_lease,
                "job_timeout_seconds": min(self.job_timeout_seconds, capped_lease),
            }
        )


class LeaseReceipt(DomainModel):
    """Immutable pre-launch audit record written before cloud instances run jobs."""

    provider: Literal["local", "fly", "runpod", "aws"]
    fleet_tag: str = Field(min_length=1)
    started_at_unix: float
    instance_names: tuple[str, ...] = Field(min_length=1)
    node_count: int = Field(ge=1)
    slots_per_node: int = Field(ge=1)
    lease_seconds: int = Field(ge=60)
    total_hourly_rate_usd: NonNegativeUsd
    max_compute_usd: NonNegativeUsd
    air_gapped: bool


class NodeRecord(DomainModel):
    """Immutable readiness snapshot of one provisioned host in a fleet."""

    instance_id: InstanceId
    name: str = Field(min_length=1)
    accelerator: Literal["cpu", "gpu"]
    slots: int = Field(ge=1)
    guest_lease_armed: bool
    endpoint: str | None = None


class TeardownReceipt(DomainModel):
    """Immutable post-teardown audit record proving release of ephemeral resources."""

    provider: Literal["local", "fly", "runpod", "aws"]
    fleet_tag: str = Field(min_length=1)
    ended_at_unix: float
    wall_seconds: float = Field(ge=0.0)
    estimated_usd: NonNegativeUsd
    terminated_ids: tuple[InstanceId, ...]
    verified_empty: bool
