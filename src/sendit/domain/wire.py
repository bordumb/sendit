"""Messages between the coordinator and the agent on each machine.

The same shapes are published as JSON Schema in `agent/protocol.schema.json`.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from .jobs import BlobKind
from .primitives import CallableRef, DomainModel, JsonValue, Name, RelativePath, Scalar, Sha256
from .study import Launcher

PROTOCOL = 1


class BlobSource(DomainModel):
    """A file the agent needs, and a link to it where the store supports links."""

    sha256: Sha256
    size: int = Field(ge=0)
    kind: BlobKind = Field(default=BlobKind.FILE, strict=False)
    link: str | None = None
    file_links: dict[Sha256, str] = Field(default_factory=dict)


class InputFile(DomainModel):
    """An output of a parent job."""

    task: Name
    output: Name
    filename: str
    blob: BlobSource


class DataFile(DomainModel):
    """A dataset. Sealed ones arrive encrypted, with a key for this job only."""

    alias: Name
    filename: str
    blob: BlobSource
    plain_sha256: Sha256
    key: str | None = Field(default=None, repr=False)


class OutputWanted(DomainModel):
    """A file or folder the job promised to write."""

    name: Name
    path: RelativePath


class ResumePoint(DomainModel):
    """The latest checkpoint of an earlier attempt."""

    step: int
    blob: BlobSource
    phase: str = ""


class RankPlan(DomainModel):
    """This machine's place in a job that spans several."""

    node_rank: int = 0
    nodes: int = 1
    processes_per_node: int = 1
    address: str = "127.0.0.1"
    port: int = 29500


class EnvironmentSetup(DomainModel):
    """A step that builds the Python environment once per machine."""

    key: Sha256
    archive: BlobSource
    command: tuple[str, ...]
    python: str
    lock_sha256: Sha256 | None = None
    cache_dir: str | None = None
    uv_cache: bool = False
    baked_venv: str | None = None
    python_version: str | None = None


class JobOrder(DomainModel):
    """Everything an agent needs to run one attempt."""

    job_id: Sha256
    key: str
    attempt: int = Field(ge=1)
    kind: str
    entrypoint: CallableRef
    stage: Name
    task: Name
    seed: int
    seeds: dict[str, int]
    axes: dict[str, Scalar] = Field(default_factory=dict)
    params: dict[str, JsonValue] = Field(default_factory=dict)
    arm: str | None = None
    mode: str
    code: BlobSource | None = None
    python: tuple[str, ...]
    setup: EnvironmentSetup | None = None
    env: dict[str, str] = Field(default_factory=dict)
    secret_names: tuple[str, ...] = ()
    inputs: tuple[InputFile, ...] = ()
    records: dict[str, JsonValue] = Field(default_factory=dict)
    datasets: tuple[DataFile, ...] = ()
    outputs: tuple[OutputWanted, ...] = ()
    resume: ResumePoint | None = None
    timeout: int = Field(ge=1)
    checkpoint_every: int | None = None
    checkpoint_every_steps: int | None = None
    checkpoint_on_preempt: bool = True
    checkpoint_keep_last: int = 2
    checkpoint_grace_seconds: int = 60
    checkpoint_stop_at: int | None = None
    gpus: tuple[int, ...] = ()
    vram_limit_gb: float | None = None
    memory_fraction: float | None = None
    launcher: Launcher = Field(default=Launcher.NONE, strict=False)
    ranks: RankPlan = RankPlan()
    deny_network: bool = False
    share_compiled: bool = False
    compile_group: Sha256 | None = None
    compile_wait: int = 0
    cache_dir: str | None = None
    compiler_cache: bool = False


class Preparation(DomainModel):
    """A command run once on a machine before it gets any job."""

    command: tuple[str, ...]
    timeout: int
    code: BlobSource | None = None
    python: tuple[str, ...] = ()
    setup: EnvironmentSetup | None = None
    env: dict[str, str] = Field(default_factory=dict)
    compiled: BlobSource | None = None


class GpuInfo(DomainModel):
    """One GPU as the machine reports it."""

    index: int
    model: str
    memory_gb: float
    driver: str = ""


class Hardware(DomainModel):
    """What the agent found on its machine."""

    os: str
    arch: str
    cpus: int
    memory_gb: float
    gpus: tuple[GpuInfo, ...] = ()
    gpu_watch: bool = False
    network_block: bool = False


class AgentEvent(DomainModel):
    """One numbered fact from an agent. Numbers never repeat, so replay is safe."""

    seq: int = Field(ge=1)
    time: float
    type: str
    job_id: str | None = None
    attempt: int | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class RunningJob(DomainModel):
    """An attempt alive on a machine."""

    job_id: Sha256
    attempt: int


class AgentHello(DomainModel):
    """The agent's answer when a coordinator connects."""

    protocol: int
    version: str
    node: str
    hardware: Hardware
    running: tuple[RunningJob, ...] = ()
    last_seq: int = 0
    lease_left: float = 0.0
