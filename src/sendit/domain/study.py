"""The study file: what an experiment computes, independent of where it runs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .evidence import Correction
from .primitives import (
    CallableRef,
    Command,
    DomainModel,
    EnvVarName,
    FiniteFloat,
    JsonValue,
    Name,
    NonNegativeFloat,
    ParamName,
    PositiveFloat,
    RelativePath,
    Scalar,
    Seconds,
    Sha256,
    tuples,
)


class Mode(StrEnum):
    """How strict a run is."""

    PRACTICE = "practice"
    EXPLORE = "explore"
    CONFIRM = "confirm"


def _unique(values: tuple[Any, ...], what: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {what}")


class StudyHeader(DomainModel):
    """Name and Python hooks of a study."""

    name: Name
    description: str = ""
    entrypoint: CallableRef
    summarizer: CallableRef | None = None
    pin_hardware: bool = False
    fixed: bool = False
    tags: tuple[Name, ...] = ()
    follows: str | None = None

    @model_validator(mode="after")
    def _distinct_tags(self) -> Self:
        _unique(self.tags, "tag in study.tags")
        return self


def exact_image(image: str) -> bool:
    """Require a complete registry digest for environment reuse."""
    return bool(re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", image))


class Environment(DomainModel):
    """Software an experiment runs in."""

    python: str = "3.12"
    lock: RelativePath | None = None
    image: str | None = None
    baked_image: str | None = None
    env: dict[EnvVarName, str] = Field(default_factory=dict)


class CodeSpec(DomainModel):
    """Source files shipped to workers."""

    root: str = "."
    include: tuple[RelativePath, ...] = Field(min_length=1)
    allow_data: tuple[RelativePath, ...] = ()


class Practice(DomainModel):
    """Small settings used to check that the code runs."""

    seeds: tuple[int, ...] = ()
    params: dict[ParamName, JsonValue] = Field(default_factory=dict)


class Matrix(DomainModel):
    """Seeds and axes that expand into separate jobs."""

    seeds: tuple[int, ...] = Field(default=(0,), min_length=1)
    axes: dict[ParamName, tuple[Scalar, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        _unique(self.seeds, "seed in matrix.seeds")
        for name, values in self.axes.items():
            if not values:
                raise ValueError(f"axis {name!r} has no values")
            _unique(tuple((type(v).__name__, v) for v in values), f"value in axis {name!r}")
        return self


class Dataset(DomainModel):
    """A data file pinned by hash, or a sealed test set."""

    name: Name
    path: str | None = None
    sha256: Sha256 | None = None
    sealed: bool = False
    inputs: str | None = None
    labels: str | None = None
    public: bool = False

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        split = self.inputs is not None or self.labels is not None
        if split and (self.path is not None or None in (self.inputs, self.labels)):
            raise ValueError(f"dataset {self.name!r}: give either path, or both inputs and labels")
        if not split and self.path is None:
            raise ValueError(f"dataset {self.name!r} needs a path")
        if not self.sealed and not split and self.sha256 is None:
            raise ValueError(f"dataset {self.name!r} needs a sha256")
        return self

    @property
    def split(self) -> bool:
        """Whether inputs and labels are separate files."""
        return self.inputs is not None


class Resources(DomainModel):
    """What one job needs. Amounts are per machine."""

    gpus: int = Field(default=0, ge=0, le=64)
    vram_gb: PositiveFloat | None = None
    max_jobs_per_gpu: int | None = Field(default=None, ge=1, le=64)
    cpus: int = Field(default=1, ge=1)
    memory_gb: PositiveFloat | None = None
    nodes: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _shareable(self) -> Self:
        if self.vram_gb is not None and self.gpus != 1:
            raise ValueError("vram_gb shares one GPU, so it needs gpus = 1")
        if self.nodes > 1 and self.vram_gb is not None:
            raise ValueError("a job on several machines cannot share a GPU")
        if self.vram_gb is not None and self.max_jobs_per_gpu is None:
            raise ValueError(
                "vram_gb lets jobs share a GPU, so say how many may: max_jobs_per_gpu = 3. "
                "Free memory does not mean free compute. `sendit smoke` measures both"
            )
        if self.max_jobs_per_gpu is not None and self.vram_gb is None:
            raise ValueError("max_jobs_per_gpu needs vram_gb, the memory each job may use")
        return self


class OutputSpec(DomainModel):
    """A named file or folder a job must produce."""

    name: Name
    path: RelativePath


class Launcher(StrEnum):
    """How a job's processes start."""

    NONE = "none"
    TORCHRUN = "torchrun"
    JAX = "jax"


class CheckpointConfig(DomainModel):
    """Step-based, wall-clock, and preemption checkpointing policy for a stage."""

    every: Seconds | None = None
    every_steps: int | None = Field(default=None, ge=1)
    keep_last: int = Field(default=2, ge=1, le=100)
    keep_best: bool = False
    on_preempt: bool = True
    keep_after_done: bool = False
    grace_seconds: Seconds = 60


class MetricSpec(DomainModel):
    """Optional display, grouping, and health-guard metadata for one logged metric."""

    label: str | None = None
    goal: Literal["higher", "lower", "info"] = "info"
    format: str | None = None
    headline: bool = False
    group: str | None = None
    warn_above: FiniteFloat | None = None
    warn_below: FiniteFloat | None = None
    abort_above: FiniteFloat | None = None
    abort_below: FiniteFloat | None = None

    @model_validator(mode="after")
    def _check_spec(self) -> Self:
        if self.format is not None:
            try:
                format(0.5, self.format)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid metric format {self.format!r}: {exc}") from exc
        if (
            self.warn_below is not None
            and self.warn_above is not None
            and self.warn_below >= self.warn_above
        ):
            raise ValueError("warn_below must be less than warn_above")
        if (
            self.abort_below is not None
            and self.abort_above is not None
            and self.abort_below >= self.abort_above
        ):
            raise ValueError("abort_below must be less than abort_above")
        return self


class Stage(DomainModel):
    """One step of a study, run once per partition or once per study."""

    name: Name
    tasks: tuple[Name, ...] = ()
    needs: tuple[Name, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    datasets: tuple[Name, ...] = ()
    resources: Resources = Resources()
    timeout: Seconds = 3600
    checkpoint_every: Seconds | None = None
    checkpoint: CheckpointConfig | None = None
    launcher: Launcher = Field(default=Launcher.NONE, strict=False)
    share_compiled: bool = True
    compile_wait: Seconds = 300
    scope: Literal["partition", "study"] = "partition"
    params: tuple[ParamName, ...] = ()
    include: tuple[RelativePath, ...] = ()
    max_non_finite: int | None = Field(default=None, ge=1)
    stall_warn: Seconds = 300

    @model_validator(mode="after")
    def _check_names(self) -> Self:
        _unique(self.task_names, f"task in stage {self.name!r}")
        _unique(tuple(o.name for o in self.outputs), f"output in stage {self.name!r}")
        _unique(self.params, f"param in stage {self.name!r}")
        if (
            self.checkpoint_every is not None
            and self.checkpoint is not None
            and self.checkpoint.every is not None
            and self.checkpoint.every != self.checkpoint_every
        ):
            raise ValueError(
                f"stage {self.name!r}: set either checkpoint_every or checkpoint.every, not both"
            )
        for ref in self.inputs:
            if ref.count(".") != 1:
                raise ValueError(f"input {ref!r} must look like 'stage.output'")
        if self.resources.nodes > 1 and self.launcher is Launcher.NONE:
            raise ValueError(f"stage {self.name!r} uses several machines, so it needs a launcher")
        return self

    @property
    def effective_checkpoint(self) -> CheckpointConfig | None:
        """Resolved checkpoint policy combining `[stages.checkpoint]` and `checkpoint_every`."""
        if self.checkpoint is not None:
            if self.checkpoint.every is None and self.checkpoint_every is not None:
                return self.checkpoint.model_copy(update={"every": self.checkpoint_every})
            return self.checkpoint
        if self.checkpoint_every is not None:
            return CheckpointConfig(every=self.checkpoint_every)
        return None

    @property
    def task_names(self) -> tuple[str, ...]:
        """Tasks in this stage, defaulting to the stage's own name."""
        return self.tasks or (self.name,)

    @property
    def input_refs(self) -> tuple[tuple[str, str], ...]:
        """Pairs of `(stage, output)` delivered as files."""
        return tuple((ref.split(".")[0], ref.split(".")[1]) for ref in self.inputs)

    @property
    def parent_stages(self) -> tuple[str, ...]:
        """Every stage that must finish first, without repeats."""
        return tuple(dict.fromkeys((*self.needs, *(stage for stage, _ in self.input_refs))))


class Preflight(DomainModel):
    """A quick self-test run on each machine before any job."""

    command: Command
    timeout: Seconds = 180


class SecretNames(DomainModel):
    """Secrets delivered by name. Values never appear in a study file."""

    names: tuple[EnvVarName, ...] = ()


class Reference(DomainModel):
    """A published result that a baseline should reproduce."""

    value: FiniteFloat
    tolerance: NonNegativeFloat
    source: str


class Arm(DomainModel):
    """One method in a comparison."""

    name: Name
    params: dict[ParamName, JsonValue] = Field(default_factory=dict)
    reference: Reference | None = None
    published_settings: bool = False


class Claim(DomainModel):
    """A question a confirm run answers."""

    name: Name
    question: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    better: Literal["higher", "lower"]
    treatment: Name
    baselines: tuple[Name, ...] = Field(min_length=1)
    unit: Literal["seed", "item"] = "seed"
    min_effect: PositiveFloat
    test: str = "sign-flip"
    correction: Correction = Field(default=Correction.PRIMARY, strict=False)
    primary: Name | None = None

    @model_validator(mode="after")
    def _distinct_arms(self) -> Self:
        _unique((self.treatment, *self.baselines), f"arm in claim {self.name!r}")
        if self.primary is not None and self.primary not in self.baselines:
            raise ValueError(f"claim {self.name!r}: primary must be one of its baselines")
        if self.primary is not None and self.correction is not Correction.PRIMARY:
            raise ValueError(f"claim {self.name!r}: primary needs correction = 'primary'")
        return self

    @property
    def main_rival(self) -> str | None:
        """The baseline that decides the claim, if one alone does and it is known."""
        if self.correction is not Correction.PRIMARY:
            return None
        return self.baselines[0] if len(self.baselines) == 1 else self.primary


class Tuning(DomainModel):
    """How every arm is tuned, with equal effort."""

    trials_per_arm: int = Field(ge=1)
    space: dict[ParamName, tuple[Scalar, ...]] = Field(min_length=1)
    metric: str | None = None
    better: Literal["higher", "lower"] | None = None
    select: str = "best mean validation score"
    method: Literal["random", "grid"] = "random"
    seeds: tuple[int, ...] = (0,)


class Range(DomainModel):
    """Every number between two ends."""

    low: FiniteFloat
    high: FiniteFloat
    log: bool = False
    whole: bool = False

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.low >= self.high:
            raise ValueError("a range needs low < high")
        if self.log and self.low <= 0:
            raise ValueError("a log range needs low > 0")
        return self


class Search(DomainModel):
    """A run that adds trials as it learns. For equal effort across arms, use [tuning]."""

    space: dict[ParamName, tuple[Scalar, ...] | Range] = Field(min_length=1)
    method: str = "random"
    trials: int = Field(ge=1, le=10_000)
    at_once: int = Field(default=8, ge=1, le=1000)
    metric: str | None = None
    better: Literal["higher", "lower"] | None = None
    seeds: tuple[int, ...] = Field(default=(0,), min_length=1)
    seed: int = 0
    patience: int | None = Field(default=None, ge=1)
    stop_early: bool = False
    watch: str | None = None
    watch_better: Literal["higher", "lower"] | None = None

    @model_validator(mode="after")
    def _watchable(self) -> Self:
        if self.stop_early and self.watch is None:
            raise ValueError(
                "stop_early needs watch, the name of a metric that jobs log while they run"
            )
        return self


class Confirm(DomainModel):
    """Size and failure rule of the confirm run."""

    seeds: int = Field(ge=2, le=1000)
    failure_value: FiniteFloat | None = None
    repeat_jobs: int = Field(default=0, ge=0)
    seed_list: tuple[int, ...] = ()

    @model_validator(mode="after")
    def _seed_list_matches(self) -> Self:
        if self.seed_list and len(set(self.seed_list)) != self.seeds:
            raise ValueError("confirm.seed_list must hold exactly confirm.seeds distinct seeds")
        return self


class Fairness(DomainModel):
    """What is supposed to differ between arms."""

    varies: tuple[ParamName, ...] = ()
    explanations: dict[str, str] = Field(default_factory=dict)


class Evaluator(DomainModel):
    """The one scoring function every arm shares."""

    entrypoint: CallableRef
    stage: Name | None = None
    output: Name = "predictions"
    validate_on: Name | None = None
    test_on: Name | None = None
    include: tuple[RelativePath, ...] = ()
    timeout: Seconds = 1800


class AuditSpec(DomainModel):
    """An independent recomputation of the main metric."""

    entrypoint: CallableRef
    include: tuple[RelativePath, ...] = ()
    lock: RelativePath | None = None
    python: str | None = None
    forbidden_modules: tuple[str, ...] = ("jax", "torch")
    timeout: Seconds = 1800
    tolerance: NonNegativeFloat = 1e-9


class Controls(DomainModel):
    """Extra facts needed by the automatic code checks."""

    chance: FiniteFloat | None = None
    chance_tolerance: NonNegativeFloat = 0.05
    known_good: Name | None = None
    trivial: Name | None = None
    seeds: int = Field(default=6, ge=2)


class AnchorSpec(DomainModel):
    """An outside service that timestamps the frozen plan."""

    kind: str
    options: dict[str, str] = Field(default_factory=dict)


class StudyDocument(DomainModel):
    """A complete, cross-checked study file."""

    study: StudyHeader
    environment: Environment = Environment()
    code: CodeSpec | None = None
    params: dict[ParamName, JsonValue] = Field(default_factory=dict)
    practice: Practice = Practice()
    smoke: Practice | None = None
    matrix: Matrix = Matrix()
    datasets: tuple[Dataset, ...] = ()
    stages: tuple[Stage, ...] = Field(min_length=1)
    preflight: Preflight | None = None
    secrets: SecretNames = SecretNames()
    arms: tuple[Arm, ...] = ()
    claims: tuple[Claim, ...] = ()
    tuning: Tuning | None = None
    search: Search | None = None
    confirm: Confirm | None = None
    fairness: Fairness = Fairness()
    evaluator: Evaluator | None = None
    audit: AuditSpec | None = None
    controls: Controls = Controls()
    anchor: AnchorSpec | None = None
    metrics: dict[str, MetricSpec] = Field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> StudyDocument:
        """Parse plain TOML or JSON data."""
        return cls.model_validate(tuples(raw))

    def stage(self, name: str) -> Stage:
        """Return a stage by name."""
        return next(stage for stage in self.stages if stage.name == name)

    def dataset(self, name: str) -> Dataset:
        """Return a dataset by name."""
        return next(data for data in self.datasets if data.name == name)

    @property
    def confirm_by_hand(self) -> bool:
        """Whether somebody chose the confirm seeds."""
        return self.confirm is not None and bool(self.confirm.seed_list)

    @property
    def evaluated_stage(self) -> str | None:
        """Stage whose predictions the evaluator scores."""
        if self.evaluator is None:
            return None
        if self.evaluator.stage is not None:
            return self.evaluator.stage
        producers = [
            stage.name
            for stage in self.stages
            if any(out.name == self.evaluator.output for out in stage.outputs)
        ]
        return producers[0] if len(producers) == 1 else None

    @model_validator(mode="after")
    def _check_graph(self) -> Self:
        stages = {stage.name: stage for stage in self.stages}
        _unique(tuple(stage.name for stage in self.stages), "stage name")
        _unique(tuple(task for s in self.stages for task in s.task_names), "task name")
        _unique(tuple(data.name for data in self.datasets), "dataset name")
        known_data = {data.name for data in self.datasets}
        for stage in self.stages:
            for parent in stage.parent_stages:
                if parent not in stages:
                    raise ValueError(f"stage {stage.name!r} needs unknown stage {parent!r}")
                if stages[parent].scope == "study" and stage.scope == "partition":
                    raise ValueError(f"stage {stage.name!r} cannot follow study-wide {parent!r}")
            for parent, output in stage.input_refs:
                if output not in {item.name for item in stages[parent].outputs}:
                    raise ValueError(f"stage {parent!r} has no output {output!r}")
            if missing := set(stage.datasets) - known_data:
                raise ValueError(f"stage {stage.name!r} lists unknown data {sorted(missing)}")
            if stage.include and self.code is None:
                raise ValueError(f"stage {stage.name!r} narrows code, but [code] is missing")
        try:
            TopologicalSorter({s.name: s.parent_stages for s in self.stages}).prepare()
        except CycleError as exc:
            raise ValueError("stages form a cycle") from exc
        return self

    @model_validator(mode="after")
    def _check_rigor(self) -> Self:
        arms = {arm.name for arm in self.arms}
        _unique(tuple(arm.name for arm in self.arms), "arm name")
        _unique(tuple(claim.name for claim in self.claims), "claim name")
        if self.arms and "arm" in self.matrix.axes:
            raise ValueError("use either [[arms]] or an axis called 'arm', not both")
        known = arms or {str(value) for value in self.matrix.axes.get("arm", ())}
        for claim in self.claims:
            if missing := {claim.treatment, *claim.baselines} - known:
                raise ValueError(f"claim {claim.name!r} names unknown arms {sorted(missing)}")
        if self.tuning is not None and not known:
            raise ValueError("[tuning] needs [[arms]]")
        for name, table in (("score", self.evaluator), ("audit", self.audit)):
            if table is not None and any(stage.name == name for stage in self.stages):
                raise ValueError(f"sendit adds its own stage called {name!r}. Rename yours")
        if self.evaluator is not None:
            if self.evaluated_stage is None:
                raise ValueError("set evaluator.stage to the stage that writes predictions")
            for name in (self.evaluator.validate_on, self.evaluator.test_on):
                if name is not None and name not in {data.name for data in self.datasets}:
                    raise ValueError(f"evaluator uses unknown dataset {name!r}")
            produced = {out.name for out in self.stage(self.evaluated_stage).outputs}
            if self.evaluator.output not in produced:
                raise ValueError(
                    f"stage {self.evaluated_stage!r} must output {self.evaluator.output!r}"
                )
        return self
