"""Expanding a study into concrete jobs."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..domain.jobs import DataPart, DataRef, Job, JobKind, ParentRef, Plan, Software
from ..domain.study import Dataset, Mode, Stage, StudyDocument
from .bundling import collect_sources, environment_digest, file_sha256, source_digest

EVAL_ALIAS = "eval"
LABELS_ALIAS = "labels"
SCORE_STAGE = "score"
AUDIT_STAGE = "audit"


class SealedDataError(PermissionError):
    """A job outside a confirm run asked for sealed data."""


@dataclass(frozen=True)
class DataPieces:
    """Hashes and sizes of a dataset's files."""

    whole: tuple[str, int] | None = None
    inputs: tuple[str, int] | None = None
    labels: tuple[str, int] | None = None
    sealed: bool = False

    def piece(self, part: DataPart) -> tuple[str, int]:
        """Return `(sha256, size)` of one part."""
        found = {
            DataPart.WHOLE: self.whole,
            DataPart.INPUTS: self.inputs,
            DataPart.LABELS: self.labels,
        }[part]
        if found is None:
            raise ValueError(f"dataset has no separate {part.value}")
        return found


@dataclass(frozen=True)
class Facts:
    """Everything about local files that the compiler needs."""

    software: Mapping[str, Software]
    data: Mapping[str, DataPieces] = field(default_factory=dict)


@dataclass(frozen=True)
class Selection:
    """Which part of the study to expand."""

    mode: Mode = Mode.EXPLORE
    seeds: tuple[int, ...] | None = None
    arms: tuple[str, ...] | None = None
    arm_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    stages: tuple[str, ...] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Partition:
    seed: int
    axes: Mapping[str, Any]
    params: Mapping[str, Any]
    arm: str | None

    @property
    def prefix(self) -> str:
        parts = [f"seed-{self.seed}", *(f"{k}-{v}" for k, v in self.axes.items())]
        return "-".join(parts)


def gather_facts(
    document: StudyDocument,
    project_root: Path,
    sealed: Mapping[str, DataPieces] | None = None,
) -> Facts:
    """Hash the study's code, environment and data.

    Raises:
        ValueError: If a dataset does not match its declared hash.
        FileNotFoundError: If a file is missing.
    """
    env_digest = environment_digest(document.environment, project_root)
    env = dict(document.environment.env)

    def software(include: Sequence[str]) -> Software:
        if document.code is None:
            return Software(code="0" * 64, environment=env_digest, env=env)
        root = project_root / document.code.root
        files = collect_sources(root, include, document.code.allow_data)
        return Software(code=source_digest(files), environment=env_digest, env=env)

    everything = document.code.include if document.code else ()
    found = {stage.name: software(stage.include or everything) for stage in document.stages}
    if document.evaluator is not None:
        found[SCORE_STAGE] = software(document.evaluator.include or everything)
    if document.audit is not None:
        found[AUDIT_STAGE] = software(document.audit.include or everything)
    data: dict[str, DataPieces] = {}
    for dataset in document.datasets:
        if dataset.sealed:
            if sealed and dataset.name in sealed:
                data[dataset.name] = sealed[dataset.name]
            continue
        data[dataset.name] = _hash_dataset(dataset, project_root)
    return Facts(software=found, data=data)


def _hash_dataset(dataset: Dataset, project_root: Path) -> DataPieces:
    def piece(text: str) -> tuple[str, int]:
        path = project_root / text
        if not path.is_file():
            raise FileNotFoundError(f"dataset {dataset.name!r}: {path} does not exist")
        return file_sha256(path), path.stat().st_size

    if dataset.split:
        return DataPieces(inputs=piece(dataset.inputs or ""), labels=piece(dataset.labels or ""))
    found = piece(dataset.path or "")
    if found[0] != dataset.sha256:
        raise ValueError(
            f"dataset {dataset.name!r} does not match its hash: "
            f"expected {dataset.sha256}, found {found[0]}"
        )
    return DataPieces(whole=found)


def dataset_paths(document: StudyDocument, project_root: Path) -> dict[str, Path]:
    """Map each unsealed data file's hash to its local path."""
    paths: dict[str, Path] = {}
    for dataset in document.datasets:
        if dataset.sealed:
            continue
        for text in (dataset.path, dataset.inputs, dataset.labels):
            if text is not None:
                path = project_root / text
                paths[file_sha256(path)] = path
    return paths


class Compiler:
    """Builds jobs for one study."""

    def __init__(self, document: StudyDocument, facts: Facts) -> None:
        """Remember the study and the hashes of its files."""
        self._doc = document
        self._facts = facts

    def plan(self, selection: Selection) -> Plan:
        """Expand every stage for the chosen seeds, axes and arms."""
        return Plan(jobs=tuple(self.jobs(selection)), fixed=self._doc.study.fixed)

    def jobs(self, selection: Selection) -> list[Job]:
        """Return jobs in an order that puts parents first."""
        partitions = self._partitions(selection)
        made: dict[tuple[str, int | None], list[Job]] = {}
        order: list[Job] = []
        for stage in self._ordered_stages(selection):
            if stage.scope == "study":
                parents = [
                    job
                    for name in stage.parent_stages
                    for index in (*range(len(partitions)), None)
                    for job in made.get((name, index), [])
                ]
                stage_jobs = self._stage_jobs(
                    stage, self._whole_study(selection), parents, selection
                )
                made[(stage.name, None)] = stage_jobs
                order.extend(stage_jobs)
            else:
                self._expand_partitioned_stage(stage, partitions, made, selection, order)
        if self._doc.evaluator is not None and self._scoring_data(selection.mode) is not None:
            evaluated = self._doc.evaluated_stage or ""
            for index, partition in enumerate(partitions):
                for source in made.get((evaluated, index), []):
                    order.append(self._score_job(source, partition, selection.mode))
        return order

    def _expand_partitioned_stage(
        self,
        stage: Stage,
        partitions: Sequence[_Partition],
        made: dict[tuple[str, int | None], list[Job]],
        selection: Selection,
        order: list[Job],
    ) -> None:
        """Expand one partitioned stage across all partitions, deduplicating shared jobs."""
        seen_by_id: dict[str, Job] = {}
        seen_keys: set[str] = set()
        varying = self._varying_stage_params(stage, partitions) if stage.params else ()
        for index, partition in enumerate(partitions):
            parents = [job for name in stage.parent_stages for job in made.get((name, index), [])]
            stage_jobs = self._stage_jobs(
                stage, partition, parents, selection, varying_params=varying
            )
            made[(stage.name, index)] = self._dedupe_stage_jobs(
                stage_jobs, seen_by_id, seen_keys, order
            )

    @staticmethod
    def _dedupe_stage_jobs(
        jobs: Sequence[Job],
        seen_by_id: dict[str, Job],
        seen_keys: set[str],
        order: list[Job],
    ) -> list[Job]:
        """Deduplicate stage jobs by ID and disambiguate colliding keys."""
        resolved: list[Job] = []
        for job in jobs:
            if existing := seen_by_id.get(job.id):
                resolved.append(existing)
                continue
            if job.key in seen_keys:
                job = job.model_copy(update={"key": f"{job.key[:111]}-{job.id[:8]}"})
            seen_by_id[job.id] = job
            seen_keys.add(job.key)
            resolved.append(job)
            order.append(job)
        return resolved

    def _ordered_stages(self, selection: Selection) -> list[Stage]:
        wanted = selection.stages
        pending = [s for s in self._doc.stages if wanted is None or s.name in wanted]
        done: set[str] = set()
        result: list[Stage] = []
        while pending:
            ready = [
                stage
                for stage in pending
                if all(
                    parent in done or (wanted is not None and parent not in wanted)
                    for parent in stage.parent_stages
                )
            ]
            for stage in ready:
                result.append(stage)
                done.add(stage.name)
                pending.remove(stage)
        return result

    def _base_params(self, mode: Mode) -> dict[str, Any]:
        params = dict(self._doc.params)
        if mode is Mode.PRACTICE:
            params.update(self._doc.practice.params)
        return params

    def _whole_study(self, selection: Selection) -> _Partition:
        return _Partition(seed=0, axes={}, params=self._base_params(selection.mode), arm=None)

    @staticmethod
    def _build_partition(
        seed: int,
        arm: str | None,
        arm_params: Mapping[str, Any],
        base: Mapping[str, Any],
        axis_names: Sequence[str],
        values: tuple[Any, ...],
    ) -> _Partition:
        """Build one concrete seed, arm and matrix-axis partition."""
        axes = dict(zip(axis_names, values, strict=True))
        params = {**base, **arm_params}
        params.update({k: v for k, v in axes.items() if k in base or k in arm_params})
        label = arm if arm is not None else axes.get("arm")
        if arm is not None:
            axes = {"arm": arm, **axes}
        return _Partition(seed, axes, params, None if label is None else str(label))

    def _partitions(self, selection: Selection) -> list[_Partition]:
        doc = self._doc
        seeds = selection.seeds
        if seeds is None:
            practice = selection.mode is Mode.PRACTICE
            seeds = (doc.practice.seeds or doc.matrix.seeds[:1]) if practice else doc.matrix.seeds
        base = {**self._base_params(selection.mode), **selection.params}
        arms: list[tuple[str | None, Mapping[str, Any]]] = [(None, {})]
        if doc.arms:
            arms = [
                (arm.name, {**arm.params, **selection.arm_params.get(arm.name, {})})
                for arm in doc.arms
                if selection.arms is None or arm.name in selection.arms
            ]
        names = list(doc.matrix.axes)
        axis_combos = list(itertools.product(*(doc.matrix.axes[name] for name in names)))
        return [
            self._build_partition(seed, arm, arm_params, base, names, values)
            for seed in seeds
            for arm, arm_params in arms
            for values in axis_combos
        ]

    @staticmethod
    def _varying_stage_params(stage: Stage, partitions: Sequence[_Partition]) -> tuple[str, ...]:
        """Return scoped param names whose values differ across partitions, for readable keys."""
        varying: list[str] = []
        for name in stage.params:
            values = {repr(p.params.get(name)) for p in partitions if name in p.params}
            if len(values) > 1:
                varying.append(name)
        return tuple(varying)

    @staticmethod
    def _parent_links(stage: Stage, parents: Iterable[Job]) -> tuple[ParentRef, ...]:
        """Link parent jobs to the stage outputs they supply."""
        wanted: dict[str, list[str]] = {}
        for source, output in stage.input_refs:
            wanted.setdefault(source, []).append(output)
        return tuple(
            ParentRef(
                job_id=job.id,
                key=job.key,
                task=job.task,
                outputs=tuple(sorted(wanted.get(job.stage, []))),
            )
            for job in parents
        )

    @staticmethod
    def _stage_scope_bindings(
        stage: Stage,
        partition: _Partition,
        varying_params: tuple[str, ...],
    ) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
        """Resolve key prefix, axes, params and arm for a stage's scope."""
        if stage.scope == "study":
            return "study", dict(partition.axes), dict(partition.params), partition.arm
        if stage.params:
            job_params = {k: partition.params[k] for k in stage.params if k in partition.params}
            parts = [
                f"seed-{partition.seed}",
                *(f"{k}-{job_params[k]}" for k in varying_params if k in job_params),
            ]
            return "-".join(parts), {}, job_params, None
        return partition.prefix, dict(partition.axes), dict(partition.params), partition.arm

    def _stage_jobs(
        self,
        stage: Stage,
        partition: _Partition,
        parents: Iterable[Job],
        selection: Selection,
        *,
        varying_params: tuple[str, ...] = (),
    ) -> list[Job]:
        links = self._parent_links(stage, parents)
        data = [self._data(name, DataPart.WHOLE, name, selection.mode) for name in stage.datasets]
        scoring = self._scoring_data(selection.mode)
        if stage.name == self._doc.evaluated_stage and scoring is not None:
            dataset = self._doc.dataset(scoring)
            part = DataPart.INPUTS if dataset.split else DataPart.WHOLE
            data.append(self._data(scoring, part, EVAL_ALIAS, selection.mode))
        where, job_axes, job_params, job_arm = self._stage_scope_bindings(
            stage, partition, varying_params
        )
        return [
            Job.create(
                key=f"{where}-{task}",
                stage=stage.name,
                task=task,
                entrypoint=self._doc.study.entrypoint,
                seed=partition.seed,
                axes=job_axes,
                params=job_params,
                arm=job_arm,
                parents=links,
                datasets=tuple(data),
                outputs=stage.outputs,
                software=self._facts.software[stage.name],
                resources=stage.resources,
                timeout=stage.timeout,
                checkpoint_every=stage.checkpoint_every,
                launcher=stage.launcher,
            )
            for task in stage.task_names
        ]

    def _scoring_data(self, mode: Mode) -> str | None:
        evaluator = self._doc.evaluator
        if evaluator is None:
            return None
        return evaluator.test_on if mode is Mode.CONFIRM else evaluator.validate_on

    def _data(self, name: str, part: DataPart, alias: str, mode: Mode) -> DataRef:
        dataset = self._doc.dataset(name)
        if dataset.sealed and mode is not Mode.CONFIRM:
            raise SealedDataError(
                f"dataset {name!r} is sealed, so only a confirm run may open it. "
                f"This is {mode.value} mode"
            )
        pieces = self._facts.data.get(name)
        if pieces is None:
            raise SealedDataError(f"dataset {name!r} is not sealed yet. Run: sendit data seal")
        if dataset.split and part is DataPart.WHOLE:
            part = DataPart.INPUTS
        sha256, size = pieces.piece(part)
        return DataRef(
            name=name, alias=alias, sha256=sha256, size=size, part=part, sealed=dataset.sealed
        )

    def _score_job(self, source: Job, partition: _Partition, mode: Mode) -> Job:
        evaluator = self._doc.evaluator
        name = self._scoring_data(mode)
        if evaluator is None or name is None:
            raise ValueError("this study has no evaluator")
        part = DataPart.LABELS if self._doc.dataset(name).split else DataPart.WHOLE
        return Job.create(
            key=f"{partition.prefix}-{source.task}-{SCORE_STAGE}",
            kind=JobKind.SCORE,
            stage=SCORE_STAGE,
            task=f"{source.task}-{SCORE_STAGE}",
            entrypoint=evaluator.entrypoint,
            seed=partition.seed,
            axes=dict(partition.axes),
            params={},
            arm=partition.arm,
            parents=(
                ParentRef(
                    job_id=source.id,
                    key=source.key,
                    task=source.task,
                    outputs=(evaluator.output,),
                ),
            ),
            datasets=(self._data(name, part, LABELS_ALIAS, mode),),
            software=self._facts.software[SCORE_STAGE],
            timeout=evaluator.timeout,
        )


def repeat_job(job: Job, replicate: int = 1) -> Job:
    """Copy a job so that the same work runs again under a new ID."""
    fields = {name: getattr(job, name) for name in type(job).model_fields}
    fields.pop("id")
    fields.update(key=f"{job.key[:90]}-again{replicate}", kind=JobKind.REPEAT, replicate=replicate)
    return Job.create(**fields)


def pin_hardware(jobs: Iterable[Job], gpu_model: str) -> list[Job]:
    """Make the GPU model part of every job's identity, keeping links between jobs."""
    renamed: dict[str, Job] = {}
    result: list[Job] = []
    for job in jobs:
        fields = {name: getattr(job, name) for name in type(job).model_fields}
        fields.pop("id")
        fields["hardware"] = gpu_model
        fields["parents"] = tuple(
            parent.model_copy(update={"job_id": renamed[parent.job_id].id})
            for parent in job.parents
        )
        new = Job.create(**fields)
        renamed[job.id] = new
        result.append(new)
    return result


__all__ = [
    "AUDIT_STAGE",
    "Compiler",
    "DataPieces",
    "Facts",
    "SealedDataError",
    "Selection",
    "dataset_paths",
    "gather_facts",
    "pin_hardware",
    "repeat_job",
]
