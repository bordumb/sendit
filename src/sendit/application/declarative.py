"""Declarative TOML study compiler and Python SDK study loader."""

from __future__ import annotations

import importlib
import itertools
import json
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..domain import (
    ArtifactRef,
    CodeArchiveSpec,
    CommandVector,
    CompletedOutcome,
    DomainModel,
    EnvMap,
    ExecutionPlan,
    Job,
    JobKey,
    PinnedDataset,
    PreflightGate,
    RelativePosixPath,
    RemotePosixPath,
    Sha256,
    SidecarOutput,
    WorkspaceManifest,
    compute_sha256,
    normalize_toml_collections,
)
from ..ports import EmitCallback, StudyPort, WorkerHandler
from .auditor import AuditSpec
from .bundling import source_tree_revision

__all__ = [
    "DeclarativeMatrixSpec",
    "DeclarativeStudy",
    "DeclarativeStudyDocument",
    "DeclarativeStudyHeader",
    "DeclarativeTaskPayload",
    "DeclarativeWaveSpec",
    "DeclarativeWorkspaceSpec",
    "execute_declarative_task",
    "load_study_from_toml",
]


def _import_symbol(dotted: str) -> Any:
    module_name, sep, attr_name = dotted.partition(":")
    if not sep or not module_name or not attr_name:
        raise ValueError(f"target {dotted!r} must follow 'package.module:symbol' syntax")
    module = importlib.import_module(module_name)
    if not hasattr(module, attr_name):
        raise AttributeError(f"module {module_name!r} has no attribute {attr_name!r}")
    return getattr(module, attr_name)


class _LooseConfigModel(BaseModel):
    """Frozen configuration schema permitting nested arbitrary JSON parameter dictionaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DeclarativeStudyHeader(DomainModel):
    """Metadata and Python callable hooks for a declarative TOML study."""

    name: JobKey
    description: str = ""
    entrypoint: str = Field(min_length=3)
    summarizer: str | None = None
    python_bin: str = Field(default="python3", min_length=1)

    @model_validator(mode="after")
    def _check_callable_syntax(self) -> Self:
        for ref in (self.entrypoint, self.summarizer):
            if ref is not None and ":" not in ref:
                raise ValueError(f"callable reference {ref!r} must use 'module:function' syntax")
        return self


class DeclarativeWorkspaceSpec(_LooseConfigModel):
    """Declarative staging section inside `study.toml`."""

    code_root: str | None = None
    include: tuple[RelativePosixPath, ...] = ()
    remote_extract_dir: RemotePosixPath = "/tmp/sendit_src"
    datasets: tuple[PinnedDataset, ...] = ()
    bootstrap_commands: tuple[CommandVector, ...] = ()
    preflight: PreflightGate | None = None
    env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_code_fields(self) -> Self:
        if bool(self.code_root) != bool(self.include):
            raise ValueError("workspace.code_root and workspace.include must be set together")
        return self

    def to_manifest(self) -> WorkspaceManifest:
        """Compile workspace configuration into an immutable `WorkspaceManifest`.

        Returns:
            Validated `WorkspaceManifest` adding `PYTHONPATH` when code staging is enabled.
        """
        code_spec: CodeArchiveSpec | None = None
        env_dict = dict(self.env)
        if self.code_root and self.include:
            code_spec = CodeArchiveSpec(
                root_dir=self.code_root,
                include_paths=self.include,
                remote_extract_dir=self.remote_extract_dir,
            )
            env_dict.setdefault("PYTHONPATH", self.remote_extract_dir)
        return WorkspaceManifest(
            code=code_spec,
            datasets=self.datasets,
            bootstrap_commands=self.bootstrap_commands,
            preflight=self.preflight,
            env=EnvMap.from_pairs(env_dict),
        )


class DeclarativeMatrixSpec(DomainModel):
    """Sweep dimensions expanding seeds and named categorical axes into work partitions."""

    seeds: tuple[int, ...] = Field(min_length=1)
    practice_seeds: tuple[int, ...] = ()
    axes: tuple[tuple[JobKey, tuple[JobKey, ...]], ...] = ()

    @model_validator(mode="after")
    def _validate_distinct_values(self) -> Self:
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("matrix.seeds must contain distinct integers")
        if len(set(self.practice_seeds)) != len(self.practice_seeds):
            raise ValueError("matrix.practice_seeds must contain distinct integers")
        axis_names = [name for name, _ in self.axes]
        if len(set(axis_names)) != len(axis_names):
            raise ValueError("duplicate axis name in matrix.axes")
        for axis_name, values in self.axes:
            if not values or len(set(values)) != len(values):
                raise ValueError(f"axis {axis_name!r} must have non-empty distinct values")
        return self


class DeclarativeWaveSpec(DomainModel):
    """One parallel stage wave within each matrix partition (e.g., Phase-1 or Phase-2)."""

    name: JobKey
    stages: tuple[JobKey, ...] = Field(min_length=1)
    sidecars: tuple[SidecarOutput, ...] = ()

    @model_validator(mode="after")
    def _distinct_stages(self) -> Self:
        if len(set(self.stages)) != len(self.stages):
            raise ValueError(f"duplicate stage name in wave {self.name!r}")
        return self


class DeclarativeStudyDocument(_LooseConfigModel):
    """Complete parsed representation of a declarative `study.toml` file."""

    study: DeclarativeStudyHeader
    params: dict[str, Any] = Field(default_factory=dict)
    practice_overrides: dict[str, Any] = Field(default_factory=dict)
    workspace: DeclarativeWorkspaceSpec = Field(default_factory=DeclarativeWorkspaceSpec)
    matrix: DeclarativeMatrixSpec
    waves: tuple[DeclarativeWaveSpec, ...] = ()
    audit: AuditSpec | None = None

    @model_validator(mode="after")
    def _validate_cross_wave_uniqueness(self) -> Self:
        wave_names = [w.name for w in self.waves]
        if len(set(wave_names)) != len(wave_names):
            raise ValueError("duplicate wave name in waves")
        all_stages = [st for w in self.waves for st in w.stages]
        if len(set(all_stages)) != len(all_stages):
            raise ValueError("stage names must be distinct across all waves")
        return self


class DeclarativeTaskPayload(_LooseConfigModel):
    """Self-describing JSON payload delivered to the universal declarative worker."""

    study_name: str
    job_key: str
    seed: int
    axes: dict[str, str]
    wave: str | None
    stage: str | None
    params: dict[str, Any]
    dataset_bindings: dict[str, tuple[str, str]]


def execute_declarative_task(
    entrypoint_fn: Callable[[dict[str, Any]], dict[str, Any]],
    payload_bytes: bytes,
    upstream_inputs: Mapping[str, bytes],
    scratch_dir: str | None,
    emit: EmitCallback,
) -> bytes:
    """Execute one declarative study task using a plain dictionary context contract.

    Resolves dataset paths automatically to their remote staged path if present on the
    worker filesystem, falling back to the local workspace path during local prototyping.

    Args:
        entrypoint_fn: User scientific callable accepting a single `ctx` dictionary.
        payload_bytes: Serialized `DeclarativeTaskPayload` JSON bytes.
        upstream_inputs: Mapping from upstream producer job key to committed JSON bytes.
        scratch_dir: Isolated per-job scratch directory for checkpoints and sidecars.
        emit: Live progress callback accepting bytes.

    Returns:
        UTF-8 JSON bytes (`allow_nan=False`) encoding the returned record dictionary.
    """
    task = DeclarativeTaskPayload.model_validate_json(payload_bytes)
    resolved_datasets: dict[str, str] = {}
    for name, (local_path, remote_path) in task.dataset_bindings.items():
        remote_candidate = Path(remote_path)
        resolved_datasets[name] = str(remote_candidate) if remote_candidate.exists() else local_path

    decoded_inputs = {
        producer: json.loads(raw.decode("utf-8")) for producer, raw in upstream_inputs.items()
    }

    def report_progress(message: str | Mapping[str, Any]) -> None:
        if isinstance(message, str):
            emit(message.encode("utf-8"))
        else:
            emit(json.dumps(dict(message), allow_nan=False).encode("utf-8"))

    context: dict[str, Any] = {
        "study": task.study_name,
        "job_key": task.job_key,
        "seed": task.seed,
        "axes": dict(task.axes),
        "wave": task.wave,
        "stage": task.stage,
        "params": dict(task.params),
        "datasets": resolved_datasets,
        "inputs": decoded_inputs,
        "scratch_dir": Path(scratch_dir) if scratch_dir else None,
        "progress": report_progress,
    }
    record = entrypoint_fn(context)
    if not isinstance(record, Mapping):
        raise TypeError(
            f"declarative entrypoint must return a JSON-serializable mapping, got {type(record).__name__}"
        )
    enriched = {
        "job_key": task.job_key,
        "seed": task.seed,
        **({"stage": task.stage} if task.stage is not None else {}),
        **dict(record),
    }
    return (json.dumps(enriched, allow_nan=False) + "\n").encode("utf-8")


class DeclarativeStudy:
    """`StudyPort` adapter compiling a declarative `study.toml` into an `ExecutionPlan`."""

    def __init__(self, document: DeclarativeStudyDocument, *, project_root: Path) -> None:
        """Initialize `DeclarativeStudy` from a parsed document and project root.

        Args:
            document: Validated `DeclarativeStudyDocument`.
            project_root: Root directory containing `study.toml` or source tree.
        """
        self._doc = document
        self._project_root = project_root.resolve()

    @property
    def document(self) -> DeclarativeStudyDocument:
        """Return underlying validated declarative study document."""
        return self._doc

    @property
    def name(self) -> str:
        """Return study identifier."""
        return self._doc.study.name

    @property
    def worker_command(self) -> CommandVector:
        """Return universal worker bridge command pinned to the trusted entrypoint."""
        return (
            self._doc.study.python_bin,
            "-m",
            "sendit.worker",
            self._doc.study.entrypoint,
        )

    @property
    def local_handler(self) -> WorkerHandler | None:
        """Return None so local runs use isolated subprocesses with clean environment hygiene."""
        return None

    def parse_settings(self, raw: Mapping[str, Any]) -> DeclarativeStudyDocument:
        """Return the already-parsed immutable study document.

        Args:
            raw: Unused raw mapping (parsed at document load time).

        Returns:
            Immutable `DeclarativeStudyDocument`.
        """
        _ = raw
        return self._doc

    def build_workspace(
        self,
        settings: DeclarativeStudyDocument,
        project_root: Path,
        *,
        practice: bool = False,
    ) -> WorkspaceManifest:
        """Compile workspace manifest from `[workspace]` configuration.

        Args:
            settings: Validated study document.
            project_root: Project root directory.
            practice: Whether running in practice mode.

        Returns:
            Validated `WorkspaceManifest`.
        """
        _ = (project_root, practice)
        return settings.workspace.to_manifest()

    def _compute_revision(self, settings: DeclarativeStudyDocument) -> Sha256:
        ws = settings.workspace
        code_digest = "no-staged-code"
        if ws.code_root and ws.include:
            code_root_path = (self._project_root / ws.code_root).resolve()
            if code_root_path.exists():
                code_digest = source_tree_revision(code_root_path, ws.include)
        envelope = json.dumps(
            {
                "study": settings.study.model_dump(mode="json"),
                "code_digest": code_digest,
                "waves": [w.model_dump(mode="json") for w in settings.waves],
            },
            sort_keys=True,
        ).encode("utf-8")
        return compute_sha256(envelope)

    def _expand_partitions(
        self, matrix: DeclarativeMatrixSpec, *, practice: bool
    ) -> list[tuple[str, int, dict[str, str]]]:
        seeds = (matrix.practice_seeds or (matrix.seeds[0],)) if practice else matrix.seeds
        if not matrix.axes:
            return [(f"seed-{seed}", seed, {}) for seed in seeds]

        axis_names = [name for name, _ in matrix.axes]
        axis_values = [vals for _, vals in matrix.axes]
        partitions: list[tuple[str, int, dict[str, str]]] = []
        for seed in seeds:
            for combo in itertools.product(*axis_values):
                axis_map = dict(zip(axis_names, combo, strict=True))
                suffix = "-".join(f"{k}-{v}" for k, v in axis_map.items())
                partitions.append((f"seed-{seed}-{suffix}", seed, axis_map))
        return partitions

    def build_plan(
        self,
        settings: DeclarativeStudyDocument,
        *,
        practice: bool = False,
    ) -> ExecutionPlan:
        """Compile matrix sweeps and multi-wave stages into a cycle-checked `ExecutionPlan`.

        Args:
            settings: Validated study document.
            practice: When True, clamps seeds and applies `[practice_overrides]`.

        Returns:
            Immutable `ExecutionPlan`.
        """
        revision = self._compute_revision(settings)
        active_params = dict(settings.params)
        if practice:
            active_params.update(settings.practice_overrides)

        dataset_bindings = {
            ds.name: (
                str((self._project_root / ds.local_path).resolve())
                if not Path(ds.local_path).is_absolute()
                else ds.local_path,
                ds.remote_path,
            )
            for ds in settings.workspace.datasets
        }
        output_format = f"{settings.study.name}.v1"
        partitions = self._expand_partitions(settings.matrix, practice=practice)
        jobs: list[Job] = []

        for prefix, seed, axis_map in partitions:
            if not settings.waves:
                payload = DeclarativeTaskPayload(
                    study_name=settings.study.name,
                    job_key=prefix,
                    seed=seed,
                    axes=axis_map,
                    wave=None,
                    stage=None,
                    params=active_params,
                    dataset_bindings=dataset_bindings,
                )
                jobs.append(
                    Job(
                        key=prefix,
                        payload=payload.model_dump_json().encode("utf-8"),
                        output=output_format,
                    )
                )
                continue

            prev_wave_jobs: list[Job] = []
            for wave in settings.waves:
                current_wave_jobs: list[Job] = []
                upstream_refs = tuple(
                    ArtifactRef(producer=p.key, format=p.output) for p in prev_wave_jobs
                )
                for stage in wave.stages:
                    job_key = f"{prefix}-{stage}"
                    payload = DeclarativeTaskPayload(
                        study_name=settings.study.name,
                        job_key=job_key,
                        seed=seed,
                        axes=axis_map,
                        wave=wave.name,
                        stage=stage,
                        params=active_params,
                        dataset_bindings=dataset_bindings,
                    )
                    current_wave_jobs.append(
                        Job(
                            key=job_key,
                            payload=payload.model_dump_json().encode("utf-8"),
                            output=output_format,
                            inputs=upstream_refs,
                            sidecars=wave.sidecars,
                        )
                    )
                jobs.extend(current_wave_jobs)
                prev_wave_jobs = current_wave_jobs

        return ExecutionPlan(revision=revision, jobs=tuple(jobs))

    def validate_job_output(
        self,
        job: Job,
        data: bytes,
        settings: DeclarativeStudyDocument,
    ) -> None:
        """Verify that worker output is valid UTF-8 JSON matching `job.key`.

        Args:
            job: Executed job specification.
            data: Raw bytes returned by the worker.
            settings: Study document.
        """
        _ = settings
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"worker output for {job.key} must be a JSON object")
        if parsed.get("job_key") != job.key:
            raise ValueError(
                f"worker job_key mismatch: expected {job.key!r}, got {parsed.get('job_key')!r}"
            )

    def summarize(
        self,
        completed: Mapping[str, CompletedOutcome],
        store_root: Path,
        settings: DeclarativeStudyDocument,
    ) -> tuple[dict[str, Any], str]:
        """Aggregate terminal wave or root job outputs into `summary.json` and `results.md`.

        Args:
            completed: Mapping of all completed job outcomes.
            store_root: Durable store directory containing sidecars.
            settings: Validated study document.

        Returns:
            Tuple of `(summary_dict, markdown_report)`.
        """
        terminal_stages = frozenset(settings.waves[-1].stages) if settings.waves else None
        records: dict[str, dict[str, Any]] = {}
        for key, outcome in completed.items():
            decoded = json.loads(outcome.artifact.data.decode("utf-8"))
            if terminal_stages is None or decoded.get("stage") in terminal_stages:
                records[key] = decoded

        if settings.study.summarizer is not None:
            fn = _import_symbol(settings.study.summarizer)
            custom_summary, custom_md = fn(records, dict(settings.params), store_root)
            return dict(custom_summary), str(custom_md)

        summary = {
            "study": settings.study.name,
            "description": settings.study.description,
            "total_jobs": len(completed),
            "terminal_records": len(records),
            "records": records,
        }
        lines = [
            f"# Results · `{settings.study.name}`",
            "",
            settings.study.description or "Declarative study summary.",
            "",
            f"- **Total Jobs Completed:** `{len(completed)}`",
            f"- **Terminal Records:** `{len(records)}`",
            "",
            "| Job Key | Seed | Stage |",
            "|---|---:|---|",
        ]
        for key, rec in records.items():
            lines.append(f"| `{key}` | `{rec.get('seed', '-')}` | `{rec.get('stage', 'root')}` |")
        lines.append("")
        return summary, "\n".join(lines)


def load_study_from_toml(
    study_toml_path: Path,
    *,
    project_root: Path | None = None,
) -> tuple[StudyPort[Any], dict[str, Any], AuditSpec | None]:
    """Load either a declarative `[study]` TOML or an `[sdk]` Python `StudyPort` TOML.

    Supports both 100% config-driven studies and custom Python SDK `StudyPort` objects
    behind one unified loader.

    Args:
        study_toml_path: Path to `study.toml`.
        project_root: Optional explicit project root (defaults to `study_toml_path.parent`).

    Returns:
        Tuple of `(study_port, raw_settings_dict, optional_audit_spec)`.
    """
    resolved_toml = study_toml_path.resolve()
    resolved_root = (project_root or resolved_toml.parent).resolve()
    raw = tomllib.loads(resolved_toml.read_text(encoding="utf-8"))

    if "sdk" in raw and isinstance(raw["sdk"], dict):
        sdk_block = raw["sdk"]
        target_ref = sdk_block.get("target")
        if not isinstance(target_ref, str) or ":" not in target_ref:
            raise ValueError("[sdk].target must be a 'package.module:study' string")
        loaded_obj = _import_symbol(target_ref)
        study_instance: StudyPort[Any] = (
            loaded_obj()
            if callable(loaded_obj) and not hasattr(loaded_obj, "build_plan")
            else loaded_obj
        )
        audit_spec = (
            AuditSpec.model_validate(normalize_toml_collections(raw["audit"]))
            if isinstance(raw.get("audit"), dict)
            else None
        )
        params_raw = normalize_toml_collections(raw.get("params", {}))
        return study_instance, params_raw, audit_spec

    raw_normalized = dict(raw)
    if isinstance(raw_normalized.get("matrix"), dict):
        matrix_dict = dict(raw_normalized["matrix"])
        if isinstance(matrix_dict.get("axes"), dict):
            matrix_dict["axes"] = [(k, tuple(v)) for k, v in matrix_dict["axes"].items()]
        raw_normalized["matrix"] = matrix_dict

    strict_ready = normalize_toml_collections(raw_normalized)
    # Restore free-form parameter dictionaries inside strict-normalized document
    strict_ready["params"] = dict(raw.get("params", {}))
    strict_ready["practice_overrides"] = dict(raw.get("practice_overrides", {}))
    if isinstance(raw.get("workspace"), dict) and isinstance(raw["workspace"].get("env"), dict):
        ws_copy = dict(strict_ready.get("workspace", {}))
        ws_copy["env"] = {str(k): str(v) for k, v in raw["workspace"]["env"].items()}
        strict_ready["workspace"] = ws_copy

    document = DeclarativeStudyDocument.model_validate(strict_ready)
    study = DeclarativeStudy(document, project_root=resolved_root)
    return study, raw, document.audit
