"""Immutable experiment versions, test-set touch accounting, and hardware provenance."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any, Literal

from ..domain.jobs import JobKind
from ..domain.ledger import Entry
from ..domain.primitives import canonical_digest, plain
from ..domain.study import Mode, StudyDocument
from .history import SMALL_PURPOSES, History, outcomes
from .state import JobState, JobStatus, NodeInfo, RunState

_CUDA_TAG = re.compile(r"(?:cu|cuda)[-_]?(\d+(?:\.\d+)?)", re.IGNORECASE)
_VERSION_SUFFIX = re.compile(r"@v([1-9]\d*)$")


def parse_lineage_ref(ref: str | None) -> tuple[str | None, int | None]:
    """Split a `follows` reference such as `00001_base@v2` into `(study, version)`."""
    if not ref:
        return None, None
    text = ref.strip()
    if match := _VERSION_SUFFIX.search(text):
        return text[: match.start()], int(match[1])
    return text, None


def hardware_record(node_hardware: Mapping[str, Any], image: str | None = None) -> dict[str, Any]:
    """Build a compact, JSON-safe hardware and CUDA stack fingerprint for a machine."""
    os_name = str(node_hardware.get("os") or "unknown")
    arch = str(node_hardware.get("arch") or "unknown")
    raw_gpus = node_hardware.get("gpus") or ()
    models = sorted({str(g["model"]) for g in raw_gpus if isinstance(g, Mapping) and g.get("model")})
    drivers = sorted(
        {str(g["driver"]) for g in raw_gpus if isinstance(g, Mapping) and g.get("driver")}
    )
    cuda = ""
    if image and (match := _CUDA_TAG.search(image)):
        cuda = match[0].lower()
    if models:
        gpu_model = ", ".join(models)
        driver = ", ".join(drivers)
        stack_parts = [part for part in (f"driver {driver}" if driver else "", cuda) if part]
        stack = f" ({', '.join(stack_parts)})" if stack_parts else ""
        label = f"{gpu_model}{stack}"
        fingerprint = f"gpu:{gpu_model}|driver:{driver}|cuda:{cuda}|{os_name}/{arch}"
        return {
            "kind": "gpu",
            "gpu_model": gpu_model,
            "driver": driver,
            "cuda": cuda,
            "os": os_name,
            "arch": arch,
            "label": label,
            "fingerprint": fingerprint,
        }
    label = f"CPU ({os_name}/{arch})"
    return {
        "kind": "cpu",
        "gpu_model": None,
        "driver": "",
        "cuda": "",
        "os": os_name,
        "arch": arch,
        "label": label,
        "fingerprint": f"cpu:{os_name}/{arch}",
    }


def job_hardware(state: JobState, nodes: Mapping[str, NodeInfo] | None = None) -> dict[str, Any] | None:
    """Return the hardware provenance record for a finished job, if known."""
    result = state.result or {}
    if isinstance(result.get("hardware"), Mapping):
        return dict(result["hardware"])
    if nodes:
        for node_name in result.get("nodes") or ():
            info = nodes.get(node_name)
            if info and info.hardware:
                return hardware_record(info.hardware)
    if gpu := result.get("gpu_model"):
        return {
            "kind": "gpu",
            "gpu_model": str(gpu),
            "driver": "",
            "cuda": "",
            "os": "unknown",
            "arch": "unknown",
            "label": str(gpu),
            "fingerprint": f"gpu:{gpu}",
        }
    return None


@dataclass(frozen=True)
class HardwareAudit:
    """Hardware stacks observed across a group of jobs and whether they were mixed."""

    labels: tuple[str, ...]
    fingerprints: tuple[str, ...]
    mixed: bool
    warning: str

    def view(self) -> dict[str, Any]:
        """Return plain JSON data."""
        return {
            "labels": list(self.labels),
            "fingerprints": list(self.fingerprints),
            "mixed": self.mixed,
            "warning": self.warning,
        }


def inspect_hardware(
    states: Iterable[JobState], nodes: Mapping[str, NodeInfo] | None = None
) -> HardwareAudit:
    """Summarize hardware/CUDA stacks seen on finished jobs and flag heterogeneous stacks.

    Heterogeneity is checked per stage so offloading a CPU-only stage (e.g. `verify`) onto a
    local CPU after GPU `train` finished does not falsely flag a mixed-GPU warning, while mixing
    GPU models or CUDA stacks across seeds/arms of the same stage still warns loudly.
    """
    by_fp: dict[str, str] = {}
    by_stage: dict[str, dict[str, str]] = {}
    for state in states:
        if state.status is not JobStatus.DONE:
            continue
        hw = job_hardware(state, nodes)
        if hw is None:
            continue
        fp = str(hw.get("fingerprint") or hw.get("label") or "")
        label = str(hw.get("label") or fp)
        if fp:
            by_fp[fp] = label
            by_stage.setdefault(state.job.stage, {})[fp] = label
    fingerprints = tuple(sorted(by_fp))
    labels = tuple(dict.fromkeys(by_fp[fp] for fp in fingerprints))
    mixed_stages = {
        stage: tuple(dict.fromkeys(fps[fp] for fp in sorted(fps)))
        for stage, fps in by_stage.items()
        if len(fps) > 1
    }
    mixed = bool(mixed_stages)
    if mixed:
        detail = "; ".join(f"{stage}: {', '.join(lbls)}" for stage, lbls in mixed_stages.items())
        warning = (
            f"Mixed hardware/CUDA stacks within one version ({detail}). "
            "Pin one GPU model and container image digest for comparable results"
        )
    else:
        warning = ""
    return HardwareAudit(labels=labels, fingerprints=fingerprints, mixed=mixed, warning=warning)


@dataclass(frozen=True)
class VersionFingerprint:
    """Content hashes that decide whether a real run stays on the current version or bumps it."""

    kind: Literal["pilot", "frozen"]
    frozen_plan: str | None
    code: str
    settings: str
    packages: str
    data: str


def _settings_payload(document: StudyDocument) -> dict[str, Any]:
    """Return every setting that affects scientific meaning, ignoring seed lists and catalog tags."""
    raw = document.model_dump(mode="json")
    study = dict(raw["study"])
    for ignored in ("description", "tags", "follows"):
        study.pop(ignored, None)
    raw["study"] = study
    raw.pop("practice", None)
    raw.pop("smoke", None)
    matrix = dict(raw["matrix"])
    matrix.pop("seeds", None)
    raw["matrix"] = matrix
    if raw.get("confirm"):
        confirm = dict(raw["confirm"])
        confirm.pop("seeds", None)
        confirm.pop("seed_list", None)
        raw["confirm"] = confirm
    # Datasets are hashed separately under `data` so diffs report `data` cleanly.
    raw.pop("datasets", None)
    # Checkpoint cadence/retention and stall thresholds are infra, not experimental logic.
    cleaned_stages = []
    for stage in raw.get("stages", ()):
        stage_copy = dict(stage)
        stage_copy.pop("checkpoint", None)
        stage_copy.pop("checkpoint_every", None)
        stage_copy.pop("stall_warn", None)
        cleaned_stages.append(stage_copy)
    raw["stages"] = cleaned_stages
    # Metric display/warning metadata never invalidates job fingerprints; abort guards do.
    metric_guards: dict[str, dict[str, float]] = {}
    for metric_name, spec in (raw.get("metrics") or {}).items():
        if not isinstance(spec, Mapping):
            continue
        guard = {
            key: spec[key]
            for key in ("abort_above", "abort_below")
            if spec.get(key) is not None
        }
        if guard:
            metric_guards[str(metric_name)] = guard
    if metric_guards:
        raw["metrics"] = metric_guards
    else:
        raw.pop("metrics", None)
    # Lock/python/image are hashed separately under `packages` so diffs report `packages` cleanly.
    env = dict(raw["environment"])
    raw["environment"] = {"env": env.get("env", {})}
    return raw


def fingerprint_run(run: RunState) -> VersionFingerprint:
    """Compute a run's version fingerprint strictly from code, settings, packages, data, and kind."""
    sub = run.submission
    kind: Literal["pilot", "frozen"] = (
        "frozen" if run.mode is Mode.CONFIRM or sub.frozen is not None else "pilot"
    )
    code_by_stage = sorted({(s.job.stage, s.job.software.code) for s in run.jobs.values()})
    code_blobs = sorted(sub.code.keys())
    code_hash = canonical_digest(plain({"stages": code_by_stage, "bundles": code_blobs}))

    settings_hash = canonical_digest(plain(_settings_payload(sub.document)))

    env_hashes = sorted({s.job.software.environment for s in run.jobs.values()})
    packages_hash = canonical_digest(
        plain(
            {
                "python": sub.document.environment.python,
                "image": sub.document.environment.image,
                "lock": sub.document.environment.lock,
                "build": sub.environment.key if sub.environment else None,
                "jobs": env_hashes,
            }
        )
    )

    job_data = sorted(
        {
            (d.name, d.part.value, d.sha256, d.sealed)
            for s in run.jobs.values()
            for d in s.job.datasets
        }
    )
    declared_data = sorted(
        (d.name, d.sha256 or "", d.sealed) for d in sub.document.datasets
    )
    data_hash = canonical_digest(plain({"jobs": job_data, "declared": declared_data}))

    return VersionFingerprint(
        kind=kind,
        frozen_plan=sub.frozen,
        code=code_hash,
        settings=settings_hash,
        packages=packages_hash,
        data=data_hash,
    )


def diff_fingerprints(before: VersionFingerprint, after: VersionFingerprint) -> tuple[str, ...]:
    """List which dimensions changed between two consecutive versions."""
    changed: list[str] = []
    if before.kind != after.kind or before.frozen_plan != after.frozen_plan:
        changed.append("frozen" if after.kind == "frozen" else "kind")
    if before.code != after.code:
        changed.append("code")
    if before.settings != after.settings:
        changed.append("settings")
    if before.packages != after.packages:
        changed.append("packages")
    if before.data != after.data:
        changed.append("data")
    return tuple(changed)


def is_real_run(run: RunState) -> bool:
    """Whether a run counts toward immutable experiment versions (excludes practice & checks)."""
    return run.mode is not Mode.PRACTICE and run.submission.purpose not in SMALL_PURPOSES


def run_touched_test(run: RunState) -> bool:
    """Whether a real run read sealed data or the evaluator's held-out test dataset."""
    test_name = run.document.evaluator.test_on if run.document.evaluator else None
    for state in run.jobs.values():
        if not (state.attempt or state.reused or state.status is JobStatus.DONE):
            continue
        for data in state.job.datasets:
            if data.sealed or (test_name is not None and data.name == test_name):
                return True
    return False


@dataclass(frozen=True)
class VersionInfo:
    """One immutable version (`v1`, `v2`, ...) derived deterministically from a study's ledger."""

    number: int
    kind: Literal["pilot", "frozen"]
    changed: tuple[str, ...]
    runs: tuple[str, ...]
    status: str
    frozen_plan: str | None
    touched_test: bool
    hardware: HardwareAudit
    reused_jobs: int
    reused_from: tuple[str, ...]
    result_summary: str
    started_at: float
    ended_at: float | None

    @property
    def label(self) -> str:
        """Short version name such as `v1`."""
        return f"v{self.number}"

    def view(self) -> dict[str, Any]:
        """Return plain JSON data."""
        return {
            "version": self.label,
            "number": self.number,
            "kind": self.kind,
            "changed": list(self.changed),
            "runs": list(self.runs),
            "status": self.status,
            "frozen_plan": self.frozen_plan,
            "touched_test": self.touched_test,
            "hardware": self.hardware.view(),
            "reused_jobs": self.reused_jobs,
            "reused_from": list(self.reused_from),
            "result": self.result_summary,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }


def _version_status(runs: Sequence[RunState]) -> str:
    if any(run.active for run in runs):
        return "running"
    merged = outcomes(runs)
    if not merged:
        return runs[-1].outcome or "done"
    statuses = {state.status for state in merged.values()}
    if statuses == {JobStatus.DONE}:
        return "done"
    if JobStatus.FAILED in statuses:
        return "failed"
    if JobStatus.MISSING in statuses:
        return "stopped"
    if JobStatus.CANCELLED in statuses:
        return "cancelled"
    return runs[-1].outcome or "done"


def _result_summary(runs: Sequence[RunState]) -> str:
    merged = outcomes(runs)
    doc = runs[-1].document
    preferred: list[str] = []
    if doc.claims:
        preferred.append(doc.claims[0].metric)
    if doc.search and doc.search.metric:
        preferred.append(doc.search.metric)
    if doc.tuning and doc.tuning.metric:
        preferred.append(doc.tuning.metric)
    # Hide primary scores while a confirm run is active and unpeeked.
    if any(run.mode is Mode.CONFIRM and run.active and not run.peeked for run in runs):
        return "hidden (running)"
    metric_values: dict[str, list[float]] = {}
    for state in merged.values():
        if state.status is not JobStatus.DONE or state.job.kind is JobKind.REPEAT:
            continue
        for name, value in (state.result or {}).get("values", {}).items():
            if (
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                metric_values.setdefault(name, []).append(float(value))
    if not metric_values:
        done = sum(state.status is JobStatus.DONE for state in merged.values())
        return f"{done}/{len(merged)} done" if merged else ""
    for metric in preferred:
        if metric in metric_values:
            return f"{metric}={fmean(metric_values[metric]):.4g}"
    first = sorted(metric_values)[0]
    return f"{first}={fmean(metric_values[first]):.4g}"


def study_versions(
    history: History,
    run_versions: Mapping[str, tuple[str, int]] | None = None,
) -> list[VersionInfo]:
    """Group a study's real runs into immutable versions (`v1`, `v2`, ...).

    Practice runs and auxiliary checks never bump the version. Backfilling seeds or
    rerunning missing jobs with identical code, settings, packages and data stays on
    the same version.
    """
    real_runs = [run for run in history.runs.values() if is_real_run(run)]
    if not real_runs:
        return []

    groups: list[tuple[VersionFingerprint, tuple[str, ...], list[RunState]]] = []
    for run in real_runs:
        fp = fingerprint_run(run)
        if not groups:
            groups.append((fp, ("initial",), [run]))
        elif fp == groups[-1][0]:
            groups[-1][2].append(run)
        else:
            changed = diff_fingerprints(groups[-1][0], fp)
            groups.append((fp, changed, [run]))

    local_map: dict[str, tuple[str, int]] = dict(run_versions or {})
    for number, (_, _, runs) in enumerate(groups, start=1):
        for run in runs:
            local_map[run.id] = (history.study, number)

    found: list[VersionInfo] = []
    for number, (fp, changed, runs) in enumerate(groups, start=1):
        merged = outcomes(runs)
        all_nodes: dict[str, NodeInfo] = {}
        for run in runs:
            all_nodes.update(run.nodes)
        hw = inspect_hardware(merged.values(), all_nodes)
        reused_jobs = 0
        sources: list[str] = []
        for state in merged.values():
            if not state.reused or not state.result:
                continue
            reused_jobs += 1
            src_run = state.result.get("from_run")
            src_study = state.result.get("from_study")
            if src_run and src_run in local_map:
                owner, ver = local_map[src_run]
                label = f"v{ver}" if owner == history.study else f"{owner}@v{ver}"
                if label != f"v{number}" and label not in sources:
                    sources.append(label)
            elif src_study and src_study != history.study and src_study not in sources:
                sources.append(src_study)
        ended_times = [run.finished_at for run in runs if run.finished_at is not None]
        found.append(
            VersionInfo(
                number=number,
                kind=fp.kind,
                changed=changed,
                runs=tuple(run.id for run in runs),
                status=_version_status(runs),
                frozen_plan=fp.frozen_plan,
                touched_test=any(run_touched_test(run) for run in runs),
                hardware=hw,
                reused_jobs=reused_jobs,
                reused_from=tuple(sources),
                result_summary=_result_summary(runs),
                started_at=runs[0].submitted_at,
                ended_at=None if any(run.active for run in runs) else max(ended_times, default=None),
            )
        )
    return found


class VersionIndex:
    """Histories and version summaries scoped to one complete ledger snapshot."""

    def __init__(self, entries: Sequence[Entry], extra: Iterable[str] = ()) -> None:
        """Fold all studies once, retaining cross-study data reads and reuse provenance."""
        studies = sorted({e.study for e in entries if e.study}.union(extra))
        self.histories = {name: History.read(name, entries) for name in studies}
        self.defaults = {name: study_versions(h) for name, h in self.histories.items()}
        self.run_map = {
            run: (name, info.number)
            for name, summaries in self.defaults.items()
            for info in summaries
            for run in info.runs
        }
        self.parents = {}
        for name, history in self.histories.items():
            latest = next(reversed(history.runs.values()), None)
            self.parents[name] = latest.document.study.follows if latest else None

    def versions(self, study: str) -> list[VersionInfo]:
        """Resolve reuse sources against all runs, including other studies."""
        return study_versions(self.histories[study], self.run_map)

    def touches(
        self, study: str, overrides: Mapping[str, str | None] | None = None
    ) -> dict[str, Any]:
        """Count touches through the pinned, cycle-safe lineage."""
        def parent_of(name: str) -> str | None:
            ref = overrides.get(name) if overrides else None
            return self.parents.get(name) if ref is None else ref

        chain: list[str] = []
        inherited = 0
        seen: set[str] = {study}
        cursor = parent_of(study)
        while cursor:
            parent, pinned_ver = parse_lineage_ref(cursor)
            if not parent or parent in seen:
                break
            seen.add(parent)
            chain.append(parent)
            parent_vers = self.defaults.get(parent, [])
            inherited += sum(
                info.touched_test
                for info in parent_vers
                if pinned_ver is None or info.number <= pinned_ver
            )
            cursor = parent_of(parent)

        own = sum(info.touched_test for info in self.defaults.get(study, []))
        return {
            "own": own,
            "inherited": inherited,
            "total": own + inherited,
            "lineage": chain,
        }



def study_versions_from_entries(study: str, entries: Sequence[Entry]) -> list[VersionInfo]:
    """Compute versions for one study with cross-study reuse provenance resolved."""
    return VersionIndex(entries, [study]).versions(study)


def count_test_touches(
    study: str,
    entries: Sequence[Entry],
    follows_override: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Count sealed/test dataset touches across the study's lineage."""
    return VersionIndex(entries, [study]).touches(study, follows_override)


__all__ = [
    "VersionIndex",
    "HardwareAudit",
    "VersionFingerprint",
    "VersionInfo",
    "diff_fingerprints",
    "fingerprint_run",
    "hardware_record",
    "inspect_hardware",
    "is_real_run",
    "job_hardware",
    "parse_lineage_ref",
    "run_touched_test",
    "study_versions",
    "study_versions_from_entries",
    "count_test_touches",
]
