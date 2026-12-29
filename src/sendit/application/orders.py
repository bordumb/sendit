"""Turning a job into the exact order an agent carries out."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any

from ..domain.jobs import BlobKind, BlobRef, DataPart, DataRef, Job, JobKind, split_seed
from ..domain.placement import Assignment
from ..domain.primitives import canonical_digest, plain
from ..domain.study import StudyDocument, exact_image
from ..domain.wire import (
    BlobSource,
    DataFile,
    EnvironmentSetup,
    InputFile,
    JobOrder,
    OutputWanted,
    RankPlan,
    ResumePoint,
)
from ..ports.secrets import SealedDataPort
from ..ports.storage import BlobStorePort
from .commits import read_tree
from .state import JobState, RunState, blob


class OrderBuilder:
    """Builds orders for one run."""

    def __init__(self, blobs: BlobStorePort, sealed: SealedDataPort) -> None:
        """Remember where files and sealed keys come from."""
        self._blobs = blobs
        self._sealed = sealed

    def source(self, ref: BlobRef) -> BlobSource:
        """Describe a file, with links where the store has them."""
        links: dict[str, str] = {}
        if ref.kind is BlobKind.TREE and self._blobs.local_root is None:
            for item in read_tree(self._blobs, ref).values():
                if link := self._blobs.download_link(item.sha256):
                    links[item.sha256] = link
        return BlobSource(
            sha256=ref.sha256,
            size=ref.size,
            kind=ref.kind,
            link=self._blobs.download_link(ref.sha256),
            file_links=links,
        )

    def needs(self, order: JobOrder) -> tuple[str, ...]:
        """List every file the agent must have before it can start."""
        sources = [item.blob for item in (*order.inputs, *order.datasets)]
        sources += [order.code] if order.code else []
        sources += [order.setup.archive] if order.setup else []
        sources += [order.resume.blob] if order.resume else []
        return self.files(sources)

    def files(self, sources: Iterable[BlobSource]) -> tuple[str, ...]:
        """List the files behind some sources, leaving out any the agent downloads itself."""
        names: list[str] = []
        for item in sources:
            if item.link is not None:
                continue
            if item.kind is BlobKind.TREE:
                ref = BlobRef(sha256=item.sha256, size=item.size, kind=item.kind)
                names += [file.sha256 for file in read_tree(self._blobs, ref).values()]
            names.append(item.sha256)
        return tuple(names)

    def setup(self, run: RunState, *, local: bool = False) -> EnvironmentSetup | None:
        """Describe how to build the environment, if the study has one."""
        build = run.submission.environment
        if build is None:
            return None
        cache = None if local else run.target.cache
        key = build.key
        env = run.document.environment
        if cache is not None and run.target.backend == "runpod":
            # The installed venv depends on the actual container as well as the
            # lock archive and install command. Never share it across mutable tags.
            image = env.baked_image or env.image
            if image and exact_image(image):
                key = canonical_digest(["linux/amd64", image, env.python, build.key])
            else:
                cache = None
        baked_venv = "/opt/sendit-venv" if not local and env.baked_image else None
        return EnvironmentSetup(
            key=key,
            archive=self.source(build.archive),
            command=build.command,
            python=build.python,
            lock_sha256=build.lock_sha256,
            cache_dir=cache.mount_path if cache is not None else None,
            uv_cache=bool(cache.uv_cache) if cache is not None else False,
            baked_venv=baked_venv,
            python_version=env.python,
        )

    def code(self, run: RunState, digest: str) -> BlobSource | None:
        """Describe a code bundle."""
        ref = run.submission.code.get(digest)
        return None if ref is None else self.source(ref)

    def build(
        self,
        run: RunState,
        state: JobState,
        place: Assignment,
        rank: int,
        *,
        python: tuple[str, ...] | None = None,
    ) -> JobOrder:
        """Build the order for one rank of a job's current attempt."""
        job = state.job
        node_info = run.nodes[place.node]
        shape = node_info.shape
        cache = None if node_info.local else run.target.cache
        per_gpu = shape.vram_gb if shape else None
        wanted = job.resources.vram_gb
        limit = wanted if place.shared else None
        checkpoint = state.checkpoint
        study_wide = self._scope(run.document, job) == "study"
        group = self._compile_group(run.document, job)
        stage_spec = next((s for s in run.document.stages if s.name == job.stage), None)
        ckpt_cfg = stage_spec.effective_checkpoint if stage_spec is not None else None
        stop_at: int | None = None
        if (
            run.submission.purpose == "checkpoint_check"
            and state.attempt == 1
            and state.job.kind is JobKind.CHECK
        ):
            raw_stop = job.params.get("__checkpoint_stop_at")
            if isinstance(raw_stop, int) and raw_stop >= 1:
                stop_at = raw_stop
        return JobOrder(
            job_id=job.id,
            key=job.key,
            attempt=state.attempt,
            kind=job.kind.value,
            entrypoint=job.entrypoint,
            stage=job.stage,
            task=job.task,
            seed=job.seed,
            seeds=split_seed(job.seed),
            axes=job.axes,
            params={k: v for k, v in job.params.items() if k != "__checkpoint_stop_at"},
            arm=job.arm,
            mode=run.mode.value,
            code=self.code(run, job.software.code),
            python=python or run.submission.python,
            setup=self.setup(run, local=node_info.local),
            env=job.software.env,
            secret_names=run.document.secrets.names,
            inputs=self._inputs(run, job, study_wide=study_wide),
            records=self._records(run, job, study_wide=study_wide),
            datasets=tuple(self._data(run.document, ref) for ref in job.datasets),
            outputs=tuple(OutputWanted(name=o.name, path=o.path) for o in job.outputs),
            resume=None
            if checkpoint is None
            else ResumePoint(
                step=checkpoint["step"],
                blob=self.source(blob(checkpoint["blob"])),
                phase=str(checkpoint.get("phase") or ""),
            ),
            timeout=job.timeout,
            checkpoint_every=ckpt_cfg.every if ckpt_cfg is not None else job.checkpoint_every,
            checkpoint_every_steps=ckpt_cfg.every_steps if ckpt_cfg is not None else None,
            checkpoint_on_preempt=ckpt_cfg.on_preempt if ckpt_cfg is not None else True,
            checkpoint_keep_last=ckpt_cfg.keep_last if ckpt_cfg is not None else 2,
            checkpoint_grace_seconds=ckpt_cfg.grace_seconds if ckpt_cfg is not None else 60,
            checkpoint_stop_at=stop_at,
            gpus=place.gpus,
            vram_limit_gb=limit,
            memory_fraction=limit / per_gpu if limit and per_gpu else None,
            launcher=job.launcher,
            ranks=self._ranks(run, state, rank),
            deny_network=run.target.isolation == "enforced" and job.resources.nodes == 1,
            share_compiled=group is not None,
            # Waiting on two machines at once could leave two wide jobs waiting for each other.
            compile_group=group if job.resources.nodes == 1 else None,
            compile_wait=self._stage_value(run.document, job, "compile_wait", 300),
            cache_dir=cache.mount_path if cache is not None else None,
            compiler_cache=bool(cache.compiler_cache) if cache is not None else False,
        )

    def _compile_group(self, document: StudyDocument, job: Job) -> str | None:
        """Name the program a job compiles: everything about it except the seed.

        Jobs that hold sealed data share nothing, because values can be compiled into a
        program. Repeats share nothing, because they exist to test whether a fresh run agrees.
        """
        if not job.resources.gpus or job.kind is JobKind.REPEAT:
            return None
        if any(data.sealed for data in job.datasets):
            return None
        if not self._stage_value(document, job, "share_compiled", True):
            return None
        code, task = job.software, (job.entrypoint, job.stage, job.task)
        about: list[Any] = [code.code, code.env, *task, job.arm, job.params, job.axes]
        about.append(job.resources.gpus)
        return canonical_digest(plain(about))

    @staticmethod
    def _stage_value(document: StudyDocument, job: Job, name: str, default: Any) -> Any:
        stage = next((s for s in document.stages if s.name == job.stage), None)
        return default if stage is None else getattr(stage, name)

    @staticmethod
    def _scope(document: StudyDocument, job: Job) -> str:
        return next((s.scope for s in document.stages if s.name == job.stage), "partition")

    @staticmethod
    def _ranks(run: RunState, state: JobState, rank: int) -> RankPlan:
        places = state.places
        address = run.nodes[places[0].node].hardware.get("address", "127.0.0.1")
        return RankPlan(
            node_rank=rank,
            nodes=len(places),
            processes_per_node=max(1, len(places[rank].gpus)),
            address=address,
            port=29500 + (int(state.job.id[:6], 16) + state.attempt) % 2000,
        )

    def _inputs(self, run: RunState, job: Job, *, study_wide: bool) -> tuple[InputFile, ...]:
        found = []
        for parent in job.parents:
            source = run.jobs[parent.job_id]
            paths = {out.name: out.path for out in source.job.outputs}
            for name in parent.outputs:
                ref = blob((source.result or {})["outputs"][name])
                found.append(
                    InputFile(
                        task=parent.key if study_wide else parent.task,
                        output=name,
                        filename=PurePosixPath(paths[name]).name,
                        blob=self.source(ref),
                    )
                )
        return tuple(found)

    def _records(self, run: RunState, job: Job, *, study_wide: bool) -> dict[str, Any]:
        records: dict[str, Any] = {}
        for parent in job.parents:
            result: Mapping[str, Any] = run.jobs[parent.job_id].result or {}
            data = json.loads(self._blobs.read(result["record"]["sha256"]))
            records[parent.key if study_wide else parent.task] = data
        return records

    def _data(self, document: StudyDocument, ref: DataRef) -> DataFile:
        dataset = document.dataset(ref.name)
        path = {
            DataPart.WHOLE: dataset.path,
            DataPart.INPUTS: dataset.inputs,
            DataPart.LABELS: dataset.labels,
        }[ref.part]
        stored = BlobRef(sha256=ref.sha256, size=ref.size)
        key = None
        if ref.sealed:
            sealed = self._sealed.encrypted(ref.sha256)
            if sealed is None:
                raise ValueError(f"dataset {ref.name!r} was never sealed here")
            stored, key = sealed, self._sealed.key(ref.sha256)
        return DataFile(
            alias=ref.alias,
            filename=PurePosixPath(path or ref.name).name,
            blob=self.source(stored),
            plain_sha256=ref.sha256,
            key=key,
        )
