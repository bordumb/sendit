"""Dependency-driven asynchronous DAG scheduler over hexagonal execution slots."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from ..domain import (
    Artifact,
    BlockedOutcome,
    CommittedResult,
    CompletedOutcome,
    ExecutionPlan,
    FailedOutcome,
    FailureKind,
    Job,
    JobError,
    JobOutcome,
    WorkUnit,
)
from ..ports import (
    ArtifactStorePort,
    ArtifactStoreSessionPort,
    ExecutionSlotPort,
    SlotExecutionOutput,
)

__all__ = [
    "CommitObserver",
    "ProgressObserver",
    "ResultValidator",
    "count_topological_waves",
    "execute_plan",
]

type ProgressObserver = Callable[[Job, bytes], None]
type ResultValidator = Callable[[Job, bytes], None]
type CommitObserver = Callable[[Job, CommittedResult], None]


def _noop_progress(_job: Job, _payload: bytes) -> None:
    return None


def _noop_validate(_job: Job, _payload: bytes) -> None:
    return None


def _noop_commit(_job: Job, _committed: CommittedResult) -> None:
    return None


def count_topological_waves(plan: ExecutionPlan) -> int:
    """Count parallel execution waves in `plan` assuming unbounded worker slots.

    Args:
        plan: Validated `ExecutionPlan`.

    Returns:
        Number of dependency waves (`>= 1`).
    """
    sorter = plan.sorter()
    sorter.prepare()
    waves = 0
    while sorter.is_active():
        ready = sorter.get_ready()
        if not ready:
            break
        waves += 1
        for key in ready:
            sorter.done(key)
    return waves


async def _attempt_on_slot(
    slot: ExecutionSlotPort,
    work: WorkUnit,
    retries: int,
    on_progress: ProgressObserver,
) -> tuple[SlotExecutionOutput, int] | FailedOutcome:
    emit = partial(on_progress, work.job)
    for attempt in range(1, retries + 2):
        try:
            output = await slot.execute(work, emit)
            return output, attempt
        except JobError as exc:
            if attempt > retries or not exc.failure.kind.is_transient:
                return FailedOutcome(
                    job_key=work.job.key,
                    failure=exc.failure,
                    attempts=attempt,
                )
        except Exception as exc:
            captured = JobError.capture(FailureKind.EXECUTION, "worker_exception", exc)
            return FailedOutcome(
                job_key=work.job.key,
                failure=captured.failure,
                attempts=attempt,
            )
    raise AssertionError("unreachable retry loop termination")


def _invoke_validator(validate: ResultValidator, job: Job, data: bytes) -> None:
    try:
        validate(job, data)
    except JobError:
        raise
    except Exception as exc:
        raise JobError.capture(FailureKind.VALIDATION, "invalid_result", exc) from exc


async def _execute_single_job(
    job: Job,
    plan: ExecutionPlan,
    slot: ExecutionSlotPort,
    store_session: ArtifactStoreSessionPort,
    resolved_artifacts: dict[str, Artifact],
    *,
    retries: int,
    on_progress: ProgressObserver,
    validate: ResultValidator,
    on_commit: CommitObserver,
) -> CompletedOutcome | FailedOutcome:
    attempts = 0
    try:
        cached = store_session.restore(job)
        if cached is not None:
            _invoke_validator(validate, job, cached.artifact.data)
            on_commit(job, cached)
            return CompletedOutcome(
                job_key=job.key,
                artifact=cached.artifact,
                sidecars=cached.sidecars,
                attempts=0,
            )

        inputs = tuple(resolved_artifacts[ref.producer] for ref in job.inputs)
        work = WorkUnit(revision=plan.revision, job=job, inputs=inputs)
        trial = await _attempt_on_slot(slot, work, retries, on_progress)
        if isinstance(trial, FailedOutcome):
            return trial
        slot_output, attempts = trial
        _invoke_validator(validate, job, slot_output.data)
        artifact = Artifact.from_bytes(
            producer=job.key,
            format=job.output,
            data=slot_output.data,
        )
        sidecar_map = {name: Path(raw_path) for name, raw_path in slot_output.sidecar_paths}
        committed = store_session.commit(job, artifact, sidecar_sources=sidecar_map)
        on_commit(job, committed)
        return CompletedOutcome(
            job_key=job.key,
            artifact=committed.artifact,
            sidecars=committed.sidecars,
            attempts=attempts,
        )
    except JobError as exc:
        return FailedOutcome(job_key=job.key, failure=exc.failure, attempts=attempts)
    except Exception as exc:
        captured = JobError.capture(FailureKind.STORAGE, "commit_or_publish_failed", exc)
        return FailedOutcome(job_key=job.key, failure=captured.failure, attempts=attempts)


async def execute_plan(
    plan: ExecutionPlan,
    store_directory: Path,
    store: ArtifactStorePort,
    slots: Sequence[ExecutionSlotPort],
    *,
    retries: int = 0,
    on_progress: ProgressObserver = _noop_progress,
    validate: ResultValidator = _noop_validate,
    on_commit: CommitObserver = _noop_commit,
) -> dict[str, JobOutcome]:
    """Execute or resume `plan` across `slots`, returning outcomes in declaration order.

    Validates every output prior to commit, persists artifacts and sidecar bundles
    write-once, finishes independent branches when a sibling fails, and marks
    unreached dependents as `BlockedOutcome`.

    Args:
        plan: Cycle-checked `ExecutionPlan`.
        store_directory: Local directory backing the durable artifact store.
        store: Driven `ArtifactStorePort` adapter.
        slots: Non-empty sequence of `ExecutionSlotPort` workers.
        retries: Maximum transient retry count per job (`>= 0`).
        on_progress: Callback receiving live worker progress bytes.
        validate: Callback validating primary output bytes prior to commit.
        on_commit: Idempotent callback invoked after commit or cache restoration.

    Returns:
        Ordered dictionary mapping every `job.key` in `plan` to its `JobOutcome`.
    """
    if not slots or retries < 0:
        raise ValueError("execute_plan requires at least one slot and retries >= 0")

    graph = plan.sorter()
    graph.prepare()
    jobs_by_key = {job.key: job for job in plan.jobs}
    ready_queue: asyncio.Queue[Job | None] = asyncio.Queue()
    artifacts: dict[str, Artifact] = {}
    outcomes: dict[str, JobOutcome] = {}

    def enqueue_ready() -> None:
        for ready_key in graph.get_ready():
            ready_queue.put_nowait(jobs_by_key[ready_key])

    active_slots = tuple(slots[: len(plan.jobs)])
    with store.open_session(store_directory, plan) as session:

        async def worker_loop(slot: ExecutionSlotPort) -> None:
            while (next_job := await ready_queue.get()) is not None:
                outcome = await _execute_single_job(
                    next_job,
                    plan,
                    slot,
                    session,
                    artifacts,
                    retries=retries,
                    on_progress=on_progress,
                    validate=validate,
                    on_commit=on_commit,
                )
                outcomes[next_job.key] = outcome
                if isinstance(outcome, CompletedOutcome):
                    artifacts[next_job.key] = outcome.artifact
                    graph.done(next_job.key)
                    enqueue_ready()
                ready_queue.task_done()

        enqueue_ready()
        async with asyncio.TaskGroup() as task_group:
            for slot in active_slots:
                task_group.create_task(worker_loop(slot))
            await ready_queue.join()
            for _ in active_slots:
                ready_queue.put_nowait(None)

    for job in plan.jobs:
        if job.key not in outcomes:
            missing_parents = tuple(p for p in job.parents if p not in artifacts)
            outcomes[job.key] = BlockedOutcome(
                job_key=job.key,
                failed_parents=missing_parents,
            )
    return {job.key: outcomes[job.key] for job in plan.jobs}
