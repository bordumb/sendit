"""Subprocess and remote worker protocol loop isolating stdout solely for wire frames."""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import BinaryIO, TextIO

from ..domain import (
    MAX_WIRE_FRAME_BYTES,
    FailureKind,
    Job,
    JobError,
    ProgressFrame,
    RejectionFrame,
    RequestFrame,
    ResultFrame,
    SidecarReceipt,
)
from ..ports import WorkerHandler
from .bundling import compute_path_sha256

__all__ = ["collect_sidecar_receipts", "serve_worker"]


def collect_sidecar_receipts(job: Job, scratch_dir: Path | None) -> tuple[SidecarReceipt, ...]:
    """Verify and hash all sidecar outputs declared by `job` inside `scratch_dir`.

    Args:
        job: Executed job specification.
        scratch_dir: Scratch directory assigned to the worker execution.

    Returns:
        Tuple of verified `SidecarReceipt` records.

    Raises:
        FileNotFoundError: If a declared sidecar output was not created by the worker.
    """
    if not job.sidecars:
        return ()
    if scratch_dir is None:
        raise FileNotFoundError(
            f"job {job.key} declared sidecars {[s.name for s in job.sidecars]} "
            "but no scratch_dir was configured"
        )
    receipts: list[SidecarReceipt] = []
    for spec in job.sidecars:
        target = (scratch_dir / spec.relative_path).resolve()
        if not target.exists():
            raise FileNotFoundError(
                f"worker did not produce declared sidecar {spec.name!r} at {target}"
            )
        size_bytes = _measure_path_bytes(target)
        receipts.append(
            SidecarReceipt(
                name=spec.name,
                sha256=compute_path_sha256(target),
                size_bytes=size_bytes,
            )
        )
    return tuple(receipts)


def _measure_path_bytes(target: Path) -> int:
    if target.is_file():
        return target.stat().st_size
    return sum(p.stat().st_size for p in target.rglob("*") if p.is_file())


def serve_worker(
    handler: WorkerHandler,
    *,
    stdin_buffer: BinaryIO | None = None,
    protocol_out: TextIO | None = None,
    log_err: TextIO | None = None,
) -> int:
    """Serve exactly one `RequestFrame` over newline-delimited JSON without dynamic imports.

    Redirects standard output inside `handler` to `stderr` so third-party C/CUDA/JAX logs
    can never corrupt wire protocol frames.

    Args:
        handler: Pure worker callable `(WorkUnit, EmitCallback) -> bytes`.
        stdin_buffer: Optional binary input stream (defaults to `sys.stdin.buffer`).
        protocol_out: Optional text stream for JSON frames (defaults to `sys.stdout`).
        log_err: Optional text stream for redirected prints (defaults to `sys.stderr`).

    Returns:
        Exit status code (`0` when a protocol reply frame was emitted cleanly).
    """
    reader = stdin_buffer or sys.stdin.buffer
    writer = protocol_out or sys.stdout
    err_stream = log_err or sys.stderr

    raw = reader.readline(MAX_WIRE_FRAME_BYTES + 1)
    if len(raw) > MAX_WIRE_FRAME_BYTES or not raw.endswith(b"\n"):
        raise ValueError("missing, unterminated, or oversized worker RequestFrame")
    request = RequestFrame.model_validate_json(raw)

    def send_frame(frame: ProgressFrame | ResultFrame | RejectionFrame) -> None:
        print(frame.model_dump_json(), file=writer, flush=True)

    def emit_progress(payload: bytes) -> None:
        send_frame(ProgressFrame(token=request.token, data=payload))

    scratch = Path(request.work.scratch_dir) if request.work.scratch_dir else None
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)

    with redirect_stdout(err_stream):
        try:
            primary_bytes = handler(request.work, emit_progress)
            sidecars = collect_sidecar_receipts(request.work.job, scratch)
            reply: ResultFrame | RejectionFrame = ResultFrame(
                token=request.token,
                data=primary_bytes,
                sidecars=sidecars,
            )
        except JobError as exc:
            reply = RejectionFrame(token=request.token, failure=exc.failure)
        except Exception as exc:
            captured = JobError.capture(FailureKind.EXECUTION, "worker_exception", exc)
            reply = RejectionFrame(token=request.token, failure=captured.failure)

    send_frame(reply)
    return 0
