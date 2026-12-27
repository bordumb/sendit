"""Isolated multi-core CPU auditor enforcing zero forbidden framework imports."""

from __future__ import annotations

import importlib
import json
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from ..domain import CpuSlotTopology, DomainModel

__all__ = ["AuditItemResult", "AuditReport", "AuditSpec", "run_isolated_audit"]


class AuditSpec(DomainModel):
    """Configuration for a multi-core, framework-isolated numerical verification pass."""

    auditor_target: str
    workers: int = 4
    forbidden_modules: tuple[str, ...] = ("jax", "torch")
    timeout_seconds: int = 1800


class AuditItemResult(DomainModel):
    """Outcome of auditing one seed or checkpoint in an isolated worker process."""

    item_key: str
    passed: bool
    max_abs_diff: float = 0.0
    elapsed_seconds: float
    detail: dict[str, Any] = {}


class AuditReport(DomainModel):
    """Complete aggregated multi-core independent audit verdict."""

    passed: bool
    workers: int
    forbidden_modules: tuple[str, ...]
    isolation_verified: bool
    max_abs_diff: float
    wall_seconds: float
    items: tuple[AuditItemResult, ...]


def _assert_clean_modules(forbidden: tuple[str, ...], phase: str) -> None:
    loaded = [
        mod
        for mod in forbidden
        if mod in sys.modules or any(k.startswith(f"{mod}.") for k in sys.modules)
    ]
    if loaded:
        raise RuntimeError(
            f"audit isolation violated ({phase}): forbidden modules imported: {loaded}"
        )


def _resolve_callable(dotted_target: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    module_name, sep, attr_name = dotted_target.partition(":")
    if not sep or not module_name or not attr_name:
        raise ValueError(
            f"auditor_target {dotted_target!r} must use 'package.module:function' syntax"
        )
    module = importlib.import_module(module_name)
    fn = getattr(module, attr_name, None)
    if not callable(fn):
        raise ValueError(f"target {dotted_target!r} is not callable")
    return fn


def _audit_worker_entry(
    auditor_target: str,
    forbidden: tuple[str, ...],
    item_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    cpu_env = CpuSlotTopology(slots_per_node=1, threads_per_slot=1, pin_jax_cpu=False)
    for binding in cpu_env.slot_environment(device_index=0, slot_index=0).bindings:
        os.environ.setdefault(binding.name, binding.value)

    _assert_clean_modules(forbidden, "before_import")
    fn = _resolve_callable(auditor_target)
    _assert_clean_modules(forbidden, "after_import")

    t0 = time.perf_counter()
    raw_result = fn(payload)
    elapsed = round(time.perf_counter() - t0, 4)
    _assert_clean_modules(forbidden, "after_execution")

    passed = bool(raw_result.get("passed", True))
    max_diff = float(raw_result.get("max_abs_diff", 0.0))
    return {
        "item_key": item_key,
        "passed": passed,
        "max_abs_diff": max_diff,
        "elapsed_seconds": elapsed,
        "detail": raw_result,
    }


def run_isolated_audit(
    spec: AuditSpec,
    items: Sequence[tuple[str, dict[str, Any]]],
    *,
    output_path: Path | None = None,
) -> AuditReport:
    """Execute independent verification tasks across fresh spawned CPU processes.

    Uses the `spawn` start method so child processes never inherit JAX, PyTorch, or CUDA
    modules from the parent coordinator, verifying `sys.modules` cleanliness before and
    after every task.

    Args:
        spec: Validated `AuditSpec` declaring target callable, worker count, and bans.
        items: Sequence of `(item_key, payload_dict)` pairs to audit in parallel.
        output_path: Optional path to write `audit.json` (`allow_nan=False`).

    Returns:
        Validated `AuditReport` summarizing every item and global pass/fail status.
    """
    if not items:
        raise ValueError("run_isolated_audit requires at least one audit item")
    t_start = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    worker_count = max(1, min(spec.workers, len(items)))

    results: list[AuditItemResult] = []
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=ctx) as pool:
        futures = [
            pool.submit(
                _audit_worker_entry,
                spec.auditor_target,
                spec.forbidden_modules,
                item_key,
                payload,
            )
            for item_key, payload in items
        ]
        for future in futures:
            record = future.result(timeout=spec.timeout_seconds)
            results.append(AuditItemResult.model_validate(record))

    overall_passed = all(item.passed for item in results)
    overall_max_diff = max((item.max_abs_diff for item in results), default=0.0)
    report = AuditReport(
        passed=overall_passed,
        workers=worker_count,
        forbidden_modules=spec.forbidden_modules,
        isolation_verified=True,
        max_abs_diff=overall_max_diff,
        wall_seconds=round(time.perf_counter() - t_start, 3),
        items=tuple(results),
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report
