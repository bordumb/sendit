"""Universal worker entry point executing a trusted declarative study callable."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from typing import Any

from .application import execute_declarative_task, serve_worker
from .domain import WorkUnit
from .ports import EmitCallback


def _resolve_trusted_callable(target: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    module_name, sep, attr_name = target.partition(":")
    if not sep or not module_name or not attr_name:
        raise ValueError(f"worker entrypoint {target!r} must use 'package.module:func' syntax")
    module = importlib.import_module(module_name)
    fn = getattr(module, attr_name, None)
    if not callable(fn):
        raise TypeError(f"worker entrypoint {target!r} is not callable")
    return fn


def main(argv: list[str] | None = None) -> int:
    """Serve one request over stdin/stdout for the trusted CLI entrypoint argument.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Process exit status code.
    """
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit("Usage: python -m sendit.worker <package.module:function>")
    entrypoint_fn = _resolve_trusted_callable(args[0])

    def _handler(work: WorkUnit, emit: EmitCallback) -> bytes:
        upstream = {art.producer: art.data for art in work.inputs}
        return execute_declarative_task(
            entrypoint_fn,
            work.job.payload,
            upstream,
            work.scratch_dir,
            emit,
        )

    return serve_worker(_handler)


if __name__ == "__main__":
    raise SystemExit(main())
