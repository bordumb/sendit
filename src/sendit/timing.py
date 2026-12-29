"""Optional timers for trusted local pipeline hooks. In a job use ctx["phase"]."""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import json
import os
import threading
import time
from collections.abc import Generator

from .application.timing import NAMES

_parent: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "sendit_phase_parent", default=None
)
_counter = itertools.count(1)
_lock = threading.Lock()


@contextlib.contextmanager
def phase(name: str, *, items: int | None = None, bytes: int | None = None) -> Generator[None]:
    """Report a nested duration from the hook process, or do nothing outside a pipeline."""
    if name not in NAMES:
        raise ValueError("unknown phase")
    path = os.environ.get("SENDIT_PHASE_FILE")
    if not path:
        yield
        return
    for n in (items, bytes):
        if n is not None and (type(n) is not int or not 0 <= n < 2**63):
            raise ValueError("phase counters require nonnegative integers")
    origin = float(os.environ["SENDIT_PHASE_ZERO"])
    number = next(_counter)
    parent = _parent.get()
    token = _parent.set(number)
    start = time.monotonic() - origin
    ok = False
    try:
        yield
        ok = True
    finally:
        end = time.monotonic() - origin
        _parent.reset(token)
        if number <= 1025:
            with _lock, contextlib.suppress(OSError):
                fd = os.open(
                    path,
                    os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    0o600,
                )
                with os.fdopen(fd, "a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                rank=os.getpid(),
                                name=name,
                                start=start,
                                end=end,
                                id=number,
                                parent=parent,
                                items=items,
                                bytes=bytes,
                                ok=ok,
                            )
                        )
                        + "\n"
                    )
