"""Verify a deterministic event log two ways, with no numerical dependencies.

Run from the checkout with python -m examples.throughput.replay_demo.
The digest stands in for an expensive pure operation. Every input has a fixed width.
"""

import hashlib
import json
from dataclasses import replace

from .framing import Layout, decode, encode
from .replay import Limits, group, ordered

# Both events occur at t=0. Equal inputs after a reset belong to a different root.
ROWS = (
    (0, b"A", b"B", b"Q", b"x"),
    (0, b"A", b"B", b"Q", b"x"),
    (0, b"A", b"C", b"Q", b"x"),
    (0, b"A", b"B", b"Q", b"y"),
    (1, b"A", b"B", b"Q", b"x"),
)


def digest(value):
    """Stand in for a deterministic state transition or query."""
    return hashlib.sha256(value).digest()


def reference(unit, seed):
    """Evaluate every observation independently from its initial state."""
    raw = bytearray()
    for reset, first, second, query, book in ROWS:
        state = digest(bytes([seed, reset]))
        state = digest(state + b"0" + first)
        state = digest(state + b"0" + second)
        raw.extend(digest(state + query + book))
    return unit, bytes(raw)


def shared(unit, seed):
    """Reuse identical operations and restore the complete archive."""
    parents = [row[0] for row in ROWS]
    states = [digest(bytes([seed, reset])) for reset in range(2)]
    calls = []
    for keys in (
        [(b"0", row[1]) for row in ROWS],
        [(b"0", row[2]) for row in ROWS],
        [(row[3], row[4]) for row in ROWS],
    ):
        index = group(parents, keys)
        states = [digest(states[parents[i]] + b"".join(keys[i])) for i in index.first]
        parents = index.inverse
        calls.append(len(states))
    if calls != [2, 3, 4]:
        raise ValueError("unexpected reset, correction or query reuse")
    raw = b"".join(index.restore(states))
    layout = Layout(unit, (len(ROWS), 32), "u1", "little", (1, 0))

    def transpose(data, width):
        return b"".join(data[i::width] for i in range(width))

    frame = encode(layout, raw, lambda data: transpose(data, 32))
    restored = decode(
        layout, frame, limit=32 * len(ROWS), inverse=lambda data: transpose(data, len(ROWS))
    )
    return unit, restored


def check():
    """Require exact IDs and bytes, including every duplicate read."""
    units = [(f"unit-{i}", i) for i in range(8)]
    limits = Limits(
        workers=2, cores=2, threads_per_worker=1, available_bytes=2**24, worker_bytes=2**22
    )
    original = ordered(units, reference, replace(limits, workers=1))
    candidate = ordered(units, shared, limits)
    if original != candidate:
        raise ValueError("full reference mismatch")
    raw = b"".join(value for _, value in candidate)
    return dict(rows=len(units) * len(ROWS), canonical_bytes=len(raw), sha256=digest(raw).hex())


if __name__ == "__main__":
    print(json.dumps(check()))
