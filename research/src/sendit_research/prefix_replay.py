"""Evaluate frozen, deterministic trajectories with optional shared prefixes."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .prefix import group
from .replay import FrozenModelChanged

type _Key = tuple[bytes, ...]


@dataclass(frozen=True)
class PrefixReplay[Output]:
    """All post-write outputs and zero-based steps by row, plus actual callback counts."""

    rows: tuple[tuple[Output, ...], ...]
    times: tuple[tuple[int, ...], ...]
    writes: int
    reads: int

    def verify(
        self,
        expected: Sequence[Sequence[Output]],
        *,
        times: Sequence[Sequence[int]],
        encode: Callable[[Output], bytes],
    ) -> None:
        """Require the independent reference's full schedule and exact output bytes."""
        if not len(expected) == len(times) == len(self.rows) == len(self.times):
            raise ValueError("replay row count mismatch")
        for i, (row, wanted, steps) in enumerate(zip(self.rows, expected, times, strict=True)):
            if any(type(t) is not int for t in steps) or tuple(steps) != self.times[i]:
                raise ValueError(f"read schedule mismatch in row {i}")
            if not len(row) == len(wanted) == len(steps):
                raise ValueError(f"read count mismatch in row {i}")
            for step, got, target in zip(steps, row, wanted, strict=True):
                actual, reference = encode(got), encode(target)
                if type(actual) is not bytes or type(reference) is not bytes:
                    raise TypeError("encode must return immutable bytes")
                if actual != reference:
                    raise ValueError(f"output mismatch in row {i} at step {step}")


def replay_prefixes[State, Output](
    contexts: Sequence[_Key],
    *,
    steps: int,
    reset: Callable[[int], State],
    write_key: Callable[[int, int], _Key],
    write: Callable[[State, int, int], State],
    read_key: Callable[[int, int], _Key | None],
    read: Callable[[State, int, int], Output],
    snapshot: Callable[[], bytes],
    reuse: bool = False,
) -> PrefixReplay[Output]:
    """Replay equal-length rows from reset, independently unless reuse is enabled.

    Indices are (row, step), starting at zero. Each context identifies a compatible
    reset, frozen model, draw, wiring and randomness. Write keys must include
    observation and feedback bytes. Return None from read_key to skip a probe.
    Otherwise include every query influence, such as masks and the answer book.
    Callbacks must leave their inputs intact. Shared results may alias.
    """
    count = len(contexts)
    if not count or type(steps) is not int or steps <= 0 or type(reuse) is not bool:
        raise ValueError("require nonempty contexts, positive steps and boolean reuse")
    frozen = snapshot()
    if type(frozen) is not bytes:
        raise TypeError("snapshot must return immutable bytes")

    def checked[T](value: T) -> T:
        current = snapshot()
        if type(current) is not bytes or current != frozen:
            raise FrozenModelChanged("frozen model changed during prefix replay")
        return value

    rows: list[list[Output]] = [[] for _ in contexts]
    times: list[list[int]] = [[] for _ in contexts]
    writes = reads = 0
    if not reuse:
        # Keep a row-at-a-time reference independent of grouping and write keys.
        for i in range(count):
            state = checked(reset(i))
            for t in range(steps):
                state = checked(write(state, i, t))
                writes += 1
                if read_key(i, t) is not None:
                    rows[i].append(checked(read(state, i, t)))
                    times[i].append(t)
                    reads += 1
    else:
        nodes = group([0] * count, contexts)
        states = [checked(reset(i)) for i in nodes.first]
        for t in range(steps):
            keys = [write_key(i, t) for i in range(count)]
            if any(not isinstance(key, tuple) or len(key) < 2 for key in keys):
                raise ValueError("write keys require observation and feedback bytes")
            parents = nodes.inverse
            nodes = group(parents, keys)
            states = [checked(write(states[parents[i]], i, t)) for i in nodes.first]
            writes += len(states)

            # Group only requested reads. A query never changes the write ancestry.
            requested = []
            queries = []
            for i in range(count):
                key = read_key(i, t)
                if key is not None:
                    requested.append(i)
                    queries.append(key)
            owners = [nodes.inverse[i] for i in requested]
            probes = group(owners, queries)
            results = [checked(read(states[owners[j]], requested[j], t)) for j in probes.first]
            reads += len(results)
            for i, value in zip(requested, probes.restore(results), strict=True):
                rows[i].append(value)
                times[i].append(t)

    return checked(PrefixReplay(tuple(map(tuple, rows)), tuple(map(tuple, times)), writes, reads))
