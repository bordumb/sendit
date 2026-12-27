"""Choosing machine sizes when the exact shape asked for is out of stock."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence

MAX_GPUS_PER_MACHINE = 8


def parse_shape(text: str) -> tuple[int, int]:
    """Read "2x3" as 2 machines with 3 GPUs each."""
    machines, sep, gpus = text.lower().replace("×", "x").partition("x")
    if not sep or not machines.strip().isdigit() or not gpus.strip().isdigit():
        raise ValueError(f'shape {text!r} must look like "2x3": 2 machines with 3 GPUs each')
    return int(machines), int(gpus)


def default_shapes(total: int) -> tuple[str, ...]:
    """List every even split, fewest machines first."""
    return tuple(
        f"{machines}x{total // machines}"
        for machines in range(1, total + 1)
        if total % machines == 0 and total // machines <= MAX_GPUS_PER_MACHINE
    )


def options(
    sizes: Sequence[int], *, missing: int, room: int, sold_out: Collection[int] = ()
) -> Iterator[tuple[int, int]]:
    """Yield (machines, GPUs each) in the order worth trying.

    Sizes keep the order the user gave. When only a bigger machine than needed is left, it
    is offered last, as long as the total stays within `room`.
    """
    for size in sizes:
        if 0 < size <= missing and size not in sold_out:
            yield missing // size, size
    for size in sorted(sizes):
        if missing < size <= room and size not in sold_out:
            yield 1, size
