"""Study-side utility tests run without ML dependencies."""

import threading
from dataclasses import replace

import pytest

from examples.throughput.framing import Layout, decode, encode
from examples.throughput.replay import Limits, group, ordered


def test_prefix_identity():
    write = (b"snapshot", b"observation", b"answer", b"rng")
    g = group([0, 0, 0, 1], [write, write, (*write[:2], b"correction", write[-1]), write])
    assert g.first == (0, 2, 3)
    assert g.restore(["one", "two", "three"]) == ["one", "one", "two", "three"]
    read = (b"query", b"book")
    assert group(g.inverse, [read, (b"query", b"other"), read, read]).first == (0, 1, 2, 3)
    assert group(g.inverse, [read] * 4).restore([1, 2, 3]) == [1, 1, 2, 3]
    with pytest.raises(ValueError):
        g.restore([1])
    with pytest.raises(ValueError):
        group([0, 1], [write])
    with pytest.raises(ValueError):
        group([0], [(b"",)])

    class Collision(bytes):
        def __hash__(self):
            return 1

    assert group([0, 0], [(Collision(b"x"),), (Collision(b"y"),)]).first == (0, 1)


def test_parallel():
    release = threading.Event()
    cfg = Limits(4, 4, 2, 6, 3)
    items = [("a", 2), ("b", 1)]

    def reverse(key, data):
        if key == "b":
            release.set()
        else:
            assert release.wait(timeout=2)
        return key, data

    assert ordered(items, reverse, cfg) == items
    assert replace(cfg, available_bytes=4).concurrency() == 1
    assert ordered(items, lambda k, d: (k, d), replace(cfg, workers=1)) == items
    for wrong in (items * 2, items):
        with pytest.raises(ValueError):
            ordered(wrong, lambda k, d: ("wrong", d), cfg)
    with pytest.raises(ZeroDivisionError):
        ordered(items, lambda k, d: 1 / 0, cfg)
    with pytest.raises(ValueError):
        replace(cfg, available_bytes=2).concurrency()


def test_frame():
    layout = Layout("w4", (4, 8), "i2", "little", (1, 0))
    raw = bytes(range(64))

    def reverse(data):
        return data[::-1]

    frame = encode(layout, raw, reverse)
    assert decode(layout, frame, limit=64, inverse=reverse) == raw
    for wrong in (
        replace(layout, part_id="w7"),
        replace(layout, endian="big"),
        replace(layout, axes=(1, 1)),
        replace(layout, shape=(2, 16)),
        replace(layout, shape=(-1, 3)),
    ):
        with pytest.raises(ValueError):
            decode(wrong, frame, limit=64, inverse=reverse)
    for bad in (
        b"bad",
        frame[:-1],
        frame + b"junk",
        b"SF02" + frame[4:],
        frame[:-1] + bytes([frame[-1] ^ 1]),
    ):
        with pytest.raises(ValueError):
            decode(layout, bad, limit=64, inverse=reverse)
    with pytest.raises(ValueError):
        decode(layout, frame, limit=64)
    with pytest.raises(ValueError):
        decode(layout, frame, limit=63, inverse=reverse)


def test_replay_across_resets_and_zero_spacing():
    from examples.throughput.replay_demo import check

    result = check()
    assert result["rows"] == 40 and result["canonical_bytes"] == 1280
