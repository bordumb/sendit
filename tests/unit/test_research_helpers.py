"""Research operations remain independently importable and compatible with old studies."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sendit_research import Layout, Limits, assemble, decode, encode, group, joint_passes, ordered

ROOT = Path(__file__).resolve().parents[2]


def test_joint_passes_tracks_identity_even_when_margins_match():
    a = [("first", True), ("second", True), ("third", False)]
    b = [("third", True), ("second", True), ("first", False)]
    assert joint_passes({"a": a, "b": b}) == ("second",)
    assert joint_passes({"a": a, "b": reversed(a)}) == ("first", "second")
    assert joint_passes({"a": a, "b": b, "c": [(k, not v) for k, v in b]}) == ()
    for bad in ([], b[:2], b + b, [("a", True)], [(k, int(v)) for k, v in b]):
        with pytest.raises(ValueError):
            joint_passes({"a": a, "b": bad})
    with pytest.raises(ValueError):
        joint_passes({})


def test_prefix_restore_preserves_duplicate_observations_and_resets():
    writes = group([0, 0, 0, 1], [(b"t0", b"x", y) for y in [b"y", b"y", b"z", b"y"]])
    reads = group(writes.inverse, [(b"key", b"book")] * 4)
    assert reads.first == (0, 2, 3)
    assert reads.restore(["a", "b", "c"]) == ["a", "a", "b", "c"]
    changed = group(writes.inverse, [(b"k", s) for s in [b"a", b"b", b"a", b"a"]])
    assert changed.first == (0, 1, 2, 3)


def test_legacy_paths_and_standalone_copies(tmp_path):
    for old, new in (
        ("scripts/parallel_assembly.py", "assembly.py"),
        ("examples/throughput/framing.py", "framing.py"),
        ("examples/throughput/replay.py", "prefix.py"),
    ):
        src = ROOT / old
        assert src.read_bytes() == (ROOT / "research/src/sendit_research" / new).read_bytes()
        (tmp_path / src.name).write_bytes(src.read_bytes())
    check = """from parallel_assembly import assemble
from framing import Layout, decode, encode
from replay import Limits, group, ordered
assert assemble([-1, -2], abs, list, workers=1) == [1, 2]
assert group([0], [(b'bytes',)]).restore([2]) == [2]
assert decode(Layout('id', (1,), 'u1', 'little', (0,)), encode(Layout('id', (1,), 'u1', 'little', (0,)), b'a'), limit=1) == b'a'
"""
    for paths in [
        str(tmp_path),
        os.pathsep.join(str(ROOT / name) for name in ("scripts", "examples/throughput")),
    ]:
        subprocess.run(
            [sys.executable, "-S", "-c", check],
            cwd=tmp_path.parent,
            check=True,
            env={**os.environ, "PYTHONPATH": paths, "PYTHONDONTWRITEBYTECODE": "1"},
        )


def test_public_assembly_and_framing():
    assert assemble([-2, 1], abs, tuple, workers=1) == (2, 1)
    assert ordered([("q", 2)], lambda k, v: (k, v + 1), Limits(4, 2, 1, 1, 1)) == [("q", 3)]
    layout = Layout("a", (2, 4), "f4", "little", (1, 0))
    raw = hashlib.sha256(b"old-fixture").digest()
    packed = encode(layout, raw)
    assert decode(layout, packed, limit=32) == raw
    assert packed[:4] == b"SF01"
