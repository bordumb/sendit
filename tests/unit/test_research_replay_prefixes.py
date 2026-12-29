"""Reference parity and rejection tests for optional deterministic replay."""

import struct

import pytest
from sendit_research import FrozenModelChanged, replay_prefixes


def run(**overrides):
    options = dict(
        contexts=[(b"draw",)] * 2,
        steps=2,
        reset=lambda i: b"",
        write_key=lambda i, t: (b"x", b"y"),
        write=lambda state, i, t: state + b"xy",
        read_key=lambda i, t: (b"probe",),
        read=lambda state, i, t: state,
        snapshot=lambda: b"model",
    )
    return replay_prefixes(**(options | overrides))


def test_reference_runs_one_row_at_a_time_without_keys_or_sharing():
    order = []
    result = run(
        write_key=lambda *_: pytest.fail("reference used a write key"),
        write=lambda state, i, t: order.append((i, t)) or state + b"!",
    )
    assert order == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert result.rows == ((b"!", b"!!"),) * 2
    assert (result.writes, result.reads) == (4, 4)


def test_restore_sparse_probes_and_divergent_histories_under_equal_timestamps():
    class Collision(bytes):
        def __hash__(self):
            return 7

    # At step 1, two branches differ only by feedback or observation. Step 2
    # repeats the original write, which must not merge divergent histories.
    def key(i, t):
        x = b"z" if i == 3 and t == 1 else b"x"
        y = b"!" if i == 1 and t == 1 else b"y"
        return Collision(x), Collision(y), b"time=0"

    def probe(i, t):
        if (t == 0 and i == 0) or t == 1:
            return None
        return b"q", b"B" if i == 4 else b"A"

    options = dict(
        contexts=[(b"one",)] * 5,
        steps=3,
        write_key=key,
        write=lambda state, i, t: state + b"".join(key(i, t)[:2]),
        read_key=probe,
        read=lambda state, i, t: state + probe(i, t)[1],
    )
    reference = run(**options)
    candidate = run(**options, reuse=True)
    assert (reference.writes, reference.reads) == (15, 9)
    assert (candidate.writes, candidate.reads) == (7, 6)
    assert candidate.times == ((2,), (0, 2), (0, 2), (0, 2), (0, 2))
    expected = (
        (b"xyxyxyA",),
        (b"xyA", b"xyx!xyA"),
        (b"xyA", b"xyxyxyA"),
        (b"xyA", b"xyzyxyA"),
        (b"xyB", b"xyxyxyB"),
    )
    assert candidate.rows == expected
    candidate.verify(reference.rows, times=reference.times, encode=bytes)


def test_context_fields_separate_roots_and_no_cache_survives_a_call():
    root = (b"reset", b"model", b"draw", b"basis", b"wiring", b"rng")
    contexts = [root, *(root[:i] + (b"different",) + root[i + 1 :] for i in range(len(root))), root]
    resets = []
    for _ in range(2):
        result = run(
            contexts=contexts,
            reset=lambda i: resets.append(i) or bytes([i]),
            reuse=True,
        )
        assert result.rows[-1] == result.rows[0]
        assert len(set(result.rows)) == 7
        assert (result.writes, result.reads) == (14, 14)
    assert resets == list(range(7)) * 2


def test_full_score_bytes_detect_hidden_read_context_even_with_identical_ties():
    # Both scores tie, including the winner, but the sign bit differs.
    def read(state, i, t):
        return (0.0, -0.0 if i and t else 0.0)

    reference = run(read=read)
    shared = run(read=read, reuse=True)
    assert reference.rows == shared.rows
    with pytest.raises(ValueError, match="output mismatch in row 1 at step 1"):
        shared.verify(
            reference.rows, times=reference.times, encode=lambda v: struct.pack("!dd", *v)
        )


def test_require_all_rows_and_exact_read_schedule():
    actual = run(reuse=True)
    rows, times = actual.rows, actual.times
    for partial in rows[:-1], rows + rows[:1]:
        with pytest.raises(ValueError, match="row count"):
            actual.verify(partial, times=times, encode=bytes)
    with pytest.raises(ValueError, match="read count"):
        actual.verify([rows[0], rows[1][:1]], times=times, encode=bytes)
    for invalid in (1, 0), (False, True):
        with pytest.raises(ValueError, match="schedule"):
            actual.verify(rows, times=[(0, 1), invalid], encode=bytes)
    with pytest.raises(TypeError, match="immutable bytes"):
        actual.verify(rows, times=times, encode=bytearray)


@pytest.mark.parametrize(
    "options",
    [
        {"contexts": []},
        {"contexts": [()]},
        {"contexts": [(b"",)]},
        {"steps": True},
        {"steps": 0},
        {"write_key": lambda i, t: (b"x",)},
        {"write_key": lambda i, t: (b"x", b"")},
        {"write_key": lambda i, t: (bytearray(b"x"), b"y")},
        {"read_key": lambda i, t: ()},
        {"read_key": lambda i, t: (b"",)},
    ],
)
def test_invalid_or_incomplete_identity_rejected(options):
    with pytest.raises(ValueError):
        run(reuse=True, **options)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("callback", ["reset", "write", "read"])
def test_mutation_detected_before_next_callback_even_if_reversible(reuse, callback):
    weights = bytearray(b"ab")

    def mutate(*args):
        weights.reverse()
        return b"state"

    with pytest.raises(FrozenModelChanged):
        run(reuse=reuse, snapshot=lambda: bytes(weights), **{callback: mutate})
    assert weights == b"ba"


def test_failure_aborts_the_whole_batch():
    def read(state, i, t):
        if i == 1:
            raise ArithmeticError("invalid prediction")
        return state

    with pytest.raises(ArithmeticError, match="invalid prediction"):
        run(read_key=lambda i, t: (bytes([i]),), read=read, reuse=True)
    with pytest.raises(TypeError, match="snapshot"):
        run(snapshot=lambda: bytearray(b"mutable"))
    with pytest.raises(ValueError, match="boolean reuse"):
        run(reuse="False")
