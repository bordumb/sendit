import itertools
import random

import pytest

from sendit.adapters.statistics import SignFlip
from sendit.domain.evidence import Correction, Estimate, Verdict, holm, holm_range, shares, verdict

TEST = SignFlip()


def brute(d):
    total = abs(sum(d))
    flips = list(itertools.product((-1, 1), repeat=len(d)))
    return sum(
        abs(sum(s * x for s, x in zip(f, d, strict=True))) >= total - 1e-9 for f in flips
    ) / len(flips)


@pytest.mark.parametrize("pairs", [2, 5, 6, 9, 11])
def test_p_values_match_counting_every_flip(pairs):
    draw = random.Random(pairs)
    for _ in range(20):
        # Rounded scores, because ties are where shortcuts go wrong.
        d = [round(draw.gauss(0.3, 1), 1) for _ in range(pairs)]
        assert TEST.estimate(d, 0.05).p == pytest.approx(brute(d))


def test_the_range_is_exactly_what_the_test_accepts():
    draw = random.Random(4)
    for level in (0.05, 0.0125):
        d = [draw.gauss(0.5, 1) for _ in range(10)]
        found = TEST.estimate(d, level)
        for edge, outward in ((found.low, -1e-6), (found.high, 1e-6)):
            assert brute([x - (edge - outward) for x in d]) > level
            assert brute([x - (edge + outward) for x in d]) <= level


def test_six_pairs_can_win_alone_and_never_against_four():
    d = [0.02, 0.03, 0.01, 0.05, 0.04, 0.02]
    alone, one_of_four = TEST.estimate(d, 0.05), TEST.estimate(d, 0.0125)
    assert alone.p == 0.03125
    assert (alone.low, alone.high) == (pytest.approx(0.01), pytest.approx(0.05))
    assert (one_of_four.low, one_of_four.high) == (None, None)
    assert verdict(one_of_four.low, one_of_four.high, 0.001) is Verdict.OPEN


def test_many_pairs_use_the_same_random_flips_every_time():
    draw = random.Random(1)
    d = [draw.gauss(0.2, 1) for _ in range(60)]
    first, again = TEST.estimate(d, 0.05), TEST.estimate(d, 0.05)
    assert first == again
    assert first.low < first.mean < first.high
    assert (first.p <= 0.05) == (first.low > 0)


def test_groups_flip_together():
    # Four copies of each result are not four results.
    d = [0.4, -0.1, 0.3, 0.2, 0.5, 0.1]
    grouped = TEST.estimate([4 * x for x in d], 0.05, [4] * 6)
    alone = TEST.estimate(d, 0.05)
    assert grouped.p == alone.p and grouped.mean == pytest.approx(alone.mean)
    assert grouped.low == pytest.approx(alone.low)


def test_identical_arms_rarely_win():
    draw = random.Random(7)
    wins = sum(
        TEST.estimate([draw.gauss(0, 1) for _ in range(8)], 0.05).p <= 0.05 for _ in range(2000)
    )
    assert wins / 2000 <= 0.05 + 3 * (0.05 * 0.95 / 2000) ** 0.5


def test_odds_match_the_spec():
    table = {6: (0.36, 0.0), 8: (0.65, 0.26), 10: (0.80, 0.53), 12: (0.89, 0.68)}
    for pairs, (one, four) in table.items():
        assert TEST.odds(pairs, 1, 1, 0.05) == pytest.approx(one, abs=0.04)
        assert TEST.odds(pairs, 1, 1, 0.0125) == pytest.approx(four, abs=0.04)
    assert TEST.odds(21, 0.8, 1, 0.05) == pytest.approx(TEST.odds(20, 0.8, 1, 0.05), abs=0.05)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.03, 0.05, Verdict.ENOUGH),
        (0.01, 0.05, Verdict.UNCERTAIN),
        (0.005, 0.015, Verdict.SMALL),
        (-0.01, 0.01, Verdict.NONE),
        (-0.01, 0.05, Verdict.OPEN),
        (None, 0.01, Verdict.NONE),
        (None, None, Verdict.OPEN),
        (-0.05, -0.01, Verdict.WORSE),
    ],
)
def test_verdicts(low, high, expected):
    assert verdict(low, high, 0.02) is expected


def test_one_named_rival_keeps_the_whole_error_rate():
    found = shares(("a", "b", "c"), Correction.PRIMARY, "b", 0.05)
    assert [(s.baseline, s.level, s.decides) for s in found] == [
        ("a", 0.025, False),
        ("b", 0.05, True),
        ("c", 0.025, False),
    ]
    strict = shares(("a", "b"), Correction.BONFERRONI, None, 0.05)
    assert all(s.level == 0.025 and s.decides for s in strict)


def test_holm_steps_down_and_only_sizes_a_full_win():
    assert holm({"a": 0.01, "b": 0.02, "c": 0.04}, 0.05) == {"a", "b", "c"}
    assert holm({"a": 0.01, "b": 0.03, "c": 0.04}, 0.05) == {"a"}
    assert holm({"a": 0.02, "b": 0.02, "c": 0.02}, 0.05) == frozenset()
    found = Estimate(pairs=8, mean=0.05, p=0.01, level=0.025, low=0.03, high=0.08)
    assert holm_range(found, passed=True, all_passed=True) == (0.03, 0.08)
    assert holm_range(found, passed=True, all_passed=False) == (0.0, 0.08)
