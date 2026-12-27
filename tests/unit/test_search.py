"""Search methods, without running anything."""

import math

import pytest

from sendit.adapters.search import Evolve, GridSearch, RandomSearch, find
from sendit.domain.study import Range, Search
from sendit.ports.search import Trial

SPACE = {"lr": Range(low=1e-4, high=1.0, log=True), "depth": (1, 2, 3, 4, 5, 6, 7, 8)}


def climb(method, rounds=60, seed=0):
    """Search for lr = 0.01 and depth = 6, and return the best score found."""
    trials = []
    for _ in range(rounds):
        for params in method.propose(SPACE, trials, 1, seed):
            miss = abs(math.log10(params["lr"]) + 2) + abs(params["depth"] - 6) / 4
            trials.append(Trial(params, "done", -miss))
    return max(trial.value for trial in trials), trials


def test_evolving_beats_chance():
    wins = sum(climb(Evolve(), seed=s)[0] > climb(RandomSearch(), seed=s)[0] for s in range(20))
    assert wins >= 15


def test_proposals_repeat_exactly_and_never_try_a_setting_twice():
    for method in (Evolve(), RandomSearch()):
        _, one = climb(method, 30)
        _, two = climb(method, 30)
        assert one == two
        assert len({str(trial.params) for trial in one}) == 30
        assert all(1e-4 <= t.params["lr"] <= 1 and t.params["depth"] in range(1, 9) for t in one)


def test_a_small_space_runs_out():
    space = {"a": (1, 2), "b": (True, False)}
    for method in (RandomSearch(), GridSearch()):
        first = method.propose(space, [], 10, 0)
        assert len(first) == 4
        assert method.propose(space, [Trial(p, "done", 1.0) for p in first], 10, 0) == []
    with pytest.raises(ValueError, match="not a range"):
        GridSearch().propose(SPACE, [], 1, 0)


def test_a_trial_below_the_middle_is_stopped_and_a_good_one_is_not():
    others = [Trial({"a": n}, "done", n, ((1, n), (5, n))) for n in range(1, 6)]
    slow = Trial({"a": 9}, "running", None, ((1, 0.5),))
    fast = Trial({"a": 8}, "running", None, ((1, 4.0),))
    assert RandomSearch().stop([*others, slow, fast]) == [5]
    assert RandomSearch().stop([*others[:3], slow]) == []


def test_the_search_table_explains_its_mistakes():
    with pytest.raises(ValueError, match="needs watch"):
        Search(space={"a": (1,)}, trials=3, stop_early=True)
    with pytest.raises(ValueError, match="low < high"):
        Range(low=2, high=1)
    with pytest.raises(ValueError, match="module:Class"):
        find("magic")
