"""Stress schedules must follow actual signatures across seed changes."""

import pytest
from sendit_research import schedule_coverage


def test_changed_order_catches_stale_checks_and_preserves_extra_steps():
    old = schedule_coverage("ABACBACA", expected="ABC", extra=[2])
    new = schedule_coverage(iter("AABCCABA"), expected="ABC", extra=[2])
    assert old.steps == (0, 1, 2, 3, 4, 6, 7)
    assert new.boundaries == (("A", 0, 7), ("B", 2, 6), ("C", 3, 4))
    assert new.steps == (0, 2, 3, 4, 6, 7)
    with pytest.raises(ValueError, match=r"missing verification steps \[1\]"):
        old.verify(new.steps)
    new.verify(old.steps)


def test_first_last_stress_and_singleton():
    s = schedule_coverage([(1, 2)] * 3 + [(3, 4)], extra=[1], expected=[(3, 4), (1, 2)])
    assert s.length == 4 and s.steps == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="missing verification"):
        s.verify([0, 2, 3])
    s.verify(reversed(s.steps))


@pytest.mark.parametrize("steps", [[1, 1], [-1], [2], [True], [0.0]])
def test_invalid_checks(steps):
    with pytest.raises(ValueError):
        schedule_coverage("ab", extra=steps)
    with pytest.raises(ValueError):
        schedule_coverage("ab").verify(steps)


def test_signature_must_exist():
    with pytest.raises(ValueError, match="empty"):
        schedule_coverage([])
    with pytest.raises(ValueError, match="missing execution"):
        schedule_coverage(["a", None])
    with pytest.raises(ValueError, match="missing.*unexpected"):
        schedule_coverage("ab", expected="bc")
