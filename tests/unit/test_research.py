"""Acceptance tests for the dependency-free research library."""

from pathlib import Path
from xml.etree import ElementTree

import pytest
from sendit_research import (
    BinaryChanges,
    FrozenModelChanged,
    GroupEffect,
    UnitEffect,
    align_pairs,
    binary_changes,
    matched_effects,
    plot_effects,
    replay,
    score_observation,
)


def test_pairs_preserve_baseline_order_and_report_reversals():
    original = [("first", False), ("second", True), ("third", False)]
    revised = [("third", False), ("first", True), ("second", False)]
    assert [p.id for p in align_pairs(original, revised)] == ["first", "second", "third"]
    counts = binary_changes(original, revised)
    assert counts == BinaryChanges(gained=1, lost=1, unchanged=1)
    assert counts.net == 0
    assert binary_changes(original[:1], revised[1:2]).net == 1


@pytest.mark.parametrize(
    ("original", "revised", "error"),
    [
        ([("a", False)], [], "missing"),
        ([], [("b", True)], "extra"),
        ([("a", False)], [("b", True)], "missing.*extra"),
        ([("a", False)] * 2, [("a", False)], "duplicate baseline"),
        ([("a", True)], [("a", False)] * 2, "duplicate candidate"),
        ([(" ", True)], [(" ", True)], "nonempty"),
    ],
)
def test_bad_pairing_is_rejected(original, revised, error):
    with pytest.raises(ValueError, match=error):
        align_pairs(iter(original), iter(revised))


def test_conjunction_uses_same_observation_in_floor_order():
    floors = {"common": 3, "bindings": 6, "delay": 1}
    tie = score_observation({"bindings": 6, "delay": 1, "common": 3}, floors)
    assert tie.passed
    assert tie.first_failure is None
    loss = score_observation({"bindings": 5, "delay": 1, "common": 2}, floors)
    assert not loss.passed
    assert loss.failures == ("common", "bindings")
    assert loss.first_failure == "common"


@pytest.mark.parametrize(
    ("scores", "floors"),
    [
        ({"a": 1}, {"a": 1, "b": 1}),
        ({"a": 1, "b": 1}, {"a": 1}),
        ({"a": float("nan")}, {"a": 0}),
        ({"a": 0}, {"a": float("inf")}),
        ({"a": "1"}, {"a": 0}),
        ({"a": True}, {"a": 0}),
        ({"": 0}, {"": 0}),
        ({}, {}),
    ],
)
def test_invalid_requirement_scores_are_rejected(scores, floors):
    with pytest.raises(ValueError):
        score_observation(scores, floors)


def test_model_stays_frozen_while_stream_state_changes():
    parameters = [3]
    state = []

    def predict(item):
        state.append(item)
        return sum(state) * parameters[0]

    result = replay(
        predict, (item for item in [2, 3, 1]), [6, 999, 18], snapshot=lambda: bytes(parameters)
    )
    assert state == [2, 3, 1]
    assert result.checked == 3
    assert result.mismatch_indices == (1,)
    assert not result.matched
    assert replay(lambda item: item, [None], [None], snapshot=lambda: b"").matched


def test_replay_detects_state_mutation_even_if_later_restored():
    parameters = bytearray(b"ab")

    def predict(i):
        parameters.reverse()
        return i

    with pytest.raises(FrozenModelChanged, match="index 0"):
        replay(predict, [0, 1], [0, 1], snapshot=lambda: bytes(parameters))


@pytest.mark.parametrize(
    ("inputs", "expected", "error"), [([1], [], "missing"), ([], [1], "extra")]
)
def test_replay_rejects_unequal_streams(inputs, expected, error):
    with pytest.raises(ValueError, match=error):
        replay(lambda item: item, inputs, expected, snapshot=lambda: b"")


def test_matched_effects_group_means_weight_worlds_equally():
    old = [("w2", 4), ("w0", 8), ("w1", 7)]
    new = [("w0", 10), ("w1", 6), ("w2", 4)]
    effects = matched_effects(old, new, groups={"w0": "near", "w1": "near", "w2": "far"})
    assert effects.units == (
        UnitEffect("w2", 0, "far"),
        UnitEffect("w0", 2, "near"),
        UnitEffect("w1", -1, "near"),
    )
    assert effects.mean == pytest.approx(1 / 3)
    assert effects.groups == (GroupEffect("far", 1, 0), GroupEffect("near", 2, 0.5))
    with pytest.raises(ValueError, match="group membership"):
        matched_effects(old, new, groups={"w0": "near"})


def test_plot_escapes_labels_and_displays_signed_effects():
    xml = plot_effects(
        [UnitEffect("x < y", 2.5, "A & B"), UnitEffect("z", -0.5, None)], title="Effects <0 & >0"
    )
    graphic = ElementTree.fromstring(xml)
    assert graphic.tag == "{http://www.w3.org/2000/svg}svg"
    assert [node.text for node in graphic.findall("{http://www.w3.org/2000/svg}text")] == [
        "Effects <0 & >0",
        "x < y (A & B)",
        "+2.5",
        "z",
        "-0.5",
        "0",
        "Candidate − baseline",
    ]
    assert "x &lt; y (A &amp; B)" in xml
    zero_line = graphic.find("{http://www.w3.org/2000/svg}line")
    assert zero_line is not None
    assert zero_line.attrib["x1"] == zero_line.attrib["x2"]


def test_example_runs_without_numerical_or_plotting_dependencies(tmp_path):
    import os
    import subprocess
    import sys

    project = Path(__file__).resolve().parents[2]
    output = tmp_path / "effects.svg"
    command = [
        sys.executable,
        "-S",
        str(project / "research/examples/paired_workflow.py"),
        str(output),
    ]
    result = subprocess.run(
        command,
        env={**os.environ, "PYTHONPATH": str(project / "research/src")},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "gained 1, lost 1, unchanged 1, net 0" in result.stdout
    assert output.read_text(encoding="utf-8").startswith("<svg")
