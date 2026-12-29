"""Compare two readers using the same three synthetic worlds."""

import argparse
from pathlib import Path

from sendit_research import binary_changes, matched_effects, plot_effects, replay, score_observation


def score_world(branches: tuple[set[int], set[int]], retained: int) -> dict[str, int]:
    """Count classmates shared across histories and retained individual memories."""
    return {"common classmates": len(branches[0] & branches[1]), "retained": retained}


def main() -> None:
    """Replay a frozen function and report one gain, one loss, and one tie."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="SVG output file")
    output = parser.parse_args().output

    cases = [
        ("world A", score_world(({0, 1, 2}, {1, 2, 3}), 3), score_world(({0, 1, 2}, {0, 1, 2}), 3)),
        ("world B", score_world(({0, 1, 2}, {0, 1, 2}), 3), score_world(({0, 1, 2}, {0, 1, 3}), 2)),
        ("world C", score_world(({0, 1, 2}, {0, 1, 2}), 3), score_world(({0, 1, 2}, {0, 1, 2}), 3)),
    ]

    def decide(values: dict[str, int]) -> bool:
        return score_observation(values, floors).passed

    floors = {"common classmates": 3, "retained": 3}
    expected = [True, False, True]
    check = replay(
        decide,
        (new for _, _, new in cases),
        expected,
        snapshot=lambda: repr(tuple(floors.items())).encode(),
    )
    assert check.matched

    old = [(name, decide(before)) for name, before, _ in cases]
    new = [(name, decide(after)) for name, _, after in cases]
    counts = binary_changes(old, reversed(new))
    print(
        f"gained {counts.gained}, lost {counts.lost}, unchanged {counts.unchanged}, net {counts.net}"
    )

    effects = matched_effects(
        ((name, float(passed)) for name, passed in old),
        ((name, float(passed)) for name, passed in new),
        groups={"world A": "similar", "world B": "similar", "world C": "distinct"},
    )
    for group in effects.groups:
        print(f"{group.group}: {group.count} worlds, mean effect {group.mean:+.2f}")
    output.write_text(plot_effects(effects.units, title="Paired world effects"), encoding="utf-8")


if __name__ == "__main__":
    main()
