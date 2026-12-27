"""Machine shapes: what to try when the first choice is sold out."""

import pytest
from pydantic import ValidationError

from sendit.domain.shapes import default_shapes, options
from sendit.domain.target import Target

LEASE = {"length": "2h", "max_budget_usd": 30, "max_hourly_usd_per_gpu": 2.0}


def flexible(**changes):
    raw = {"backend": "x", "total_gpus": 6, "node": {"gpu": "A100"}, "lease": LEASE, **changes}
    return Target.model_validate(raw)


def test_every_even_split_is_tried_fewest_machines_first():
    assert default_shapes(6) == ("1x6", "2x3", "3x2", "6x1")
    assert default_shapes(16) == ("2x8", "4x4", "8x2", "16x1")
    assert flexible().sizes == (6, 3, 2, 1)
    assert flexible(shapes=("6x1", "1×6")).sizes == (1, 6)


def test_the_next_size_is_tried_when_one_is_sold_out():
    sizes = (6, 3, 1)
    assert list(options(sizes, missing=6, room=6)) == [(1, 6), (2, 3), (6, 1)]
    assert list(options(sizes, missing=6, room=6, sold_out={6})) == [(2, 3), (6, 1)]
    # 4 of 6 GPUs are already here, so only small machines still fit.
    assert list(options(sizes, missing=2, room=2)) == [(2, 1)]


def test_a_machine_bigger_than_needed_is_the_last_choice():
    assert list(options((6, 3, 1), missing=2, room=6)) == [(2, 1), (1, 3), (1, 6)]


def test_the_price_limit_grows_with_the_machine():
    plain = flexible().sized(1, 6)
    assert (plain.nodes, plain.node.gpus, plain.total_gpus) == (1, 6, None)
    assert plain.lease.max_hourly_usd_per_node == 12.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"shapes": ("2x2",)}, "has 4 GPUs, not 6"),
        ({"shapes": ("six",)}, "must look like"),
        ({"nodes": 3}, "remove nodes"),
        ({"node": {"gpu": "A100", "gpus": 2}}, "remove node.gpus"),
        ({"lease": {**LEASE, "max_budget_usd": 20}}, "over the"),
        (
            {"lease": {"length": 60, "max_budget_usd": 9, "max_hourly_usd_per_node": 1}},
            "max_hourly_usd_per_gpu",
        ),
        ({"total_gpus": None, "shapes": ("1x6",)}, "shapes needs total_gpus"),
    ],
)
def test_unclear_targets_are_refused(changes, message):
    with pytest.raises(ValidationError, match=message):
        flexible(**changes)
