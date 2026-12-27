"""Spec 0001 sections 6.3, 6.4 and 7.1: packing, retries and money."""

import pytest
from pydantic import ValidationError

from sendit.domain.budget import Billed, BudgetAction, next_action, spent
from sendit.domain.failure import Attempt, FailureKind, decide
from sendit.domain.placement import Assignment, NodeLoad, NodeShape, Running, load_of, place
from sendit.domain.study import Resources
from sendit.domain.target import Lease, Target


def test_three_ten_gb_jobs_fit_on_a_32_gb_gpu():
    shape = NodeShape(gpus=1, vram_gb=32, cpus=16)
    need = Resources(gpus=1, vram_gb=10)
    running = []
    for _ in range(3):
        found = place(need, {"n": load_of("n", shape, running)})
        assert found == (Assignment(node="n", gpus=(0,), shared=True),)
        running.append(Running(need, False, found))
    assert place(need, {"n": load_of("n", shape, running)}) is None


def test_an_exclusive_job_needs_an_empty_gpu():
    shape = NodeShape(gpus=1, vram_gb=32, cpus=16)
    need = Resources(gpus=1, vram_gb=10)
    busy = load_of("n", shape, [Running(need, False, (Assignment(node="n", gpus=(0,)),))])
    assert place(need, {"n": busy}, exclusive=True) is None
    assert place(need, {"n": NodeLoad(shape)}, exclusive=True) is not None


def test_a_wide_job_starts_only_when_every_machine_is_free():
    shape = NodeShape(gpus=8, vram_gb=80, cpus=64)
    need = Resources(nodes=2, gpus=8, cpus=8)
    assert place(need, {"a": NodeLoad(shape)}) is None
    found = place(need, {"a": NodeLoad(shape), "b": NodeLoad(shape)})
    assert [item.node for item in found] == ["a", "b"]


def test_avoided_machines_are_a_last_resort():
    shape = NodeShape(cpus=4)
    loads = {"a": NodeLoad(shape), "b": NodeLoad(shape)}
    assert place(Resources(), loads, avoid=["a"])[0].node == "b"
    assert place(Resources(), {"a": NodeLoad(shape)}, avoid=["a"])[0].node == "a"


@pytest.mark.parametrize(
    ("kind", "attempt", "retry", "uses_retry", "exclusive"),
    [
        (FailureKind.NODE_LOST, Attempt(retries_used=1), True, False, False),
        (FailureKind.TRANSFER, Attempt(retries_used=1), True, False, False),
        (FailureKind.GPU_MEMORY, Attempt(was_sharing_gpu=True), True, True, True),
        (FailureKind.GPU_MEMORY, Attempt(was_sharing_gpu=False), False, False, False),
        (FailureKind.TIMEOUT, Attempt(new_checkpoint=True), True, True, False),
        (FailureKind.TIMEOUT, Attempt(new_checkpoint=False), False, False, False),
        (FailureKind.USER_ERROR, Attempt(), False, False, False),
    ],
)
def test_the_retry_table(kind, attempt, retry, uses_retry, exclusive):
    decision = decide(kind, attempt)
    assert (decision.retry, decision.uses_retry, decision.exclusive) == (
        retry,
        uses_retry,
        exclusive,
    )


LEASE = Lease(length="1h", renew=True, max_budget_usd=10.0, max_hourly_usd_per_node=1.0)


def step(spent_usd, seconds_left, *, lease=LEASE, warned=False):
    return next_action(
        lease,
        spent_usd=spent_usd,
        nodes=2,
        seconds_left=seconds_left,
        drain_seconds=120,
        warned=warned,
    )


def test_budget_steps():
    assert step(1.0, 3000) is BudgetAction.CONTINUE
    assert step(1.0, 600) is BudgetAction.RENEW
    assert step(8.5, 3000) is BudgetAction.WARN
    assert step(8.5, 3000, warned=True) is BudgetAction.CONTINUE
    assert step(8.5, 60) is BudgetAction.DRAIN
    assert step(9.99, 3000) is BudgetAction.DRAIN


def test_a_machine_bills_until_its_release_is_confirmed():
    assert spent([Billed(3600.0, 0.0), Billed(3600.0, 0.0, 10.0)], now=100.0) == 110.0


def test_a_target_over_budget_is_rejected_when_read():
    with pytest.raises(ValidationError, match="over the"):
        Target.model_validate(
            {
                "backend": "runpod",
                "nodes": 6,
                "lease": {"length": "3h", "max_budget_usd": 20, "max_hourly_usd_per_node": 1.39},
            }
        )
