"""Sold-out machines, modelled on what Runpod did: 6 x 1 refused three times, 1 x 6 at once."""

import pytest

from sendit.adapters.providers.local import LocalProvider
from sendit.application.coordinator import RefusedError, Settings
from sendit.domain.ledger import EntryType
from sendit.ports.nodes import NoStockError

QUICK = Settings(owner="t", poll_seconds=0.2, dead_after=3.0, release_every=1.0, stock_retry=0.5)


class Shop(LocalProvider):
    """Pretend GPU machines with limited stock per size."""

    def __init__(self, project, stock):
        super().__init__(project.root / "home/nodes", project.root / "home/store")
        self.stock = stock
        self.asked = []
        self.smi = project.root / "smi"

    def request(self, request):
        gpus = request.target.node.gpus
        self.asked.append((len(request.names), gpus))
        rows = "\n".join(f"{n}, Fake A100, 81920, 100, 0, 1.0" for n in range(gpus))
        smi = self.smi.with_name(f"smi-{gpus}")
        smi.write_text(f'#!/bin/sh\ncase "$1" in --query-gpu*) echo "{rows}" ;; esac\n')
        smi.chmod(0o755)
        here = self.stock.get(gpus, 0)
        found, refused = request.names[:here], request.names[here:]
        self.stock[gpus] = here - len(found)
        options = {
            "agent_env": {
                "SENDIT_NVIDIA_SMI": str(smi),
                "SENDIT_FAKE_CPUS": str(max(gpus, 8)),
            }
        }
        target = request.target.model_copy(update={"options": options})
        super().request(request.model_copy(update={"names": found, "target": target}))
        if refused:
            raise NoStockError(refused, f"no {gpus}-GPU machines")


TARGET = {"total_gpus": 6, "node": {"gpu": "A100"}, "shapes": ["6x1", "2x3", "1x6"]}


@pytest.fixture
def shop(bench, project):
    project.edit("seeds = [1, 2]", "seeds = [1, 2, 3, 4, 5, 6]")
    project.edit(
        'timeout = "60s"\n\n[[stages]]', 'timeout = "60s"\nresources = { gpus = 1 }\n\n[[stages]]'
    )

    def build(stock):
        provider = Shop(project, stock)
        return bench(provider=provider, settings=QUICK), provider

    return build


def test_the_next_shape_is_used_when_the_first_is_sold_out(shop):
    b, provider = shop({6: 1})
    run = b.finish(b.submit(target=TARGET))
    assert run.outcome == "done"
    assert provider.asked == [(6, 1), (2, 3), (1, 6)]
    real = [n for n in run.nodes.values() if not n.no_stock]
    assert [n.gpus for n in real] == [6]
    starts = list(b.ledger.entries(run=run.id, types=[EntryType.ATTEMPT_STARTED]))
    gpus = {tuple(p["gpus"]) for e in starts for p in e.data["places"] if p["gpus"]}
    assert gpus == {(0,), (1,), (2,), (3,), (4,), (5,)}


def test_work_starts_with_part_of_the_gpus_and_a_mix_of_sizes(shop):
    b, provider = shop({1: 2, 3: 1})
    run = b.finish(b.submit(target=TARGET))
    assert run.outcome == "done"
    assert sorted(n.gpus for n in run.nodes.values() if not n.no_stock)[-1] == 3
    assert run.requested() <= 6


def test_stock_that_arrives_later_is_picked_up(shop):
    b, provider = shop({})
    run_id = b.submit(target=TARGET)
    b.until(lambda: len(provider.asked) >= 3)
    b.until(lambda: "nothing in stock" in b.coordinator.note(run_id))
    provider.stock[3] = 2
    assert b.finish(run_id).outcome == "done"


def test_it_gives_up_with_a_reason_and_no_bill(shop):
    lease = {"length": "1h", "max_budget_usd": 100, "max_hourly_usd_per_gpu": 3.0}
    b, _ = shop({})
    run = b.finish(b.submit(target={**TARGET, "wait_for_stock": 1, "lease": lease}))
    assert run.outcome == "stopped"
    assert "nothing in stock (A100 with 1, 3, 6 GPUs) for 1s" in run.draining
    assert run.spent(1e12) == 0.0


def test_being_sold_out_uses_no_replacements(shop):
    b, provider = shop({})
    run_id = b.submit(target={**TARGET, "max_replacements": 0})
    b.until(lambda: len(provider.asked) >= 7)
    provider.stock[6] = 1
    assert b.finish(run_id).outcome == "done"


def test_shapes_too_small_for_a_job_are_skipped_or_refused(shop, project):
    project.edit("resources = { gpus = 1 }", "resources = { gpus = 3 }")
    b, provider = shop({1: 6, 3: 2, 6: 1})
    assert b.finish(b.submit(target=TARGET)).outcome == "done"
    assert provider.asked == [(2, 3)]
    with pytest.raises(RefusedError, match="none of this target's shapes"):
        b.submit(target={**TARGET, "shapes": ["6x1"]}, seeds=(1,))
