"""Whole studies through the Runpod adapter, against a pretend Runpod with real agents."""

import time

import pytest
from fakes.runpod import FakeRunpod

from sendit.adapters.agent.remote import Installer
from sendit.adapters.http import ApiError, JsonApi
from sendit.adapters.providers.runpod import RunpodProvider
from sendit.domain.target import Target
from sendit.ports.nodes import NodeRequest, NotCreatedError

LEASE = {"length": "1h", "max_budget_usd": 60.0, "max_hourly_usd_per_gpu": 1.5}
SIX = {"backend": "runpod", "total_gpus": 6, "node": {"gpu": "RTX5090"}, "lease": LEASE}
TWO = {
    "backend": "runpod",
    "nodes": 2,
    "node": {"gpu": "RTX5090", "gpus": 1},
    "lease": {"length": "1h", "max_budget_usd": 60.0, "max_hourly_usd_per_node": 1.5},
}


@pytest.fixture
def cloud(tmp_path):
    made = []

    def build(**options):
        fake = FakeRunpod(tmp_path / f"cloud{len(made)}", **options)
        made.append(fake)
        installer = Installer(retry_every=0.3)
        provider = RunpodProvider(
            "test-key",
            tmp_path / "state",
            endpoint=fake.url,
            ssh=str(fake.ssh),
            installer=installer,
            patience=0.01,
        )
        return fake, provider

    yield build
    for fake in made:
        fake.close()


def test_a_study_runs_and_leaves_no_pod_behind(cloud, bench):
    fake, provider = cloud(stock={1: 9})
    b = bench(provider=provider, shared=False)
    run = b.finish(b.submit(target=TWO))
    assert run.outcome == "done", b.describe()
    assert len(fake.pods) == 2 and not fake.running(), b.describe()[run.id]
    assert all(n.hourly_usd == 1.39 for n in run.nodes.values())
    body = next(call[2] for call in fake.calls if call[0] == "POST")
    assert body["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert "test-key" not in str(body)


def test_when_single_gpu_pods_are_sold_out_one_big_pod_does_the_job(cloud, bench, project):
    project.edit("seeds = [1, 2]", "seeds = [1, 2, 3, 4, 5, 6]")
    project.edit(
        'timeout = "60s"\n\n[[stages]]', 'timeout = "60s"\nresources = { gpus = 1 }\n\n[[stages]]'
    )
    fake, provider = cloud(stock={6: 1})
    b = bench(provider=provider, shared=False)
    run = b.finish(b.submit(target={**SIX, "shapes": ["6x1", "2x3", "1x6"]}))
    assert run.outcome == "done", b.describe()
    assert [pod["cost"] for pod in fake.pods.values()] == [pytest.approx(6 * 1.39)]


def test_a_pod_deletes_itself_when_the_coordinator_never_comes_back(cloud, bench):
    fake, provider = cloud(stock={1: 9})
    b = bench(provider=provider, shared=False)
    run_id = b.submit(target=TWO)
    b.until(lambda: len(b.coordinator._keepers[run_id]._usable()) == 2)
    for session in b.coordinator._keepers[run_id]._sessions.values():
        session.do("renew", {"seconds": 1})
    time.sleep(0.5)
    b.coordinator.close()
    deadline = time.monotonic() + 15
    while fake.running() and time.monotonic() < deadline:
        time.sleep(0.2)
        with fake.lock:
            fake.refresh()
    assert not fake.running()
    b.coordinator = b.start()


def request(name, **target):
    raw = Target.parse({**TWO, **target})
    return NodeRequest(names=(name,), owner="t", run="r", target=raw, lease_seconds=600)


def test_asking_twice_never_makes_a_second_pod(cloud):
    fake, provider = cloud(stock={1: 9})
    provider.request(request("sendit-t-a"))
    provider.request(request("sendit-t-a"))
    assert len(fake.pods) == 1
    assert [r.name for r in provider.list_owned("sendit-t-")] == ["sendit-t-a"]
    assert provider.list_owned("sendit-other-") == []


def test_a_busy_answer_is_tried_again_and_a_refusal_is_not(cloud):
    fake, provider = cloud(stock={1: 9})
    fake.failures = [(429, "slow down"), (503, "busy")]
    provider.request(request("sendit-t-a"))
    assert len(fake.pods) == 1
    fake.failures = [(403, "not allowed"), (403, "not allowed")]
    with pytest.raises(ApiError, match="not allowed"):
        provider.list_owned("sendit-")
    assert len(fake.failures) == 1


def test_one_refused_pod_does_not_waste_the_others(cloud, bench):
    fake, provider = cloud(stock={1: 9})
    b = bench(provider=provider, shared=False)
    original, refused = fake.create, []

    def create(body, key):
        if not refused:
            refused.append(body["name"])
            return 403, {"detail": "not today"}
        return original(body, key)

    fake.create = create
    run = b.finish(b.submit(target=TWO))
    assert run.outcome == "done"
    assert len(fake.pods) == 2
    assert "not today" in run.nodes[refused[0]].reason


def test_sold_out_and_a_real_mistake_are_told_apart(cloud):
    fake, provider = cloud(stock={})
    with pytest.raises(NotCreatedError) as caught:
        provider.request(request("sendit-t-a"))
    assert "no longer any instances" in caught.value.sold_out["sendit-t-a"]
    assert not caught.value.refused
    with pytest.raises(ApiError, match="unknown fields"):
        provider._api.call("POST", "/pods", {"name": "x", "gpu": {}, "bad": 1})
    assert not fake.pods


def test_prices_and_stock_are_reported_per_size(cloud):
    _, provider = cloud(stock={6: 1})
    offers = provider.offers(Target.parse({**SIX, "shapes": ["6x1", "1x6"]}))
    assert [(o.gpus, o.hourly_usd, o.stock) for o in offers] == [
        (1, 1.39, "none"),
        (6, pytest.approx(8.34), "high"),
    ]


def test_a_wrong_key_is_reported_without_showing_it(cloud, tmp_path):
    fake, _ = cloud()
    provider = RunpodProvider("secret-key-123", tmp_path / "s", endpoint=fake.url)
    with pytest.raises(ApiError) as caught:
        provider.list_owned("sendit-")
    assert caught.value.status == 401 and "secret-key" not in str(caught.value)
    with pytest.raises(ValueError, match="must use https"):
        JsonApi("http://api.example.com", {})
