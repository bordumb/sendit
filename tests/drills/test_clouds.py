"""Whole studies through the AWS, Slurm and Kubernetes adapters, against pretend ones."""

import json
import time

import pytest
from fakes.aws import FakeAws
from fakes.kubectl import FakeCluster
from fakes.slurm import FakeSlurm

from sendit.adapters.agent.remote import Installer
from sendit.adapters.aws.api import AwsError, flatten
from sendit.adapters.aws.signing import Keys
from sendit.adapters.providers.aws import AwsProvider, _processor_type
from sendit.adapters.providers.kubernetes import KubernetesProvider
from sendit.adapters.providers.slurm import SlurmProvider
from sendit.domain.study import Environment
from sendit.domain.target import Target
from sendit.ports.nodes import NodeRequest, NodeState, NotCreatedError

PAID = {"length": "1h", "max_budget_usd": 60.0, "max_hourly_usd_per_node": 1.5}
FREE = {"length": "1h", "max_budget_usd": 1.0, "max_hourly_usd_per_node": 0.0}


def request(name, environment=None, **target):
    raw = Target.parse(target)
    chosen = environment or Environment()
    return NodeRequest(
        names=(name,), owner="t", run="r", target=raw, lease_seconds=600, environment=chosen
    )


# AWS


@pytest.fixture
def aws(tmp_path, monkeypatch):
    made = []

    def build(role=None, **options):
        fake = FakeAws(tmp_path / "aws", monkeypatch, **options)
        made.append(fake)
        provider = AwsProvider(
            lambda: Keys("TEST", "secret-value"),
            tmp_path / "state",
            endpoint=fake.url,
            ssh=str(fake.ssh),
            scheduler_role=role,
            installer=Installer(retry_every=0.3),
            patience=0.01,
        )
        return fake, provider

    yield build
    for fake in made:
        fake.close()


EC2 = {
    "backend": "aws",
    "nodes": 2,
    "node": {"cpus": 4},
    "lease": PAID,
    "options": {"security_groups": ["sg-9"]},
}


def test_a_study_runs_on_ec2_and_leaves_nothing_behind(aws, bench):
    fake, provider = aws(role="arn:aws:iam::1:role/timer")
    b = bench(provider=provider, shared=False)
    run_id = b.submit(target=EC2)
    b.until(lambda: len(fake.schedules) == 2)
    schedule = next(iter(fake.schedules.values()))
    assert json.loads(schedule["Target"]["Input"])["InstanceIds"][0] in fake.instances
    run = b.finish(run_id)
    assert run.outcome == "done", b.describe()
    assert len(fake.instances) == 2 and not fake.running() and not fake.schedules
    fields = next(call[1] for call in fake.calls if call[0] == "RunInstances")
    assert fields["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert fields["InstanceType"] == "c7i.xlarge"
    assert "secret-value" not in str(fake.calls)


def test_an_instance_ends_itself_when_the_coordinator_never_comes_back(aws, bench):
    fake, provider = aws()
    b = bench(provider=provider, shared=False)
    run_id = b.submit(target=EC2)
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


def test_a_spot_instance_that_is_taken_away_is_replaced(aws, bench):
    fake, provider = aws()
    b = bench(provider=provider, shared=False)
    run_id = b.submit(target={**EC2, "spot": True})
    b.until(lambda: len(b.coordinator._keepers[run_id]._usable()) == 2)
    with fake.lock:
        fake.end(fake.running()[0])
    run = b.finish(run_id)
    assert run.outcome == "done", b.describe()
    fields = next(call[1] for call in fake.calls if call[0] == "RunInstances")
    assert fields["InstanceMarketOptions.SpotOptions.MaxPrice"] == "1.5000"


def test_asking_ec2_twice_never_makes_a_second_instance(aws):
    fake, provider = aws()
    one = request("sendit-t-a", **{**EC2, "nodes": 1})
    provider.request(one)
    provider.request(one)
    provider.request(request("sendit-t-b", **{**EC2, "nodes": 1}))
    assert len(fake.instances) == 2
    # The answer comes in pages of one, so this also reads every page.
    assert {r.name for r in provider.list_owned("sendit-t-")} == {"sendit-t-a", "sendit-t-b"}
    assert provider.list_owned("sendit-x-") == []
    provider.release(["sendit-t-a", "sendit-t-b"])
    assert provider.list_owned("sendit-t-") == []


def test_a_full_zone_is_skipped_and_a_real_mistake_is_not_hidden(aws):
    fake, provider = aws(zones={"subnet-full": 0})
    options = {"security_groups": ["sg-9"], "subnets": ["subnet-full", "subnet-free"]}
    provider.request(request("sendit-t-a", **{**EC2, "options": options}))
    assert len(fake.running()) == 1
    options["subnets"] = ["subnet-full"]
    with pytest.raises(NotCreatedError) as caught:
        provider.request(request("sendit-t-b", **{**EC2, "options": options}))
    assert "Capacity" in caught.value.sold_out["sendit-t-b"] and not caught.value.refused
    fake.failures = [("RunInstances", 403, "UnauthorizedOperation")]
    with pytest.raises(NotCreatedError) as caught:
        provider.request(request("sendit-t-c", **EC2))
    assert "Unauthorized" in caught.value.refused["sendit-t-c"]


def test_ec2_without_its_timer_is_not_kept(aws):
    fake, provider = aws(role="arn:role")
    original = provider._api.rest

    def rest(service, method, path, body=None):
        if method == "POST":
            raise AwsError("ValidationException", "the role cannot be used")
        return original(service, method, path, body)

    provider._api.rest = rest
    with pytest.raises(NotCreatedError, match="role cannot be used"):
        provider.request(request("sendit-t-a", **EC2))
    assert len(fake.instances) == 1 and not fake.running()


def test_ssh_is_never_opened_without_being_told_to_whom(aws):
    fake, provider = aws()
    with pytest.raises(ValueError, match="ssh_from"):
        provider.request(request("sendit-t-a", **{**EC2, "options": {}}))
    options = {"ssh_from": "203.0.113.7/32"}
    provider.request(request("sendit-t-a", **{**EC2, "options": options}))
    provider.request(request("sendit-t-b", **{**EC2, "options": options}))
    assert len(fake.groups["sg-1"]) == 2
    assert "203.0.113.7/32" in str(fake.groups) and "0.0.0.0/0" not in str(fake.groups)


def test_ec2_prices_and_sizes(aws):
    _, provider = aws()
    lease = {"length": "1h", "max_budget_usd": 99.0, "max_hourly_usd_per_gpu": 5.0}
    raw = {"backend": "aws", "total_gpus": 8, "node": {"gpu": "A10G"}, "lease": lease}
    raw["shapes"] = ["8x1", "4x2"]
    offers = provider.offers(Target.parse(raw))
    assert [(o.gpus, o.hourly_usd, o.stock) for o in offers] == [
        (1, 1.2, "unknown"),
        (2, None, "none"),
    ]
    spot = provider.offers(Target.parse({**raw, "spot": True}))
    assert spot[0].hourly_usd == 0.5
    assert _processor_type(3, 20) == "r7i.xlarge"
    assert _processor_type(500, 1) is None


def test_ec2_fields_are_numbered_from_one():
    assert flatten({"A": [{"B": True}, {"B": [2]}], "C": None}) == {"A.1.B": "true", "A.2.B.1": "2"}


# Slurm


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    (tmp_path / "scratch").mkdir()
    fake = FakeSlurm(tmp_path, monkeypatch)
    provider = SlurmProvider(None, tmp_path / "state")
    yield fake, provider
    provider.release([job["name"] for job in fake.jobs()])


def queued(tmp_path, **more):
    options = {"partition": "gpu", "scratch": str(tmp_path / "scratch"), **more}
    return {"backend": "slurm", "nodes": 2, "node": {"cpus": 1}, "options": options}


def test_a_study_runs_in_a_queue_and_leaves_it_empty(slurm, bench, tmp_path):
    fake, provider = slurm
    b = bench(provider=provider, shared=False)
    run = b.finish(b.submit(target=queued(tmp_path)))
    assert run.outcome == "done", b.describe()
    assert not fake.jobs()
    b.until(lambda: not list((tmp_path / "scratch").iterdir()))
    calls = [json.loads(line) for line in (fake.root / "calls").read_text().splitlines()]
    words = next(call for call in calls if call[0] == "sbatch")
    assert "--partition=gpu" in words and "--no-requeue" in words
    assert "--time=1440" in words


def test_a_queue_job_that_ends_early_is_replaced(slurm, bench, tmp_path):
    fake, provider = slurm
    b = bench(provider=provider, shared=False)
    run_id = b.submit(target=queued(tmp_path))
    b.until(lambda: len(b.coordinator._keepers[run_id]._usable()) == 2)
    provider._reach().run("scancel --full $(squeue -h --me -o %i | head -1)")
    assert b.finish(run_id).outcome == "done", b.describe()


def test_waiting_in_line_is_not_a_failure(slurm, tmp_path):
    fake, provider = slurm
    (fake.root / "busy").touch()
    target = {**queued(tmp_path), "node": {"gpu": "H100", "gpus": 2}, "lease": FREE}
    provider.request(request("sendit-t-a", **target))
    provider.request(request("sendit-t-a", **target))
    (job,) = fake.jobs()
    assert job["options"]["gpus-per-node"] == "h100:2"
    assert int(job["options"]["time"]) >= 10
    report = provider.describe(["sendit-t-a"])["sendit-t-a"]
    assert report.state is NodeState.PENDING and "Resources" in report.detail
    assert [r.name for r in provider.list_owned("sendit-t-")] == ["sendit-t-a"]
    provider.release(["sendit-t-a"])
    assert provider.describe(["sendit-t-a"]) == {}


def test_slurm_limits_and_mistakes_are_told_apart(slurm, tmp_path):
    fake, provider = slurm
    (fake.root / "full").touch()
    with pytest.raises(NotCreatedError) as caught:
        provider.request(request("sendit-t-a", **queued(tmp_path)))
    assert caught.value.sold_out
    (fake.root / "full").unlink()
    wrong = {**queued(tmp_path, gpu_type="gpu:none"), "node": {"gpu": "H100", "gpus": 1}}
    with pytest.raises(NotCreatedError) as caught:
        provider.request(request("sendit-t-a", **wrong))
    assert "Invalid generic resource" in caught.value.refused["sendit-t-a"]


# Kubernetes


@pytest.fixture
def cluster(tmp_path):
    fake = FakeCluster(tmp_path)
    installer = Installer(retry_every=0.3)
    yield (
        fake,
        KubernetesProvider(tmp_path / "s", kubectl=str(fake.kubectl), installer=installer),
    )
    fake.close()


PODS = {"backend": "kubernetes", "nodes": 2, "node": {"cpus": 1, "memory_gb": 1}}


def test_a_study_runs_in_a_cluster_and_deletes_its_jobs(cluster, bench):
    fake, provider = cluster
    b = bench(provider=provider, shared=False)
    run = b.finish(b.submit(target=PODS))
    assert run.outcome == "done", b.describe()
    assert not fake.jobs() and len(list(fake.root.glob("deleted-*"))) == 2


def test_a_job_has_a_deadline_and_cannot_talk_to_the_cluster(cluster):
    fake, provider = cluster
    gpu = {"gpu": "H100", "gpus": 2, "cpus": 8, "memory_gb": 32}
    with pytest.raises(ValueError, match="gpu_product"):
        provider.request(request("sendit-t-a", backend="kubernetes", node=gpu, lease=PAID))
    options = {"gpu_product": "NVIDIA-H100-80GB-HBM3", "tolerations": [{"operator": "Exists"}]}
    for _ in range(2):
        provider.request(
            request("sendit-t-a", backend="kubernetes", node=gpu, lease=PAID, options=options)
        )
    (job,) = fake.jobs()
    assert job["spec"]["activeDeadlineSeconds"] == 900 and job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"}
    assert pod["containers"][0]["resources"]["limits"] == {"nvidia.com/gpu": "2"}
    assert [r.name for r in provider.list_owned("sendit-t-")] == ["sendit-t-a"]


def test_a_cluster_quota_waits_and_a_bad_image_fails(cluster):
    fake, provider = cluster
    (fake.root / "quota").touch()
    with pytest.raises(NotCreatedError) as caught:
        provider.request(request("sendit-t-a", **PODS))
    assert caught.value.sold_out
    (fake.root / "quota").unlink()
    (fake.root / "bad-image").touch()
    provider.request(request("sendit-t-a", Environment(image="nope"), **PODS))
    report = provider.describe(["sendit-t-a"])["sendit-t-a"]
    assert report.state is NodeState.FAILED and "Back-off" in report.detail
