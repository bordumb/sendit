"""The Fly.io host and provider, against a pretend Fly.io."""

import json
import time

import pytest
from fakes.fly import FakeFly, cached_unpacked_app
from fakes.s3 import KEYS, FakeS3
from test_hosts import ask, running, slow_runner, wait_for_ledger_copy

from sendit.adapters import images
from sendit.adapters.agent.remote import Installer
from sendit.adapters.fly import until as fly_until
from sendit.adapters.home import Home
from sendit.adapters.private import PrivateCopies
from sendit.adapters.providers.fly import FlyProvider
from sendit.domain.target import Target
from sendit.ports.nodes import NodeRequest, NotCreatedError

SETTINGS = """
owner = "me"
[coordinator]
host = "fly"
credential = "env:FLY_KEY"
[coordinator.options]
endpoint = "{fly}"
url = "{public}"
pause = 0.01
processor = "arm64"
[store]
url = "s3://bucket/lab"
endpoint = "{store}"
credential = "env:STORE_KEY"
[providers.fly]
credential = "env:FLY_KEY"
[providers.fly.options]
app = "me-jobs"
endpoint = "{fly}"
fly = "{cli}"
pause = 0.01
"""
TARGET = """
backend = "fly"
nodes = 2
[node]
size = "performance-2x"
[lease]
length = "1h"
max_budget_usd = 1.0
max_hourly_usd_per_node = 0.1
"""
APP = "sendit-me-project"


@pytest.fixture(scope="session")
def packed_app(tmp_path_factory):
    return cached_unpacked_app(tmp_path_factory.mktemp("sendit-app"))


@pytest.fixture
def fly(project, tmp_path, monkeypatch, packed_app):
    # The pretend machines run on this computer, so they get this computer's agent.
    from sendit.adapters.hosts import fly as host

    pkg, app_dir = packed_app
    monkeypatch.setattr(host, "build_package", lambda system, machine: pkg)
    monkeypatch.setattr(host, "find_digest", lambda image: None)
    monkeypatch.setattr(
        host, "until", lambda check, patience, every: fly_until(check, patience, min(every, 0.05))
    )
    monkeypatch.setattr(images, "find_digest", lambda image: None)
    monkeypatch.chdir(project.root)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("FLY_KEY", "fly-token")
    monkeypatch.setenv("STORE_KEY", f"{KEYS.access}:{KEYS.secret}")
    store = FakeS3()
    fake = FakeFly(tmp_path / "fly", app_cache={pkg.sha256[:16]: app_dir})
    fake.store = store
    text = SETTINGS.format(fly=fake.url, public=fake.public_url, store=store.url, cli=fake.cli)
    (project.root / "sendit.toml").write_text(text)
    (project.root / "targets").mkdir()
    (project.root / "targets/cpu.toml").write_text(TARGET)
    yield fake
    fake.close()
    store.close()


def test_a_study_on_fly_with_its_coordinator_on_fly(fly, capsys):
    code, found = ask(capsys, "coordinator", "up", "--yes")
    assert code == 0 and found["state"] == "running", found
    app = fly.apps[APP]
    (machine,) = app["machines"].values()
    service = machine["config"]["services"][0]
    assert service["autostop"] == "off" and service["autostart"] is False
    assert {item["shared"] for item in app["ips"]} == {True, False}
    told = json.dumps(machine["config"])
    assert "fly-token" not in told and KEYS.secret not in told, "secrets stay out of the config"
    count = len(fly.calls)
    assert ask(capsys, "coordinator", "up", "--yes")[0] == 0
    assert not [c for c in fly.calls[count:] if c[0] == "POST" and not c[1].endswith("/exec")]
    code, status = ask(capsys, "run", "--target", "cpu", "--max-usd", "1")
    assert code == 0 and status["outcome"] == "done", status
    assert 0 < status["spent_usd"] < 0.1
    assert not fly.apps["me-jobs"]["machines"], "job machines are gone"
    fly.apps[APP]["machines"][machine["id"]]["config"]["services"][0]["autostop"] = "stop"
    assert "automatic stop" in ask(capsys, "coordinator", "status")[1]["warnings"][0]
    code, found = ask(capsys, "coordinator", "down", "--yes")
    assert code == 0 and found["state"] == "missing" and APP not in fly.apps


def test_a_dead_fly_server_mid_run_loses_nothing(fly, project, capsys, tmp_path):
    gate = tmp_path / "release"
    project.runner.write_text(slow_runner(gate))
    ask(capsys, "coordinator", "up", "--yes")
    code, started = ask(capsys, "run", "--target", "cpu", "--detach", "--max-usd", "1")
    assert code == 0, started
    running(capsys, started["run"], 2)
    wait_for_ledger_copy(fly.store, started["run"])
    fly.lose_server(APP)
    code, found = ask(capsys, "coordinator", "up", "--yes")
    assert code == 0, found
    gate.touch()
    code, status = ask(capsys, "attach", started["run"])
    assert code == 0 and status["outcome"] == "done", status
    assert {job["attempt"] for job in status["job_list"]} == {1}


def provider(fly, tmp_path, **options):
    return FlyProvider("fly-token", tmp_path / "state", endpoint=fly.url, fly=str(fly.cli),
                       pause=0.0, patience=0.01, **options)  # fmt: skip


def test_names_sizes_and_prices(pretend, tmp_path):
    with pytest.raises(ValueError, match="choose an app"):
        provider(pretend, tmp_path)
    here = provider(pretend, tmp_path, app="me-jobs")

    def offer(region=None, **node):
        return here.offers(Target.parse({"backend": "fly", "region": region, "node": node}))[0]

    assert offer(size="performance-16x").hourly_usd == 0.7334
    assert offer(size="performance-cpu-1x", region="lhr").hourly_usd == round(0.0458 * 1.135, 4)
    assert offer(size="shared-1x", region="syd").hourly_usd is None
    assert offer(cpus=3).shape.cpus == 4
    assert offer(cpus=2, memory_gb=6.0).shape.memory_gb == 6.0
    with pytest.raises(ValueError, match="2 GB at most, not 3 GB"):
        offer(size="shared-1x", memory_gb=3.0)
    with pytest.raises(ValueError, match="no GPUs"):
        offer(gpu="A100", gpus=1)
    with pytest.raises(ValueError, match="Known: shared-1x"):
        offer(size="huge")


def test_an_app_name_somebody_else_has_is_explained(pretend, tmp_path):
    pretend.apps["me-jobs"] = {"stranger": True}
    here = provider(pretend, tmp_path, app="me-jobs")
    with pytest.raises(ValueError, match="somebody else"):
        here._api.ensure_app("me-jobs", "personal")


CPU = {
    "backend": "fly",
    "nodes": 2,
    "node": {"size": "performance-1x"},
    "lease": {"length": "1h", "max_budget_usd": 1.0, "max_hourly_usd_per_node": 0.1},
}


def order(name):
    target = Target.parse({**CPU, "nodes": 1})
    return NodeRequest(names=(name,), owner="t", run="r1", target=target, lease_seconds=600)


@pytest.fixture
def pretend(tmp_path):
    fake = FakeFly(tmp_path / "fly")
    yield fake
    fake.close()


def test_a_fly_machine_ends_itself_when_the_coordinator_never_comes_back(pretend, bench, tmp_path):
    here = provider(pretend, tmp_path, app="me-jobs", installer=Installer(retry_every=0.3))
    b = bench(provider=here, shared=False)
    run_id = b.submit(target=CPU)
    b.until(lambda: len(b.coordinator._keepers[run_id]._usable()) == 2)
    for session in b.coordinator._keepers[run_id]._sessions.values():
        session.do("renew", {"seconds": 1})
    time.sleep(0.5)
    b.coordinator.close()
    deadline = time.monotonic() + 20
    machines = pretend.apps["me-jobs"]["machines"]
    while machines and time.monotonic() < deadline:
        time.sleep(0.05)
        with pretend.lock:
            for machine in list(machines.values()):
                pretend.refresh(pretend.apps["me-jobs"], machine)
    assert not machines
    b.coordinator = b.start()


def test_asking_fly_twice_never_makes_a_second_machine(pretend, tmp_path):
    here = provider(pretend, tmp_path, app="me-jobs")
    here.request(order("sendit-t-a"))
    here.request(order("sendit-t-a"))
    assert [report.name for report in here.list_owned("sendit-t-")] == ["sendit-t-a"]
    here.release(["sendit-t-a"])
    here.release(["sendit-t-a"])
    assert here.list_owned("sendit-t-") == []


def test_a_full_fly_region_is_sold_out_and_not_an_error(pretend, tmp_path):
    here = provider(pretend, tmp_path, app="me-jobs")
    pretend.stock = 0
    with pytest.raises(NotCreatedError) as caught:
        here.request(order("sendit-t-a"))
    assert "candidate host" in caught.value.sold_out["sendit-t-a"] and not caught.value.refused


def test_the_fly_token_is_private_and_never_copied(pretend, tmp_path):
    home = Home(tmp_path / "home")
    provider(pretend, home.providers / "fly", app="me-jobs")
    (home.providers / "fly/other").write_text("x")
    (token,) = home.providers.rglob("token")
    assert token.stat().st_mode & 0o077 == 0
    found = PrivateCopies(home, blobs=None, epoch=1)._files()
    assert token not in found and [p.name for p in found] == ["other"]
