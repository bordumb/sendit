"""The command line, the HTTP door and permissions, with real processes."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest
from fakes.aws import stop_agent
from fakes.runpod import FakeRunpod

from sendit.adapters.api.client import CoordinatorError
from sendit.adapters.cli.app import run
from sendit.adapters.client import Client, Study
from sendit.adapters.config import load_settings
from sendit.adapters.daemon import Daemon, Pace
from sendit.adapters.home import Home
from sendit.application.compiler import Selection
from sendit.domain.access import Grant
from sendit.domain.ledger import EntryType
from sendit.domain.target import Target

LOCAL = Target(backend="local")


@pytest.fixture
def here(project, monkeypatch):
    """A project folder whose background coordinator is stopped afterwards."""
    monkeypatch.chdir(project.root)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(project.root / "config"))
    (project.root / "sendit.toml").write_text("")
    yield project
    door = Home(project.root / ".sendit").read_door()
    if door:
        os.kill(door["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 10
        while Home(project.root / ".sendit").busy() and time.monotonic() < deadline:
            time.sleep(0.05)
    # Agents outlive their coordinator on purpose, so the ones left mid-run are stopped here.
    for folder in project.root.glob(".sendit/nodes/*"):
        stop_agent(folder)


def ask(capsys, *words):
    code = run([*words, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_run_then_run_again(here, capsys):
    code, first = ask(capsys, "run")
    assert code == 0 and first["outcome"] == "done"
    code, plan = ask(capsys, "plan")
    assert code == 0 and len(plan["done"]) == 4 == len(plan["jobs"])
    code, again = ask(capsys, "run")
    assert again["reused"] == 4 and again["run"] != first["run"]
    code, listed = ask(capsys, "status", "--all")
    assert [item["run"] for item in listed] == [again["run"], first["run"]]


def test_the_same_request_twice_starts_one_run(here, capsys):
    words = ("run", "--detach", "--request-id", "abc")
    assert ask(capsys, *words)[1]["run"] == ask(capsys, *words)[1]["run"]
    assert len(ask(capsys, "status", "--all")[1]) == 1


def test_a_failed_job_gives_exit_code_one_and_its_traceback(here, capsys):
    here.runner.write_text("def run_stage(ctx):\n    raise RuntimeError('bad idea')\n")
    assert run(["run"]) == 1
    text = capsys.readouterr().out
    assert "bad idea" in text and "Traceback" in text


def test_killing_the_client_and_the_coordinator_loses_nothing(here, capsys):
    here.runner.write_text(
        "import time\ndef run_stage(ctx):\n    time.sleep(2)\n"
        "    open('weights.json', 'w').write('{}')\n    return {'ok': 1}\n"
    )
    command = [sys.executable, "-c", "from sendit.adapters.cli.app import main; main()", "run"]
    client = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    for line in client.stdout:
        if "running" in line:
            break
    client.kill()
    client.wait()
    home = Home(here.root / ".sendit")
    os.kill(home.read_door()["pid"], signal.SIGKILL)
    code, status = ask(capsys, "attach")
    assert code == 0 and status["outcome"] == "done"
    assert {job["attempt"] for job in status["job_list"]} == {1}


def test_a_pasted_credential_is_refused_with_advice(here, capsys):
    text = '[coordinator]\nurl = "https://x.test"\ncredential = "sk-12345"\n'
    (here.root / "sendit.toml").write_text(text)
    assert run(["status"]) == 2
    shown = capsys.readouterr().err
    assert "env:NAME" in shown and "sk-12345" not in shown


@pytest.fixture
def door(project, tmp_path):
    """A coordinator somebody else runs, and a way to make clients for it."""
    (project.root / "sendit.toml").write_text("")
    made = []

    def start(settings="", **options):
        folder = tmp_path / f"server{len(made)}"
        folder.mkdir()
        (folder / "sendit.toml").write_text(settings)
        daemon = Daemon(
            Home(folder / "home"),
            load_settings(folder).values,
            "boss",
            pace=options.pop("pace", Pace(poll=0.1, reap=3600)),
            admin_token="admin-token",
            **options,
        )
        daemon.start()
        made.append(daemon)
        return daemon

    yield start
    for daemon in made:
        daemon.stop()


def visitor(daemon, project, monkeypatch, **grant):
    """Connect the way a new teammate would: an address, a token, and nothing else."""
    token = daemon.service.add_grant(Grant(**grant))
    monkeypatch.setenv("VISITOR_TOKEN", token)
    (project.root / "sendit.toml").write_text(
        f'[coordinator]\nurl = "http://127.0.0.1:{daemon.port}"\ncredential = "env:VISITOR_TOKEN"\n'
    )
    return Client(project.root)


def test_a_url_and_a_token_are_enough(door, project, monkeypatch, tmp_path):
    client = visitor(door(), project, monkeypatch, name="new-hire")
    report = client.plan(Study.load(project.study), LOCAL, Selection())
    status = client.wait(client.submit(report.submission), timeout=40)
    assert status["outcome"] == "done"
    assert status["by"]["name"] == "new-hire"
    assert client.connection.files.local_root is None
    record = client.connection.files.put_bytes(b"hello")
    client.connection.files.fetch(record.sha256, tmp_path / "back")
    assert (tmp_path / "back").read_bytes() == b"hello"


def refused(work):
    with pytest.raises(CoordinatorError) as caught:
        work()
    return caught.value


def test_a_read_only_token_can_look_and_nothing_else(door, project, monkeypatch):
    daemon = door()
    client = visitor(daemon, project, monkeypatch, name="viewer", role="read")
    assert client.call("runs") == []
    assert refused(lambda: client.connection.files.put_bytes(b"x")).kind == "forbidden"
    assert refused(lambda: client.call("cancel", run="r1")).kind == "forbidden"
    assert refused(lambda: client.call("token_list")).kind == "forbidden"
    notes = list(daemon.ledger.entries(types=[EntryType.REFUSED]))
    assert len(notes) == 3 and all(note.actor.name == "viewer" for note in notes)


def test_tokens_expire_can_be_revoked_and_are_never_stored(door, project, monkeypatch):
    daemon = door()
    client = visitor(daemon, project, monkeypatch, name="a", role="admin")
    answer = client.call("token_create", grant={"name": "ci", "expires": time.time() - 1})
    assert daemon.service.who(answer["token"]) is None
    good = client.call("token_create", grant={"name": "bot", "kind": "agent"})
    assert "approve" not in {p.value for p in daemon.service.who(good["token"]).powers}
    assert good["token"].encode() not in daemon.home.ledger.read_bytes()
    listed = {item["name"]: item["id"] for item in client.call("token_list")}
    client.call("token_revoke", id=listed["bot"])
    assert daemon.service.who(good["token"]) is None
    assert daemon.service.who("guess") is None


RUNPOD = """
[providers.runpod]
credential = "env:FAKE_KEY"
options = {{ endpoint = "{url}", ssh = "{ssh}", patience = 0.01 }}
"""
PAID = {
    "backend": "runpod",
    "nodes": 1,
    "node": {"gpu": "RTX5090", "gpus": 1},
    "lease": {"length": "1h", "max_budget_usd": 4.0, "max_hourly_usd_per_node": 2.0},
}


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "test-key")
    fake = FakeRunpod(tmp_path / "cloud", stock={1: 9})
    yield fake
    fake.close()


def test_a_token_cannot_spend_past_its_limit(door, project, monkeypatch, cloud):
    daemon = door(RUNPOD.format(url=cloud.url, ssh=cloud.ssh))
    client = visitor(daemon, project, monkeypatch, name="bot", kind="agent", max_usd=5.0)
    study, target = Study.load(project.study), Target.parse(PAID)
    first = client.plan(study, target, Selection(seeds=(1,)))
    assert first.paid and first.ceiling_usd == 2.0
    assert not first.problems
    run_id = client.submit(first.submission)
    second = client.plan(study, target, Selection(seeds=(2,)))
    error = refused(lambda: client.submit(second.submission))
    assert error.kind == "forbidden" and "$5.00" in str(error)
    small = client.plan(study, target, Selection(seeds=(2,)), max_usd=0.9)
    client.submit(small.submission)
    assert client.wait(run_id, timeout=40)["outcome"] == "done"


def test_leftover_machines_are_found_and_others_are_left_alone(door, project, monkeypatch, cloud):
    daemon = door(RUNPOD.format(url=cloud.url, ssh=cloud.ssh))
    client = visitor(daemon, project, monkeypatch, name="me")
    owner = client.connection.hello["owner"]
    body = {"gpu": {"id": "x", "count": 1}, "env": {}}
    with cloud.lock:
        cloud.create({**body, "name": f"sendit-{owner}-r9-abc123-1"}, "k1")
        cloud.create({**body, "name": "sendit-someone-else-r1-abc123-1"}, "k2")
        cloud.create({**body, "name": "my-notebook"}, "k3")
    found = client.call("strays")
    assert [item["name"] for item in found["strays"]] == [f"sendit-{owner}-r9-abc123-1"]
    providers = daemon.service.providers()
    assert daemon.service.reaper.sweep(providers, []) == []
    assert len(daemon.service.reaper.sweep(providers, [])) == 1
    assert {pod["name"] for pod in cloud.running()} == {
        "sendit-someone-else-r1-abc123-1",
        "my-notebook",
    }
    assert [e.data["name"] for e in daemon.ledger.entries(types=[EntryType.STRAY_RELEASED])]


def test_a_paid_run_without_a_terminal_needs_a_limit(here, capsys, cloud):
    (here.root / "sendit.toml").write_text(RUNPOD.format(url=cloud.url, ssh=cloud.ssh))
    (here.root / "targets").mkdir()
    (here.root / "targets/pod.toml").write_text(
        'backend = "runpod"\n[node]\ngpu = "RTX5090"\ngpus = 1\n[lease]\nlength = "1h"\n'
        "max_budget_usd = 4.0\nmax_hourly_usd_per_node = 2.0\n"
    )
    code, answer = ask(capsys, "run", "--target", "pod")
    assert code == 3 and "--max-usd 2.00" in answer["error"]["message"]
    assert not cloud.pods
    code, status = ask(capsys, "run", "--target", "pod", "--max-usd", "2")
    assert code == 0 and status["spent_usd"] < 2
    assert not cloud.running()


def test_a_lease_too_short_for_the_plan_is_caught_before_spending(here, capsys, cloud):
    (here.root / "sendit.toml").write_text(RUNPOD.format(url=cloud.url, ssh=cloud.ssh))
    here.edit('timeout = "60s"\n\n[[stages]]', 'timeout = "3h"\n\n[[stages]]')
    (here.root / "pod.toml").write_text(
        'backend = "runpod"\n[node]\ngpu = "RTX5090"\ngpus = 1\n[lease]\nlength = "1h"\n'
        "max_budget_usd = 4.0\nmax_hourly_usd_per_node = 2.0\n"
    )
    assert run(["run", "--target", "pod.toml", "--max-usd", "2"]) == 3
    assert "cannot renew" in capsys.readouterr().err
    assert not cloud.pods


def test_smoke_measures_a_real_job_every_time(here, capsys):
    for _ in range(2):
        code, found = ask(capsys, "smoke")
        assert code == 0
        assert set(found["stages"]) == {"train", "score"}
        assert found["stages"]["train"]["seconds"] > 0


def test_smoke_advice_looks_at_memory_and_at_compute():
    from sendit.adapters.cli.smoke import suggest

    assert suggest(8.0, 30.0, 80.0) == {"vram_gb": 10.0, "max_jobs_per_gpu": 3}
    assert suggest(8.0, 5.0, 32.0) == {"vram_gb": 10.0, "max_jobs_per_gpu": 3}
    assert suggest(8.0, 95.0, 80.0)["max_jobs_per_gpu"] == 1


def test_init_makes_a_study_that_runs_and_never_overwrites(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    folder = tmp_path / "my study"
    assert ask(capsys, "init", str(folder))[0] == 0
    (folder / "sendit.toml").write_text("")
    code, status = ask(capsys, "run", str(folder / "study.toml"), "--practice")
    assert code == 0 and status["study"] == "my-study"
    os.kill(Home(folder / ".sendit").read_door()["pid"], signal.SIGTERM)
    assert ask(capsys, "init", str(folder))[0] == 2


def test_a_missing_secret_is_refused_before_anything_starts(door, project, monkeypatch):
    project.write(extra='\n[secrets]\nnames = ["MY_TOKEN"]\n')
    client = visitor(door(), project, monkeypatch, name="me")
    report = client.plan(Study.load(project.study), LOCAL, Selection())
    error = refused(lambda: client.submit(report.submission, secrets={}))
    assert "MY_TOKEN" in str(error)
    assert client.call("runs") == []


def test_a_restarted_coordinator_waits_for_the_secrets_again(here, capsys, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "s3cr3t-value")
    here.write(extra='\n[secrets]\nnames = ["MY_TOKEN"]\n')
    here.runner.write_text(
        "import os, time\ndef run_stage(ctx):\n    time.sleep(1)\n"
        "    open('weights.json', 'w').write('{}')\n"
        "    return {'ok': len(os.environ['MY_TOKEN'])}\n"
    )
    code, started = ask(capsys, "run", "--detach")
    assert code == 0
    os.kill(Home(here.root / ".sendit").read_door()["pid"], signal.SIGKILL)
    code, status = ask(capsys, "attach", started["run"])
    assert code == 0 and status["outcome"] == "done"
    assert {job["values"]["ok"] for job in status["job_list"]} == {12}
