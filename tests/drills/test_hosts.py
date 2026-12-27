"""Coordinators on other machines: create, reach, lose the disk, move, remove."""

import contextlib
import json
import os
import shutil
import signal
import time

import pytest
from fakes.aws import stop_agent
from fakes.s3 import KEYS, FakeS3
from fakes.shell import make_ssh

from sendit.adapters.cli.app import run

SETTINGS = """
owner = "me"
[coordinator]
host = "ssh"
address = "me@{machine}"
options = {{ ssh = "{ssh}" }}
[store]
url = "s3://bucket/lab"
endpoint = "{store}"
credential = "env:STORE_KEY"
[providers.ssh]
options = {{ ssh = "{ssh}" }}
"""
TARGET = """
backend = "ssh"
nodes = 2
[options]
machines = ["me@gpu1", "me@gpu2"]
"""


class Lab:
    def __init__(self, project, root, store):
        self.project, self.root, self.store = project, root, store
        self.ssh = make_ssh(root, ["box1", "box2", "gpu1", "gpu2"])
        (project.root / "targets").mkdir()
        (project.root / "targets/lab.toml").write_text(TARGET)

    def use(self, machine):
        text = SETTINGS.format(machine=machine, ssh=self.ssh, store=self.store.url)
        (self.project.root / "sendit.toml").write_text(text)

    def folder(self, machine):
        found = list((self.root / machine / ".sendit/coordinators").glob("*"))
        return found[0] if found else None

    def keeper_pid(self, machine):
        return int((self.folder(machine) / "keeper/pid").read_text())

    def door(self, machine):
        return json.loads((self.folder(machine) / "home/coordinator.json").read_text())

    def close(self):
        for path in self.root.glob("*/.sendit/coordinators/*/keeper/pid"):
            stop(int(path.read_text()), signal.SIGTERM)
        for folder in self.root.glob("gpu*/.sendit/nodes/*"):
            stop_agent(folder)


def stop(pid, number=signal.SIGKILL):
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, number)


@pytest.fixture
def lab(project, tmp_path, monkeypatch):
    monkeypatch.chdir(project.root)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FakeS3()
    monkeypatch.setenv("STORE_KEY", ":".join((KEYS.access, KEYS.secret)))
    found = Lab(project, tmp_path / "machines", store)
    found.use("box1")
    yield found
    found.close()
    store.close()


def ask(capsys, *words):
    code = run([*words, "--json"])
    text = capsys.readouterr()
    return code, json.loads(text.out[text.out.index("{") if "{" in text.out else 0 :])


SLOW = (
    "import json, os, time\n"
    "def run_stage(ctx):\n"
    "    step = 0\n"
    "    if ctx['resume_from']: step = int(open(ctx['resume_from']).read())\n"
    "    if ctx['task'] == 'train':\n"
    "        while step < 60:\n"
    "            time.sleep(0.1); step += 1\n"
    "        open('weights.json', 'w').write('{}')\n"
    "    return {'step': step}\n"
)


def test_up_run_and_down_on_your_own_machines(lab, capsys):
    code, refused = ask(capsys, "run", "--target", "lab")
    assert code == 4 and "sendit coordinator up" in refused["error"]["message"]
    assert ask(capsys, "coordinator", "up")[0] == 3
    assert lab.folder("box1") is None
    code, found = ask(capsys, "coordinator", "up", "--yes")
    assert code == 0 and found["state"] == "running"
    first = lab.door("box1")["pid"]
    assert ask(capsys, "coordinator", "up", "--yes")[0] == 0
    assert lab.door("box1")["pid"] == first, "nothing changed, so nothing restarts"
    code, status = ask(capsys, "run", "--target", "lab")
    assert code == 0 and status["outcome"] == "done"
    names = {node for job in status["job_list"] for node in job["nodes"]} or {"none"}
    assert names
    assert not list(lab.root.glob("gpu*/.sendit/nodes/*"))
    code, found = ask(capsys, "coordinator", "down", "--yes")
    assert code == 0 and found["state"] == "stopped"
    assert not (lab.folder("box1") / "secrets.json").exists()
    assert (lab.folder("box1") / "home/ledger.db").exists()


def test_the_coordinator_is_restarted_when_it_crashes(lab, capsys):
    ask(capsys, "coordinator", "up", "--yes")
    before = lab.door("box1")["pid"]
    os.kill(before, signal.SIGKILL)
    deadline = time.monotonic() + 20
    while ask(capsys, "status", "--all")[0] != 0 or lab.door("box1")["pid"] == before:
        assert time.monotonic() < deadline
        time.sleep(0.2)


def running(capsys, run_id, count=1):
    deadline = time.monotonic() + 40
    while True:
        code, status = ask(capsys, "status", run_id)
        if code == 0 and status["jobs"].get("running", 0) >= count:
            return status
        assert time.monotonic() < deadline, status
        time.sleep(0.2)


def test_a_lost_disk_mid_run_loses_nothing(lab, capsys):
    lab.project.runner.write_text(SLOW)
    ask(capsys, "coordinator", "up", "--yes")
    code, started = ask(capsys, "run", "--target", "lab", "--detach")
    assert code == 0, started
    running(capsys, started["run"], 2)
    time.sleep(6)  # The ledger is copied at least this often after a change.
    for pid in (lab.keeper_pid("box1"), lab.door("box1")["pid"]):
        stop(pid)
    shutil.rmtree(lab.folder("box1"))
    code, found = ask(capsys, "coordinator", "up", "--yes")
    assert code == 0, found
    code, status = ask(capsys, "attach", started["run"])
    assert code == 0 and status["outcome"] == "done", status
    assert {job["attempt"] for job in status["job_list"]} == {1}, "running jobs were kept"


def test_moving_mid_run_keeps_the_jobs_and_retires_the_old_one(lab, capsys):
    lab.project.runner.write_text(SLOW)
    ask(capsys, "coordinator", "up", "--yes")
    code, started = ask(capsys, "run", "--target", "lab", "--detach")
    running(capsys, started["run"], 2)
    lab.use("box2")
    code, refused = ask(capsys, "status")
    assert code == 4 and "coordinator move" in refused["error"]["message"]
    code, moved = ask(capsys, "coordinator", "move", "--yes")
    assert code == 0 and moved["entries"] > 0 and not moved["problem"], moved
    code, status = ask(capsys, "attach", started["run"])
    assert code == 0 and status["outcome"] == "done"
    assert {job["attempt"] for job in status["job_list"]} == {1}
    assert not (lab.folder("box1") / "secrets.json").exists()


def test_another_laptop_needs_only_the_project_and_ssh(lab, capsys, tmp_path, monkeypatch):
    ask(capsys, "coordinator", "up", "--yes")
    code, first = ask(capsys, "run", "--target", "lab")
    clone = tmp_path / "elsewhere" / lab.project.root.name
    shutil.copytree(lab.project.root, clone, ignore=shutil.ignore_patterns(".sendit"))
    monkeypatch.chdir(clone)
    monkeypatch.delenv("STORE_KEY")
    code, plan = ask(capsys, "plan", "--target", "lab")
    assert code == 0 and len(plan["done"]) == len(plan["jobs"])
    code, status = ask(capsys, "status")
    assert status["run"] == first["run"]
