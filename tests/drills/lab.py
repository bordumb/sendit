"""A small comparison study with sealed test data, a separate scorer and an auditor."""

from __future__ import annotations

import contextlib
import os
import random
import textwrap

from sendit.adapters.client import Client, Study
from sendit.adapters.config import load_settings
from sendit.adapters.daemon import Daemon, Pace
from sendit.adapters.home import Home
from sendit.domain.access import Grant
from sendit.domain.target import Target

LOCAL = Target(backend="local")

METHOD = """
import json, random

SKILL = {"slot": 0.92, "lfu": 0.60, "h2o": 0.72, "coin": 0.5}

def run(ctx):
    params, rng = ctx["params"], random.Random(ctx["seed"])
    if params.get("crash_on") == ctx["seed"]:
        raise RuntimeError("the loss exploded")
    skill = SKILL[params["rule"]] - abs(params["lr"] - 0.2)
    with open(ctx["datasets"]["eval"]) as f:
        numbers = [int(line) for line in f]
    guesses = [n % 2 if rng.random() < skill else 1 - n % 2 for n in numbers]
    with open("predictions.json", "w") as f:
        json.dump(guesses, f)
    return {"loss": 1 - skill, "accuracy": 1.0}
"""

SCORE = """
import json, random

def score(ctx):
    with open(ctx["inputs"]["train"]["predictions"]) as f:
        guesses = json.load(f)
    with open(ctx["datasets"]["labels"]) as f:
        labels = [int(line) for line in f]
    if ctx["params"].get("shuffle_labels"):
        random.Random(0).shuffle(labels)
    right = [float(a == b) for a, b in zip(guesses, labels)]
    return {"accuracy": sum(right) / len(right), "items": {"accuracy": right}}
"""

AUDIT = """
import json

def audit(ctx):
    reported = ctx["records"]["train-score"]["accuracy"]
    with open(ctx["inputs"]["train"]["predictions"]) as f:
        guesses = json.load(f)
    with open(ctx["datasets"]["labels"]) as f:
        labels = f.read().split()
    wrong = sum(str(g) != l for g, l in zip(guesses, labels))
    gap = abs(1 - wrong / len(labels) - reported)
    return {"passed": gap < 1e-9, "checked": len(labels), "largest_difference": gap}
"""

STUDY = """
[study]
name = "memory"
entrypoint = "lab.method:run"

[code]
root = "src"
include = ["lab"]

[params]
lr = 0.1

[matrix]
seeds = [0]

[[datasets]]
name = "dev"
inputs = "data/dev_inputs.txt"
labels = "data/dev_labels.txt"

[[datasets]]
name = "exam"
sealed = true
inputs = "data/exam_inputs.txt"
labels = "data/exam_labels.txt"

[[stages]]
name = "train"
outputs = [{ name = "predictions", path = "predictions.json" }]
timeout = "60s"

[evaluator]
entrypoint = "lab.score:score"
validate_on = "dev"
test_on = "exam"

[audit]
entrypoint = "lab.audit:audit"

[[arms]]
name = "slot"
params = { rule = "slot" }

[[arms]]
name = "lfu"
params = { rule = "lfu" }

[[arms]]
name = "h2o"
params = { rule = "h2o" }

[[claims]]
name = "beats-rivals"
question = "Does slot answer better than its rivals?"
metric = "accuracy"
better = "higher"
treatment = "slot"
baselines = ["lfu", "h2o"]
min_effect = 0.05

[tuning]
trials_per_arm = 3
method = "grid"
space = { lr = [0.1, 0.2, 0.3] }
seeds = [1, 2, 3]

[confirm]
seeds = 6
repeat_jobs = 1

[fairness]
varies = ["rule"]

[controls]
chance = 0.5
chance_tolerance = 0.1
"""


class Lab:
    """A study folder, its coordinator, and shortcuts for driving both."""

    def __init__(self, root):
        self.root = root
        (root / "src/lab").mkdir(parents=True)
        (root / "src/lab/__init__.py").write_text("")
        for name, text in (("method", METHOD), ("score", SCORE), ("audit", AUDIT)):
            (root / f"src/lab/{name}.py").write_text(textwrap.dedent(text))
        (root / "data").mkdir()
        draw = random.Random(5)
        for name in ("dev", "exam"):
            numbers = [draw.randrange(10**6) for _ in range(150)]
            (root / f"data/{name}_inputs.txt").write_text("\n".join(map(str, numbers)))
            (root / f"data/{name}_labels.txt").write_text("\n".join(str(n % 2) for n in numbers))
        self.study_file = root / "study.toml"
        self.study_file.write_text(STUDY)
        (root / "server").mkdir()
        (root / "server/sendit.toml").write_text("")
        self.daemon = Daemon(
            Home(root / "server/home"),
            load_settings(root / "server").values,
            "boss",
            pace=Pace(poll=0.05, reap=3600),
        )
        self.daemon.start()
        self.clients = []
        self.client = self.connect("me")

    def connect(self, name, **grant):
        """Make a client with its own token."""
        token = self.daemon.service.add_grant(Grant(name=name, **grant))
        folder = self.root / "clients" / name
        folder.mkdir(parents=True)
        variable = f"LAB_TOKEN_{len(self.clients)}"
        os.environ[variable] = token
        (folder / "sendit.toml").write_text(
            f'[coordinator]\nurl = "http://127.0.0.1:{self.daemon.port}"\n'
            f'credential = "env:{variable}"\n'
        )
        client = Client(folder)
        self.clients.append((client, variable))
        return client

    @property
    def study(self):
        return Study.load(self.study_file)

    def edit(self, old, new, file="study.toml"):
        path = self.root / file
        text = path.read_text()
        assert old in text, old
        path.write_text(text.replace(old, new))

    def go(self, report, client=None):
        client = client or self.client
        assert not report.problems, report.problems
        return client.wait(client.submit(report.submission), timeout=90)

    def tune(self, **options):
        return self.go(self.client.plan_tuning(self.study, LOCAL, **options))

    def seal(self):
        return self.client.seal(self.study, "exam")

    def freeze(self, reason=""):
        plan = self.client.draft(self.study, reason)
        return self.client.approve(self.study, plan["id"])

    def confirm(self):
        return self.go(self.client.plan_confirm(self.study, LOCAL))

    def audit(self):
        started = self.client.audit(self.study, LOCAL)
        self.client.wait(started["run"], timeout=90)
        return self.client.call("audit_result", study="memory")

    def report(self):
        return self.client.call("report", study="memory")

    def entries(self, *types):
        return list(self.daemon.ledger.entries(types=types or None))

    def close(self):
        for client, variable in self.clients:
            client.close()
            os.environ.pop(variable, None)
        with contextlib.suppress(Exception):
            for run in self.daemon.coordinator.runs.values():
                if run.active:
                    self.client.call("cancel", run=run.id)
        self.daemon.stop()


def titles(report, level=None):
    """Return the titles of a report's labels."""
    return {i["title"] for i in report["labels"] if level in (None, i["level"])}


def my_test(differences, level):
    """A test somebody might bring along."""
    return level / 2, min(differences), max(differences)
