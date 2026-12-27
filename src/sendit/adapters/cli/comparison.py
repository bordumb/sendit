"""The files `sendit new --template compare` creates: two rivals, a claim, a scorer, an audit."""

from __future__ import annotations

import random

_STUDY = """\
[study]
name = "NAME"
description = "What are you trying to find out?"
entrypoint = "PACKAGE.method:run"

[code]
root = "src"
include = ["PACKAGE"]

[params]
lr = 0.1
steps = 500

[practice]
seeds = [1]
params = { steps = 20 }

[matrix]
seeds = [0]

# Tune on `dev`. Only the confirm run may open `exam`.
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
resources = { cpus = 1 }
timeout = "10m"

# The experiment never sees the labels. This separate step scores its predictions.
[evaluator]
entrypoint = "PACKAGE.score:score"
validate_on = "dev"
test_on = "exam"

[audit]
entrypoint = "PACKAGE.audit:audit"

[[arms]]
name = "mine"
params = { rule = "both" }

[[arms]]
name = "rival"
params = { rule = "first" }

[[arms]]
name = "guess"
params = { rule = "constant" }

[[claims]]
name = "beats-rival"
question = "Does my method answer better than its rivals?"
metric = "accuracy"
better = "higher"
treatment = "mine"
baselines = ["rival", "guess"]
min_effect = 0.05

[tuning]
trials_per_arm = 3
method = "grid"
space = { lr = [0.03, 0.1, 0.3] }
seeds = [1, 2, 3]

[confirm]
seeds = 6
repeat_jobs = 1

[fairness]
varies = ["rule"]

[controls]
chance = 0.5
chance_tolerance = 0.1
known_good = "mine"
trivial = "guess"
"""

_METHOD = '''\
"""A tiny comparison: which side of a line is a point on? Replace this with your method."""

import json
import math
import random


def run(ctx):
    """Train on fresh points, then predict the evaluation set."""
    params, draw = ctx["params"], random.Random(ctx["seed"])
    weights = [0.0, 0.0]
    for step in range(params["steps"]):
        point = features(params["rule"], draw.gauss(0, 1), draw.gauss(0, 1))
        label = float(sum(point["true"]) > 0)
        guess = 1 / (1 + math.exp(-sum(w * x for w, x in zip(weights, point["seen"]))))
        weights = [w + params["lr"] * (label - guess) * x for w, x in zip(weights, point["seen"])]
        if step % 50 == 0:
            ctx["log"]({"loss": abs(label - guess)}, step=step)
    with open(ctx["datasets"]["eval"]) as file:
        rows = [[float(value) for value in line.split()] for line in file]
    answers = []
    for x, y in rows:
        seen = features(params["rule"], x, y)["seen"]
        answers.append(int(sum(w * v for w, v in zip(weights, seen)) > 0))
    with open("predictions.json", "w") as file:
        json.dump(answers, file)
    return {"steps": params["steps"]}


def features(rule, x, y):
    """Return the real point, and the part of it that this rule may use."""
    seen = {"both": (x, y), "first": (x, 0.0), "constant": (0.0, 0.0)}[rule]
    return {"true": (x, y), "seen": seen}
'''

_SCORE = '''\
"""The one scorer that every method shares."""

import json
import random


def score(ctx):
    """Compare saved predictions with the labels."""
    with open(ctx["inputs"]["train"]["predictions"]) as file:
        guesses = json.load(file)
    with open(ctx["datasets"]["labels"]) as file:
        labels = [int(line) for line in file]
    if ctx["params"].get("shuffle_labels"):  # Set by `sendit check` to look for leaks.
        random.Random(0).shuffle(labels)
    right = [float(guess == label) for guess, label in zip(guesses, labels)]
    return {"accuracy": sum(right) / len(right), "items": {"accuracy": right}}
'''

_AUDIT = '''\
"""Recompute the score on its own. Share no code with score.py."""

import json


def audit(ctx):
    """Say whether the reported score is right, and how much was checked."""
    reported = ctx["records"]["train-score"]["accuracy"]
    with open(ctx["inputs"]["train"]["predictions"]) as file:
        guesses = json.load(file)
    with open(ctx["datasets"]["labels"]) as file:
        labels = file.read().split()
    wrong = sum(str(guess) != label for guess, label in zip(guesses, labels))
    gap = abs(1 - wrong / len(labels) - reported)
    return {"passed": gap < 1e-9, "checked": len(labels), "largest_difference": gap}
'''

STEPS = """\
sendit run study.toml --practice
sendit data seal study.toml
sendit run study.toml --tune
sendit check study.toml
sendit freeze study.toml
sendit run study.toml --confirm
sendit audit study.toml
sendit report study.toml
"""


def _points(seed: int) -> tuple[str, str]:
    draw = random.Random(seed)
    points = [(draw.gauss(0, 1), draw.gauss(0, 1)) for _ in range(300)]
    inputs = "".join(f"{x:.5f} {y:.5f}\n" for x, y in points)
    return inputs, "".join(f"{int(x + y > 0)}\n" for x, y in points)


def files(name: str, package: str) -> dict[str, str]:
    """Return each file's path and text."""
    dev, exam = _points(1), _points(2)
    return {
        "study.toml": _STUDY.replace("NAME", name).replace("PACKAGE", package),
        f"src/{package}/__init__.py": "",
        f"src/{package}/method.py": _METHOD,
        f"src/{package}/score.py": _SCORE,
        f"src/{package}/audit.py": _AUDIT,
        "data/dev_inputs.txt": dev[0],
        "data/dev_labels.txt": dev[1],
        "data/exam_inputs.txt": exam[0],
        "data/exam_labels.txt": exam[1],
    }
