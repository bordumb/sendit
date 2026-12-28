from __future__ import annotations

import hashlib
import os
import textwrap
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

from sendit.application.compiler import Compiler, Selection, gather_facts
from sendit.domain.study import StudyDocument

RUNNER = """
import json, os, time

def run_stage(ctx):
    task = ctx["task"]
    if task == "train":
        value = ctx["seed"] * 10 + ctx["params"].get("bonus", 0)
        with open(os.path.join(ctx["scratch_dir"], "weights.json"), "w") as f:
            json.dump({"value": value}, f)
        ctx["log"]({"loss": 1.0 / (1 + ctx["seed"])}, step=1)
        return {"value": value}
    if task == "score":
        with open(ctx["inputs"]["train"]["weights"]) as f:
            value = json.load(f)["value"]
        with open(ctx["datasets"]["words"]) as f:
            words = len(f.read().split())
        return {"total": value + words}
    raise ValueError(task)
"""

STUDY = """
[study]
name = "tiny"
entrypoint = "tiny.runner:run_stage"

[code]
root = "src"
include = ["tiny"]

[params]
bonus = 1

[practice]
seeds = [1]
params = {{ bonus = 100 }}

[matrix]
seeds = [1, 2]

[[datasets]]
name = "words"
path = "data/words.txt"
sha256 = "{sha}"

[[stages]]
name = "train"
outputs = [{{ name = "weights", path = "weights.json" }}]
timeout = "60s"

[[stages]]
name = "score"
inputs = ["train.weights"]
datasets = ["words"]
timeout = "60s"
"""


class Project:
    """A small study on disk."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "src/tiny").mkdir(parents=True)
        (root / "src/tiny/__init__.py").write_text("")
        self.runner = root / "src/tiny/runner.py"
        self.runner.write_text(textwrap.dedent(RUNNER))
        (root / "data").mkdir()
        self.words = root / "data/words.txt"
        self.words.write_text("one two three")
        self.study = root / "study.toml"
        self.extra = ""
        self.write()

    def write(self, extra: str | None = None, **replace: str) -> Path:
        if extra is not None:
            self.extra = extra
        sha = hashlib.sha256(self.words.read_bytes()).hexdigest()
        text = STUDY.format(sha=sha) + self.extra
        for old, new in replace.items():
            text = text.replace(old, new)
        self.study.write_text(text)
        return self.study

    def edit(self, old: str, new: str) -> None:
        text = self.study.read_text()
        assert old in text
        self.study.write_text(text.replace(old, new))

    def document(self) -> StudyDocument:
        return StudyDocument.parse(tomllib.loads(self.study.read_text()))

    def jobs(self, **selection: object) -> dict[str, str]:
        document = self.document()
        plan = Compiler(document, gather_facts(document, self.root)).plan(Selection(**selection))
        return {job.key: job.id for job in plan.jobs}


@pytest.fixture(scope="session", autouse=True)
def _fast_test_mode() -> Iterator[None]:
    previous = os.environ.get("SENDIT_TEST_FAST")
    os.environ["SENDIT_TEST_FAST"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SENDIT_TEST_FAST", None)
        else:
            os.environ["SENDIT_TEST_FAST"] = previous


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path / "project")
