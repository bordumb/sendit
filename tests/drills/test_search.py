"""Searches that grow while they run, through the real coordinator and agents."""

import json

import pytest
from test_commands import ask, here  # noqa: F401

from sendit.adapters import search
from sendit.adapters.cli.app import run
from sendit.application.compiler import Selection, gather_facts
from sendit.application.planning import build_submission
from sendit.application.plans import facts_view, read_facts
from sendit.application.searching import SearchDriver, trial_table
from sendit.domain.ledger import Actor, EntryType
from sendit.domain.target import Target

STUDY = """
[study]
name = "peak"
entrypoint = "tiny.runner:run_stage"

[code]
root = "src"
include = ["tiny"]

[params]
x = 0.0

[[stages]]
name = "climb"
timeout = "60s"

[search]
method = "evolve"
metric = "height"
better = "higher"
trials = 24
at_once = 8
seeds = [0, 1]
space = { x = { low = -4.0, high = 4.0 } }
"""
RUNNER = """
import time

def run_stage(ctx):
    x = ctx["params"]["x"]
    if x < -3:
        raise RuntimeError("it blew up")
    for step in range(ctx["params"].get("steps", 0)):
        ctx["log"]({"rough": -abs(x - 1)}, step=step)
        time.sleep(0.05)
    return {"height": -abs(x - 1)}
"""


@pytest.fixture
def peak(project):
    project.study.write_text(STUDY)
    project.runner.write_text(RUNNER)
    return project


def begin(b, project):
    document = project.document()
    facts = facts_view(gather_facts(document, project.root))
    driver = SearchDriver(document, read_facts(facts), search.find("random"))
    submission = build_submission(
        document, project.root, Target(backend="local"), Selection(), blobs=b.blobs,
        python=(__import__("sys").executable,), actor=Actor(name="me"), request_id="s",
        jobs=driver.next({}).jobs, purpose="search", facts=facts,
    )  # fmt: skip
    return b.coordinator.submit(submission)


def test_a_search_grows_until_its_trials_are_used(bench, peak):
    b = bench()
    run_id = begin(b, peak)
    assert len(b.run(run_id).jobs) == 16
    done = b.finish(run_id, timeout=90)
    assert done.outcome == "done" and len(done.jobs) == 48
    table = trial_table(done)
    assert len(table) == 24 and table[0]["value"] > -0.5
    assert table[0]["value"] == pytest.approx(-abs(table[0]["params"]["x"] - 1))
    added = list(b.ledger.entries(types=[EntryType.JOBS_ADDED]))
    assert added and all(entry.actor.name == "search" for entry in added)
    for entry in added:
        # Every addition names jobs that were in the run before it.
        assert entry.data["because"] and set(entry.data["because"]) <= set(done.jobs)


def test_a_restarted_coordinator_continues_the_search(bench, peak):
    b = bench()
    run_id = begin(b, peak)
    b.until(lambda: len(b.run(run_id).jobs) > 20)
    b.restart()
    done = b.finish(run_id, timeout=90)
    assert done.outcome == "done" and len(trial_table(done)) == 24


def test_a_search_gives_up_when_nothing_gets_better(bench, peak):
    peak.edit('method = "evolve"', 'method = "grid"\npatience = 3')
    peak.edit("{ low = -4.0, high = 4.0 }", "[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]")
    peak.edit("at_once = 8", "at_once = 1")
    b = bench()
    done = b.finish(begin_with(b, peak, "grid"))
    assert len(trial_table(done)) == 4 and done.outcome == "done"


def begin_with(b, project, method):
    original = search.find
    search.find = lambda _: original(method)
    try:
        return begin(b, project)
    finally:
        search.find = original


def test_poor_trials_are_stopped_early(bench, peak):
    peak.edit("x = 0.0", "x = 0.0\nsteps = 60")
    peak.edit('method = "evolve"', 'method = "grid"\nstop_early = true\nwatch = "rough"')
    peak.edit("{ low = -4.0, high = 4.0 }", "[1.0, 1.1, 1.2, 1.3, 1.4, -2.0]")
    peak.edit("at_once = 8", "at_once = 6")
    peak.edit("seeds = [0, 1]", "seeds = [0]")
    b = bench()
    done = b.finish(begin_with(b, peak, "grid"))
    by_x = {item["params"]["x"]: item["status"] for item in trial_table(done)}
    assert by_x[-2.0] == "stopped" and by_x[1.0] == "done"
    assert done.outcome == "done"


def test_a_broken_search_method_ends_its_run_and_nothing_else(bench, peak):
    b = bench()

    class Broken:
        def stop(self, trials):
            return []

        def propose(self, *_):
            raise RuntimeError("my own bug")

    b.coordinator.close()
    original, search.find = search.find, lambda name: Broken()
    try:
        b.coordinator = b.start()
        search.find = original
        run_id = begin(b, peak)
    finally:
        search.find = original
    done = b.finish(run_id)
    assert done.outcome == "stopped" and "my own bug" in done.draining


def test_the_search_command(peak, here, capsys):  # noqa: F811
    here.edit("trials = 24", "trials = 10")
    code, found = ask(capsys, "search")
    assert code == 0 and len(found["trials"]) == 10
    code, again = ask(capsys, "trials", found["run"])
    assert again["trials"] == found["trials"]
    assert run(["trials"]) == 0
    assert "x=" in capsys.readouterr().out
    entries = [json.dumps(item) for item in found["trials"]]
    assert len(set(entries)) == 10
