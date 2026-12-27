"""Spec 0001 milestone 1 and the reuse drills, end to end."""

import json

import pytest

from sendit.application.coordinator import RefusedError
from sendit.application.state import JobStatus
from sendit.domain.ledger import EntryType


def record(bench, run_id, key):
    state = bench.job(run_id, key)
    return json.loads(bench.blobs.read(state.result["record"]["sha256"]))


@pytest.mark.parametrize("shared", [True, False], ids=["shared-folder", "over-the-link"])
def test_a_later_stage_loads_files_from_an_earlier_one(bench, shared):
    b = bench(shared=shared)
    run = b.finish(b.submit())
    assert run.outcome == "done"
    assert record(b, run.id, "seed-1-score") == {"total": 1 * 10 + 1 + 3}
    assert record(b, run.id, "seed-2-score") == {"total": 2 * 10 + 1 + 3}


def test_adding_a_seed_runs_only_that_seed(bench, project):
    b = bench()
    b.finish(b.submit())
    project.edit("seeds = [1, 2]", "seeds = [1, 2, 3]")
    run = b.finish(b.submit())
    assert run.outcome == "done"
    ran = {s.job.key for s in run.jobs.values() if not s.reused}
    assert ran == {"seed-3-train", "seed-3-score"}


def test_changing_data_reruns_only_its_readers(bench, project):
    b = bench()
    b.finish(b.submit())
    project.words.write_text("one two three four")
    project.write()
    run = b.finish(b.submit())
    assert {s.job.key for s in run.jobs.values() if not s.reused} == {
        "seed-1-score",
        "seed-2-score",
    }
    assert record(b, run.id, "seed-1-score") == {"total": 15}


def test_the_same_request_twice_starts_one_run(bench):
    b = bench()
    first = b.submit(request="same")
    assert b.submit(request="same") == first
    b.finish(first)
    b.restart()
    assert b.submit(request="same") == first


def test_an_error_in_user_code_fails_once_and_blocks_what_depends_on_it(bench, project):
    b = bench()
    text = project.runner.read_text().replace(
        'if task == "train":', 'if task == "train":\n        assert ctx["seed"] != 1, "bad seed"'
    )
    project.runner.write_text(text)
    run = b.finish(b.submit())
    assert run.outcome == "failed"
    assert b.statuses(run.id) == {
        "seed-1-train": JobStatus.FAILED,
        "seed-1-score": JobStatus.CANCELLED,
        "seed-2-train": JobStatus.DONE,
        "seed-2-score": JobStatus.DONE,
    }
    failed = b.job(run.id, "seed-1-train")
    assert failed.attempt == 1
    assert "bad seed" in failed.failure["message"]
    assert "AssertionError" in failed.failure["traceback"]


def test_practice_results_are_never_reused_for_real(bench):
    from sendit.domain.study import Mode

    b = bench()
    practice = b.finish(b.submit(mode=Mode.PRACTICE))
    assert [s.job.params for s in practice.jobs.values()] == [{"bonus": 100}] * 2
    again = b.finish(b.submit(mode=Mode.PRACTICE))
    assert all(s.reused for s in again.jobs.values())
    real = b.finish(b.submit())
    assert not any(s.reused for s in real.jobs.values())


def test_every_read_of_data_is_recorded(bench):
    b = bench()
    run = b.finish(b.submit())
    reads = list(b.ledger.entries(run=run.id, types=[EntryType.DATA_READ]))
    assert {(e.data["job_id"], e.data["datasets"][0]["name"]) for e in reads} == {
        (s.job.id, "words") for s in run.jobs.values() if s.job.stage == "score"
    }


def test_metrics_are_numbers_with_steps(bench):
    b = bench()
    run = b.finish(b.submit())
    points = [p for e in b.ledger.entries(types=[EntryType.METRICS]) for p in e.data["points"]]
    assert {(p["step"], p["values"]["loss"]) for p in points} == {(1, 0.5), (1, 1 / 3)}
    assert b.job(run.id, "seed-1-train").result["values"] == {"value": 11}


def test_a_study_wide_stage_reads_every_result(bench, project):
    project.write(
        extra='\n[[stages]]\nname = "summary"\ninputs = ["train.weights"]\nneeds = ["score"]\n'
        'scope = "study"\n'
    )
    text = project.runner.read_text().replace(
        "    raise ValueError(task)",
        '    if task == "summary":\n'
        '        return {"sum": sum(r["total"] for r in ctx["records"].values() if "total" in r),'
        ' "files": len(ctx["inputs"])}\n'
        "    raise ValueError(task)",
    )
    project.runner.write_text(text)
    b = bench()
    run = b.finish(b.submit())
    assert run.outcome == "done"
    assert record(b, run.id, "study-summary") == {"sum": 14 + 24, "files": 2}


def test_a_job_too_big_for_every_machine_fails_with_a_reason(bench, project):
    project.edit('name = "score"', 'name = "score"\nresources = { cpus = 4096 }')
    b = bench()
    run = b.finish(b.submit())
    assert (
        "no machine here can hold it: it needs 4096 CPUs"
        in (b.job(run.id, "seed-1-score").failure["message"])
    )


def test_a_plan_can_grow_but_a_fixed_one_cannot(bench, project):
    from sendit.application.compiler import Compiler, Selection, gather_facts
    from sendit.domain.ledger import Actor

    b = bench()
    run_id = b.submit(seeds=(1,))
    document = project.document()
    more = Compiler(document, gather_facts(document, project.root)).jobs(Selection(seeds=(7,)))
    because = [next(iter(b.run(run_id).jobs))]
    added = b.coordinator.add_jobs(run_id, more, because, Actor(name="search", kind="agent"))
    assert len(added) == 2
    run = b.finish(run_id)
    assert len(run.jobs) == 4 and run.outcome == "done"
    entry = next(iter(b.ledger.entries(types=[EntryType.JOBS_ADDED])))
    assert entry.data["because"] == because and entry.actor.kind == "agent"
    project.edit('name = "tiny"', 'name = "tiny"\nfixed = true')
    project.edit("bonus = 1", "bonus = 3")
    run_id = b.submit(seeds=(1,))
    with pytest.raises(ValueError, match="fixed"):
        b.coordinator.add_jobs(run_id, more, [], Actor(name="search"))
    with pytest.raises(RefusedError):
        b.coordinator.cancel("nope", [], "x", Actor(name="me"))
    b.finish(run_id)
