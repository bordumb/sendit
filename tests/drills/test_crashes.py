"""Spec 0001 section 11: what must stay true when things break."""

import os
import shutil
import time

import pytest
from rig import ME

from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.application.coordinator import DeposedError
from sendit.application.state import JobStatus
from sendit.domain.ledger import EntryType

SLOW = """
import json, os, sys, time

def run_stage(ctx):
    if ctx["task"] == "score":
        return {"ok": 1}
    marks = ctx["params"]["marks"]
    first = json.load(open(ctx["resume_from"]))["step"] if ctx["resume_from"] else 0
    with open(os.path.join(marks, ctx["stage"] + str(ctx["seed"])), "a") as f:
        f.write("%d\\n" % first)
    for step in range(first, ctx["params"]["steps"]):
        time.sleep(0.05)
        if ctx["checkpoint_due"]():
            json.dump({"step": step + 1}, open("ck", "w"))
            ctx["save_checkpoint"]("ck", step=step + 1)
    open("weights.json", "w").write("{}")
    return {"steps": ctx["params"]["steps"], "resumed_at": first}
"""


@pytest.fixture
def slow(project, tmp_path):
    marks = tmp_path / "marks"
    marks.mkdir()
    project.runner.write_text(SLOW)
    project.edit("params = { bonus = 100 }", "params = { steps = 2 }")
    project.edit("bonus = 1", f'steps = 60\nmarks = "{marks}"')
    project.edit(
        'timeout = "60s"\n\n[[stages]]', 'timeout = "60s"\ncheckpoint_every = "1s"\n\n[[stages]]'
    )
    project.marks = marks
    return project


def starts(project, seed=1):
    path = project.marks / f"train{seed}"
    return path.read_text().split() if path.exists() else []


def saved(bench, run_id, key="seed-1-train"):
    return bench.job(run_id, key).checkpoint is not None


def test_a_restarted_coordinator_repeats_nothing(bench, slow):
    b = bench()
    run_id = b.submit()
    b.until(lambda: len(starts(slow, 1)) == 1 and len(starts(slow, 2)) == 1)
    b.restart()
    time.sleep(1)
    run = b.finish(run_id)
    assert run.outcome == "done"
    assert starts(slow, 1) == ["0"] and starts(slow, 2) == ["0"]
    assert {s.attempt for s in run.jobs.values()} == {1}


def test_work_that_ends_while_nobody_is_watching_is_kept(bench, slow):
    b = bench()
    run_id = b.submit()
    b.until(lambda: len(b.running(run_id)) == 2 and starts(slow, 1) and starts(slow, 2))
    b.coordinator.close()
    time.sleep(4.5)
    b.coordinator = b.start()
    run = b.finish(run_id)
    assert run.outcome == "done"
    assert starts(slow, 1) == ["0"] and starts(slow, 2) == ["0"]


def test_an_older_coordinator_can_no_longer_give_orders(bench, slow):
    b = bench()
    run_id = b.submit()
    b.until(lambda: len(b.running(run_id)) == 2)
    old = b.coordinator
    b.coordinator = b.start()
    b.until(lambda: b.coordinator._keepers[run_id]._usable())
    with pytest.raises(DeposedError):
        for _ in range(200):
            old.tick()
            time.sleep(0.02)
    old.close()
    assert b.finish(run_id).outcome == "done"


def test_a_killed_machine_loses_only_minutes(bench, slow):
    b = bench()
    run_id = b.submit(target={"nodes": 2, "node": {"cpus": 1}})
    b.until(lambda: saved(b, run_id) and len(b.running(run_id)) == 2)
    victim = b.job(run_id, "seed-1-train").places[0].node
    os.kill(b.node_pid(victim), 9)
    run = b.finish(run_id)
    assert run.outcome == "done"
    first = b.job(run_id, "seed-1-train")
    assert first.attempt == 2 and first.retries_used == 0
    assert starts(slow, 1)[0] == "0" and int(starts(slow, 1)[1]) >= 10
    assert b.job(run_id, "seed-2-train").attempt == 1
    assert run.nodes[victim].status.value == "released"


def test_the_ledger_can_be_restored_after_the_disk_is_lost(bench, slow, tmp_path):
    b = bench()
    run_id = b.submit()
    b.until(lambda: len(b.running(run_id)) == 2 and starts(slow, 1) and starts(slow, 2))
    b.ledger.snapshot(tmp_path / "copy.db")
    b.coordinator.close()
    b.ledger.close()
    for path in b.home.glob("ledger.db*"):
        path.unlink()
    shutil.copy(tmp_path / "copy.db", b.home / "ledger.db")
    b.ledger = SqliteLedger(b.home / "ledger.db")
    b.coordinator = b.start()
    run = b.finish(run_id)
    assert run.outcome == "done"
    assert starts(slow, 1) == ["0"]


def test_a_cancelled_run_keeps_what_is_finished_and_later_resumes(bench, slow):
    b = bench()
    run_id = b.submit(seeds=(1,))
    b.until(lambda: saved(b, run_id))
    b.coordinator.cancel(run_id, [], "changed my mind", ME)
    run = b.finish(run_id)
    assert run.outcome == "cancelled"
    assert b.job(run_id, "seed-1-train").status is JobStatus.CANCELLED
    again = b.finish(b.submit(seeds=(1,)))
    assert again.outcome == "done"
    assert int(starts(slow, 1)[1]) >= 10


def test_one_job_can_be_cancelled_alone(bench, slow):
    b = bench()
    run_id = b.submit()
    b.until(lambda: len(b.running(run_id)) == 2)
    b.coordinator.cancel(run_id, [b.job(run_id, "seed-1-train").job.id], "x", ME)
    run = b.finish(run_id)
    assert b.job(run_id, "seed-1-train").status is JobStatus.CANCELLED
    assert b.job(run_id, "seed-2-score").status is JobStatus.DONE
    assert run.outcome == "cancelled"


def test_running_out_of_time_saves_checkpoints_first(bench, slow):
    slow.edit("steps = 60", "steps = 6000")
    slow.edit('checkpoint_every = "1s"\n', "")
    b = bench()
    lease = {"length": 60, "max_budget_usd": 1.0, "max_hourly_usd_per_node": 0.0}
    target = {"lease": lease}
    run_id = b.submit(target=target, seeds=(1,))
    b.until(lambda: starts(slow, 1))
    # Move the end of the lease close, as if most of the hour had passed.
    keeper = b.coordinator._keepers[run_id]
    keeper.record(EntryType.LEASE_RENEWED, {"lease_ends": time.time() + 9})
    run = b.finish(run_id)
    assert run.outcome == "stopped"
    state = b.job(run_id, "seed-1-train")
    assert state.status is JobStatus.MISSING and state.checkpoint["step"] > 0
    assert "lease is ending" in state.failure["reason"]


@pytest.fixture
def flaky(project, tmp_path):
    """The first machine is broken: every job on it dies at once, blaming the machine."""
    project.runner.write_text(
        "import os\n"
        "def run_stage(ctx):\n"
        "    if ctx['scratch_dir'].split('/work/')[0].endswith('-1'):\n"
        "        raise RuntimeError('No CUDA GPUs are available')\n"
        "    import time; time.sleep(0.2)\n"
        "    open('weights.json', 'w').write('{}')\n"
        "    return {'ok': 1}\n"
    )
    seeds = ", ".join(str(n) for n in range(1, 28))
    project.edit("seeds = [1, 2]", f"seeds = [{seeds}]")
    return project


def test_one_broken_slot_of_eighteen_costs_no_job(bench, flaky):
    b = bench()
    run_id = b.submit(target={"nodes": 18, "node": {"cpus": 1}, "retries": 0})
    run = b.finish(run_id, timeout=60)
    assert run.outcome == "done", b.describe()
    broken = next(n for n in run.nodes.values() if n.name.endswith("-1"))
    assert "2 jobs in a row failed because of this machine" in broken.reason
    failures = list(b.ledger.entries(run=run_id, types=[EntryType.ATTEMPT_FAILED]))
    assert len(failures) == 2
    assert all(state.retries_used == 0 for state in run.jobs.values())


def test_a_self_test_that_fails_everywhere_stops_the_run(bench, project):
    project.write(extra='\n[preflight]\ncommand = ["python", "-c", "raise SystemExit(3)"]\n')
    b = bench()
    run = b.finish(b.submit(target={"nodes": 3}))
    assert run.outcome == "failed"
    assert "self-test failed on every machine" in run.cancelled
    assert not b.attempts(run.id)


def test_a_self_test_that_passes_lets_the_run_start(bench, project):
    project.write(extra='\n[preflight]\ncommand = ["python", "-c", "import tiny.runner"]\n')
    b = bench()
    assert b.finish(b.submit()).outcome == "done"


def test_a_missing_secret_is_named_and_a_given_one_stays_secret(bench, project):
    project.write(extra='\n[secrets]\nnames = ["MY_TOKEN"]\n')
    text = project.runner.read_text().replace(
        'task = ctx["task"]', 'task = ctx["task"]; print("token", os.environ["MY_TOKEN"])'
    )
    project.runner.write_text(text)
    b = bench()
    run = b.finish(b.submit())
    assert "MY_TOKEN" in b.job(run.id, "seed-1-train").failure["message"]
    run = b.finish(b.submit(secrets={"MY_TOKEN": "s3cr3t-value"}))
    assert run.outcome == "done"
    logs = "".join(row[3] for row in b.ledger.read_log(run.id))
    assert "token [MY_TOKEN]" in logs
    everything = b"".join(p.read_bytes() for p in b.home.rglob("*") if p.is_file())
    assert b"s3cr3t-value" not in everything


def test_a_crash_between_saving_and_committing_is_harmless(bench, slow, monkeypatch):
    slow.edit("steps = 60", "steps = 5")
    b = bench()
    run_id = b.submit(seeds=(1,))
    keeper = b.coordinator._keepers[run_id]
    # The result is committed, but the coordinator dies before the ledger hears of it.
    monkeypatch.setattr(keeper, "_finished", lambda *a: (_ for _ in ()).throw(SystemExit))
    with pytest.raises(SystemExit):
        b.until(lambda: False)
    b.restart()
    run = b.finish(run_id)
    assert run.outcome == "done"
    assert starts(slow, 1) == ["0"]
