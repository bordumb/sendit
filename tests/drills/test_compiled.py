"""One GPU compiles, the others start with its work, and so does the next machine."""

import json

import pytest

from sendit.domain.ledger import EntryType

COMPILER = """
import json, os, time

def run_stage(ctx):
    if ctx["task"] == "score":
        return {"ok": 1}
    folder = os.environ["JAX_COMPILATION_CACHE_DIR"]
    program = os.path.join(folder, "program-" + str(ctx["params"].get("size", 0)))
    cold = not os.path.exists(program)
    if cold:
        time.sleep(ctx["params"].get("compile", 1.2))
        with open(program + ".tmp", "w") as f:
            f.write("compiled")
        os.rename(program + ".tmp", program)
    ctx["log"]({"loss": 1.0}, step=1)
    gate = ctx["params"].get("wait_for")
    if gate:
        end = time.monotonic() + 20.0
        while not os.path.exists(gate) and time.monotonic() < end:
            time.sleep(0.02)
    else:
        time.sleep(ctx["params"].get("train", 0.05))
    open("weights.json", "w").write("{}")
    return {"compiled_here": cold, "shared": "/compiled/jax" in folder and "/work/" not in folder}
"""


@pytest.fixture
def gpus(project, monkeypatch, bench):
    smi = project.root / "smi"
    rows = "\n".join(f"{n}, Fake A100, 81920, 100, 0, 1.0" for n in range(6))
    smi.write_text(f'#!/bin/sh\ncase "$1" in --query-gpu*) echo "{rows}" ;; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("SENDIT_NVIDIA_SMI", str(smi))
    monkeypatch.setenv("SENDIT_FAKE_CPUS", "8")
    project.runner.write_text(COMPILER)
    project.edit("seeds = [1, 2]", "seeds = [1, 2, 3, 4, 5, 6]")
    project.edit(
        'timeout = "60s"\n\n[[stages]]', 'timeout = "60s"\nresources = { gpus = 1 }\n\n[[stages]]'
    )
    return bench


def results(b, run):
    found = {}
    for state in run.jobs.values():
        if state.job.stage == "train":
            found[state.job.key] = json.loads(b.blobs.read(state.result["record"]["sha256"]))
    return found


def test_six_gpus_compile_once(gpus):
    b = gpus()
    run = b.finish(b.submit())
    assert run.outcome == "done", b.describe()
    compiled = [r["compiled_here"] for r in results(b, run).values()]
    assert sorted(compiled) == [False] * 5 + [True]
    waits = [s.result["usage"]["compile_wait"] for s in run.jobs.values() if s.job.stage == "train"]
    assert sum(wait > 0.5 for wait in waits) == 5


@pytest.mark.parametrize("shared", [True, False], ids=["shared-folder", "over-the-link"])
def test_the_next_launch_starts_warm(gpus, project, shared):
    gate = project.root / "compiled.saved"
    project.edit("bonus = 1\n", f'compile = 0.0\nwait_for = "{gate}"\n')
    b = gpus(shared=shared)
    first = b.submit(seeds=(1,))
    try:
        b.until(lambda: list(b.ledger.entries(types=[EntryType.COMPILED_SAVED])))
    finally:
        gate.write_text("ok")
    b.finish(first)
    saved = list(b.ledger.entries(types=[EntryType.COMPILED_SAVED]))
    assert len(saved) == 1
    b.restart()
    project.edit(f'compile = 0.0\nwait_for = "{gate}"', "compile = 0.0\ntrain = 0.02")
    run = b.finish(b.submit(seeds=(2,)))
    assert results(b, run)["seed-2-train"]["compiled_here"] is False


def test_a_first_job_that_crashes_does_not_block_the_rest(gpus, project):
    project.edit("bonus = 1\n", "compile = 0.15\ntrain = 0.05\n")
    text = COMPILER.replace("    folder =", '    assert ctx["seed"] != 1\n    folder =')
    project.runner.write_text(text)
    b = gpus()
    run = b.finish(b.submit())
    assert sum(r["compiled_here"] for r in results_done(b, run)) == 1


def results_done(b, run):
    done = [s for s in run.jobs.values() if s.job.stage == "train" and s.result]
    assert len(done) == 5
    return [json.loads(b.blobs.read(s.result["record"]["sha256"])) for s in done]


def test_sharing_can_be_turned_off(gpus, project):
    project.edit("bonus = 1\n", "compile = 0.0\ntrain = 0.02\n")
    project.edit("resources = { gpus = 1 }", "resources = { gpus = 1 }\nshare_compiled = false")
    b = gpus()
    run = b.finish(b.submit())
    assert all(r["compiled_here"] and not r["shared"] for r in results(b, run).values())


def test_repeats_and_sealed_data_never_share(gpus, project):
    from sendit.application.compiler import Compiler, Selection, gather_facts, repeat_job
    from sendit.application.orders import OrderBuilder

    document = project.document()
    plan = Compiler(document, gather_facts(document, project.root)).plan(Selection(seeds=(1, 2)))
    first, second = [job for job in plan.jobs if job.stage == "train"]
    builder = OrderBuilder(None, None)
    group = builder._compile_group(document, first)
    assert group is not None and group == builder._compile_group(document, second)
    assert builder._compile_group(document, repeat_job(first)) is None
    data = next(job for job in plan.jobs if job.datasets).datasets[0]
    sealed = first.model_copy(update={"datasets": (data.model_copy(update={"sealed": True}),)})
    assert builder._compile_group(document, sealed) is None
