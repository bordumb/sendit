"""One job across several machines, with both launchers."""

import os
import signal
from pathlib import Path

import pytest

from sendit.application.state import JobStatus

STUDY = """
[study]
name = "wide"
entrypoint = "tiny.runner:run_stage"

[code]
root = "src"
include = ["tiny", "torch"]

[[stages]]
name = "pretrain"
outputs = [{ name = "weights", path = "weights.json" }]
resources = { nodes = 2, cpus = 1 }
launcher = "LAUNCHER"
timeout = "60s"
checkpoint_every = "1s"
"""
# Every process adds its rank over a real connection, as a training step would.
RUNNER = """
import json, os, socket, time

def gather(rank, size, address, port):
    if rank == 0:
        door = socket.create_server((address, port))
        links = [door.accept()[0] for _ in range(size - 1)]
        total = sum(int(link.recv(20)) for link in links)
        for link in links:
            link.sendall(str(total).encode())
        return total
    for _ in range(200):
        try:
            link = socket.create_connection((address, port), timeout=20)
            break
        except OSError:
            time.sleep(0.05)
    link.sendall(str(rank).encode())
    return int(link.recv(20))

def run_stage(ctx):
    me = ctx["distributed"]
    where = os.environ.get("JAX_COORDINATOR_ADDRESS")
    if where:
        assert where == f"{me['address']}:{me['port']}"
        assert os.environ["JAX_NUM_PROCESSES"] == str(me["world_size"])
        assert os.environ["JAX_PROCESS_ID"] == str(me["rank"])
    total = gather(me["rank"], me["world_size"], me["address"], me["port"] + 3000)
    step = ctx["resume_step"]
    while step < ctx["params"].get("steps", 0):
        step += 1
        time.sleep(0.1)
        if ctx["checkpoint_due"]():
            with open("state.json", "w") as f:
                json.dump(step, f)
            ctx["save_checkpoint"]("state.json", step=step)
    if me["rank"] == 0:
        with open("weights.json", "w") as f:
            json.dump(total, f)
    return {"total": total, "world": me["world_size"], "resumed": ctx["resume_step"]}
"""
# Stands in for PyTorch's launcher: same options, same variables, no PyTorch.
TORCHRUN = """
import os, subprocess, sys

words = dict(w[2:].split("=", 1) for w in sys.argv[1:] if w.startswith("--"))
script = [w for w in sys.argv[1:] if not w.startswith("--")]
nodes, each = int(words["nnodes"]), int(words["nproc-per-node"])
running = []
for local in range(each):
    env = {**os.environ, "TORCHELASTIC_RUN_ID": "x", "LOCAL_RANK": str(local),
           "RANK": str(int(words["node-rank"]) * each + local), "WORLD_SIZE": str(nodes * each),
           "MASTER_ADDR": words["master-addr"], "MASTER_PORT": words["master-port"]}
    running.append(subprocess.Popen([sys.executable, *script], env=env))
sys.exit(max(p.wait() for p in running))
"""


@pytest.fixture
def wide(project):
    def build(launcher):
        project.study.write_text(STUDY.replace("LAUNCHER", launcher))
        project.runner.write_text(RUNNER)
        folder = project.root / "src/torch/distributed"
        folder.mkdir(parents=True)
        (project.root / "src/torch/__init__.py").write_text("")
        (folder / "__init__.py").write_text("")
        (folder / "run.py").write_text(TORCHRUN)
        return project

    return build


@pytest.mark.parametrize("launcher", ["jax", "torchrun"])
def test_two_machines_work_on_one_job(bench, wide, launcher):
    wide(launcher)
    b = bench()
    done = b.finish(b.submit(target={"nodes": 2}))
    assert done.outcome == "done", b.describe()
    (state,) = done.jobs.values()
    assert state.result["values"] == {"total": 1, "world": 2, "resumed": 0}
    assert len(set(state.result["nodes"])) == 2 and "weights" in state.result["outputs"]


def test_losing_one_of_two_machines_resumes_on_a_full_set(bench, wide):
    project = wide("torchrun")
    project.edit("[[stages]]", "[params]\nsteps = 40\n\n[[stages]]")
    b = bench()
    run_id = b.submit(target={"nodes": 2})
    state = next(iter(b.run(run_id).jobs.values()))
    b.until(lambda: state.checkpoint is not None)
    lost = state.places[1].node
    # Losing the power: the agent and everything it started end at once.
    folder = Path(b.provider._root) / lost
    for pid in sorted(processes_in(folder)):
        os.kill(pid, signal.SIGKILL)
    os.kill(b.node_pid(lost), signal.SIGKILL)
    done = b.finish(run_id, timeout=90)
    assert done.outcome == "done", b.describe()
    assert state.status is JobStatus.DONE and state.attempt == 2
    assert state.result["values"]["resumed"] > 0
    assert lost not in state.result["nodes"] and len(set(state.result["nodes"])) == 2


def processes_in(folder):
    import subprocess

    listed = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return [int(line.split()[0]) for line in listed.splitlines() if str(folder) in line
            and "sendit-agent" not in line]  # fmt: skip


def test_a_wide_job_is_not_starved_by_small_ones(bench, wide):
    project = wide("jax")
    text = project.study.read_text()
    small = '\n[[stages]]\nname = "small"\ntimeout = "60s"\nresources = { cpus = 1 }\n'
    project.study.write_text(text + small + "\n[matrix]\nseeds = [1, 2, 3]\n")
    project.runner.write_text(
        RUNNER.replace("def run_stage(ctx):", "def run_stage(ctx):\n"
                       "    if ctx['task'] == 'small':\n        return json.loads('{\"ok\": 1}')")
    )  # fmt: skip
    b = bench()
    done = b.finish(b.submit(target={"nodes": 2, "node": {"cpus": 1}}))
    assert done.outcome == "done" and len(done.jobs) == 6
