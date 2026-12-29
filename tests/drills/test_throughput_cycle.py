"""A complete free exploratory cycle from new study to repeatable verification."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from test_versions_cli import ask
from test_versions_cli import repo as repo

BASE = Path(__file__).resolve().parents[2]
RUNNER = """
from pathlib import Path
from .framing import Layout, encode

def run_stage(ctx):
    count=ctx["params"]["count"]
    parts=[f"{i}.bin" for i in range(count)]
    root=Path("bank")
    root.mkdir()
    with ctx["phase"]("training",items=10):
        weights=list(range(10))
    if STAGE:
        ctx["declare_output"]("bank",parts)
    with ctx["phase"]("evaluation",items=count):
        for i,name in enumerate(parts):
            raw=bytes([i,*weights])*8192
            dest=root/name
            with ctx["phase"]("encoding",bytes=len(raw)):
                dest.write_bytes(encode(Layout(name,(8192,11),"u1","little",(0,1)),raw))
            if STAGE:
                ctx["stage_output"]("bank",name,dest)
    return {"examples": count}
"""
CHECKS = """
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,"src")
from timer_demo.framing import Layout, decode
from sendit.timing import phase
name=sys.argv[1]
root=Path(sys.argv[2])
work=Path(sys.argv[3])
if name=="gate":
    if (work/"resource-request.json").is_file():
        request=json.loads((work/"resource-request.json").read_text())
        observed=dict(request["observed"]["train"],cpus=1,host_gib=.1,scratch_bytes=10**6)
        projected=dict(observed,output_bytes=2**20,seconds=60.,transfer_seconds=1.)
        report=dict(version="1",binding=request["binding"],coverage="passed",basis="analytical",
            assumptions="11 byte rows, 8192 rows per part, max 8 parts, checked all IDs",
            missing=[],startup_seconds=60,teardown_seconds=1,lease_usd=0,
            stages=dict(train=dict(observed=observed,projected=projected)))
        (work/"resource-report.json").write_text(json.dumps(report))
elif name=="review":
    assert (work/"replay.txt").read_bytes()==(work/"analyze.txt").read_bytes()
else:
    count=SMOKE if name=="verify" else 8
    assert len(list(root.rglob("*.bin")))==count
    h=hashlib.sha256()
    with phase("verification",items=count):
        for i in range(count):
            part=f"{i}.bin"
            frame=next(root.rglob(part)).read_bytes()
            raw=decode(Layout(part,(8192,11),"u1","little",(0,1)),frame,limit=90112)
            assert raw==bytes([i,*range(10)])*8192
            h.update(raw)
    (work/(name+".txt")).write_text(h.hexdigest())
"""


@pytest.mark.parametrize(("stage", "count"), [(False, 8), (True, 8), (True, 2)])
def test_cycle(repo, capsys, monkeypatch, stage, count):
    code, made = ask(capsys, "new", "timer-demo")
    assert code == 0
    monkeypatch.chdir(made["folder"])
    pkg = Path("src/timer_demo")
    (pkg / "runner.py").write_text(f"STAGE={stage}\n" + RUNNER)
    (pkg / "framing.py").write_bytes((BASE / "examples/throughput/framing.py").read_bytes())
    Path("study.toml").write_text(f"""
[study]
name = "00001_timer-demo"
entrypoint = "timer_demo.runner:run_stage"
[code]
root = "src"
include = ["timer_demo"]
[params]
count=8
[practice]
seeds=[1]
params={{ count=1 }}
[smoke]
seeds=[2]
params={{ count={count} }}
[matrix]
seeds=[3]
[[stages]]
name="train"
outputs=[{{name="bank",path="bank"}}]
resources={{cpus=1}}
timeout="2m"
""")
    Path("check.py").write_text(f"SMOKE={count}\n" + CHECKS)
    hooks = ["reduced_smoke = " + str(count < 8).lower()]
    for key in ("verify", "smoke_gate", "replay", "analyze", "review"):
        cmd = [sys.executable, "check.py", key.removeprefix("smoke_"), "{artifacts}", "{work}"]
        hooks.append(f"{key} = " + json.dumps(cmd))
    Path("pipeline.toml").write_text("\n".join(hooks))
    code, result = ask(capsys, "pipeline", "--config", "pipeline.toml")
    assert code == 0, result
    assert result["decision"] == "review gate passed"
    assert all(ev["status"] == "passed" for ev in result["phases"])
    folder = Path(result["receipt"]).parent
    digest = hashlib.sha256(b"".join(bytes([i, *range(10)]) * 8192 for i in range(8))).hexdigest()
    assert (folder / "replay.txt").read_text() == digest
    code, report = ask(capsys, "profile", "--last", "3")
    assert code == 0
    assert report["spent_usd"] == 0 and report["local_seconds"] > 0
    assert report["phases"]["encoding"]["seconds"] > 0
    assert all(m["source"] == "system" for row in report["runs"] for m in row["workers"].values())
    assert (
        sum(1 for row in report["runs"] for hook in row.get("hooks", []) if hook["intervals"]) == 3
    )
    if destination := os.getenv("SENDIT_BENCH_RECORD"):
        with Path(destination).open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        staged=stage,
                        smoke=count,
                        seconds=result["wall_seconds"],
                        digest=digest,
                        main=8,
                        usd=report["spent_usd"],
                        failures=0,
                    )
                )
                + "\n"
            )
