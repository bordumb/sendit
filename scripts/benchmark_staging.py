"""Time a local two-stage job through teardown and a fresh verified export.

Run with PYTHONPATH=src:tests:tests/drills python scripts/benchmark_staging.py.
Tests supply the coordinator harness and producer. Each run starts with an empty
store. Delays model useful work and one wait per file on the private relay.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from conftest import Project
from rig import Bench
from test_staging import RUNNER, configure, exported

from sendit.adapters.agent.binary import agent_binary
from sendit.adapters.agent.link import receive_file, send_file
from sendit.adapters.cli import show

SIZE = 1 << 20
COMPUTE = 0.16
TRANSFER = float(os.getenv("BENCHMARK_DELAY", "0.12"))


def _receive(*args: Any, **kwargs: Any) -> str:
    if TRANSFER:
        time.sleep(TRANSFER)
    return receive_file(*args, **kwargs)


def _sample(folder: Path, staged: bool) -> dict[str, Any]:
    project = Project(folder / "fixture")
    configure(project, staged, delay=COMPUTE, size=SIZE)
    bench = Bench(project, shared=False, relay=(send_file, _receive))
    start, cpu = time.perf_counter(), time.process_time()
    try:
        run = bench.finish(bench.submit(seeds=(1,)))
        assert run.outcome == "done", bench.describe()
        assert len(bench.attempts(run.id)) == 2
        _, digest = exported(bench, run)
        elapsed = time.perf_counter() - start
        usage = bench.job(run.id, "seed-1-train").result["usage"]
        zero = usage["agent_zero"]
        overlap = sum(
            max(
                0.0,
                min(part["end"] - zero, phase["end"]) - max(part["start"] - zero, phase["start"]),
            )
            for part in usage["staging"]
            for phase in usage["telemetry"]["spans"]
            if phase["name"] == "evaluation"
        )
        return {
            "mode": "staged" if staged else "serial",
            "delay": TRANSFER,
            "helper_sha256": hashlib.sha256(agent_binary().read_bytes()).hexdigest(),
            "cpu_seconds": time.process_time() - cpu,
            "seconds": elapsed,
            "job_seconds": usage["seconds"],
            "finalization_seconds": usage["artifact_seconds"],
            "overlap_seconds": overlap,
            "bytes": SIZE * 4,
            "sha256": digest,
            "decision": 1,
            "attempts": 2,
            "failures": 0,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (2**20 if sys.platform == "darwin" else 1024),
        }
    finally:
        bench.close()


def main() -> None:
    """Alternate matched pairs and retain every sample, including regressions."""
    show.Mode.json = True
    if len(sys.argv) == 2:
        with tempfile.TemporaryDirectory() as folder:
            print(json.dumps(_sample(Path(folder), sys.argv[1] == "staged")))
        return
    samples = []
    result = {}
    for delay in (0, TRANSFER):
        for i in range(3):
            modes = ("serial", "staged")
            for mode in reversed(modes) if i % 2 else modes:
                raw = subprocess.check_output(
                    [sys.executable, __file__, mode],
                    env={**os.environ, "BENCHMARK_DELAY": str(delay)},
                )
                samples.append({"pair": i + 1, **json.loads(raw)})
        for mode in modes:
            rows = [s for s in samples if s["mode"] == mode and s["delay"] == delay]
            seconds = [s["seconds"] for s in rows]
            result[f"{mode}_{delay}s"] = {
                "median": statistics.median(seconds),
                "range": [min(seconds), max(seconds)],
                "overlap_median": statistics.median(s["overlap_seconds"] for s in rows),
            }
    assert len({sample["sha256"] for sample in samples}) == 1
    assert len({sample.pop("helper_sha256") for sample in samples}) == 1
    print(
        json.dumps(
            {
                "base_revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "helper": json.loads(subprocess.check_output([agent_binary(), "version"])),
                "helper_sha256": hashlib.sha256(agent_binary().read_bytes()).hexdigest(),
                "uv_lock": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
                "cargo_lock": hashlib.sha256(Path("agent/Cargo.lock").read_bytes()).hexdigest(),
                "producer_sha256": hashlib.sha256(RUNNER.encode()).hexdigest(),
                "provider": "local, private relay, empty store, fresh coordinator",
                "threads": "one producer, one uploader per staged job",
                "window": int(os.getenv("SENDIT_GET_WINDOW", "2")),
                "usd": 0,
                "gpus": 0,
                "vram": None,
                "image": None,
                "platform": platform.platform(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
                "seed": 1,
                "compute_delay": COMPUTE,
                "samples": samples,
                "seconds": result,
                "resources": "coordinator process only, including fixture and imports",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
