"""Time the worker timer itself in isolation using only the standard library."""

import json
import platform
import runpy
import statistics
import tempfile
import time
from pathlib import Path


def measure():
    """Alternate order with a matched computation, including the cost of writing intervals."""
    phase = runpy.run_path(str(Path(__file__).resolve().parents[1] / "agent/shim/sendit_shim.py"))[
        "_phase_timer"
    ]
    samples = []
    for trial in range(3):
        pair = {}
        with tempfile.TemporaryDirectory() as folder:
            timer = phase(str(Path(folder) / "scratch"), 0)
            for enabled in (False, True) if trial % 2 == 0 else (True, False):
                start = time.perf_counter()
                total = 0
                for index in range(500):
                    if enabled:
                        with timer("evaluation", items=1000):
                            total += sum(range(index, index + 1000))
                    else:
                        total += sum(range(index, index + 1000))
                pair["timed" if enabled else "reference"] = time.perf_counter() - start
                assert total == 374500000
            assert len((Path(folder) / "phase-0.jsonl").read_text().splitlines()) == 500
        samples.append(pair)
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        samples=samples,
        median_overhead_us_per_interval=statistics.median(
            (p["timed"] - p["reference"]) * 2000 for p in samples
        ),
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
