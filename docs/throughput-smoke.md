# Guard a reduced smoke

Use this opt-in contract when a smaller smoke needs to justify launching the full main workload. It applies to the exploratory [pipeline](spec/0007_optimizations.md#run-and-verify). Ordinary workflows, individual commands and offline verification still work without a report.

In the explicitly trusted checks TOML, configure both hooks. Keep the usual main replay, analysis and independent review commands.

```toml
version = "coverage-1"
reduced_smoke = true
auto_size = false
max_output_bytes = 4294967296  # optional, across the whole main export
verify = ["python3", "verify.py", "{artifacts}", "{run}"]
smoke_gate = ["python3", "coverage.py", "{artifacts}", "{work}", "{run}"]
```

1. Document which dimensions may shrink. Preserve peak shapes and every important branch, logging path, transfer and scoring path. Validate full assembly on excluded data, including boundaries, ties and failures. Keep the entire main workload.
2. Run the usual capped pipeline. After smoke release, Sendit verifies the fresh export hashes and runs `verify`. That hook must independently check the smoke results. It can save measurements in `{work}`.
3. Before `smoke_gate`, Sendit writes `{work}/resource-request.json`. The gate must check coverage and supply its own scaling model, then write a new `{work}/resource-report.json` and exit zero. Never copy answers from an earlier invocation. Neither `--approve-smoke` nor spending consent bypasses these checks.
4. Sendit replans and checks the report before submitting main. Read `receipt.json` for the request, report digest, validated fields and any refusal reason. Smoke evidence stays out of scientific selection. A resource pass leaves the research decision unassessed.

## Gate interface

The request includes the run, artifact manifest digest, verifier version and executable hash identity, effective environment and runtime digests, budget, storage limits, per-stage job counts, resources, timeouts, packing and observed lower bounds. Its `binding` covers this invocation and the planned submissions, including the target, dependency build, resolved image, reuse and candidate packing. Copy this opaque string into the response. Sendit compares against its in-memory request. It rejects changed inputs, target settings and runtime identities. A locked environment needs worker evidence for the observed lock and Python. A remote store needs a coordinator that reports its single-file limit.

For example, the final step of a study's gate could be

```python
import json
import sys
from pathlib import Path

artifacts, work = map(Path, sys.argv[1:3])
request = json.loads((work / "resource-request.json").read_text())
if request["run"] != sys.argv[3]:
    raise ValueError("wrong smoke")
# Study-owned code must check the exports and excluded full fixture.
report = verify_coverage_and_bound_main(artifacts, request)
report.update(version="1", binding=request["binding"])
with (work / "resource-report.json").open("x") as stream:
    json.dump(report, stream, allow_nan=False)
```

The following one-stage response illustrates the complete schema. Replace the binding and supply measured values. The example assumes 4 cases grow to 32 and each contributes at most 32 MiB of retained output. The fixed memory allocation stays the same.

```json
{
  "version": "1",
  "binding": "0000000000000000000000000000000000000000000000000000000000000000",
  "coverage": "passed",
  "basis": "analytical",
  "assumptions": "Full excluded assembly passed. Fixed buffers and at most 32 MiB per case, including metadata. Timing includes cold startup and margin.",
  "missing": [],
  "stages": {
    "train": {
      "observed": {
        "cpus": 1, "host_gib": 0.1, "vram_gib": 1,
        "scratch_bytes": 1048576, "output_bytes": 134217728,
        "seconds": 10, "transfer_seconds": 1
      },
      "projected": {
        "cpus": 1, "host_gib": 0.1, "vram_gib": 1,
        "scratch_bytes": 8388608, "output_bytes": 1073741824,
        "seconds": 90, "transfer_seconds": 10
      }
    }
  },
  "startup_seconds": 60,
  "teardown_seconds": 15,
  "lease_usd": 1
}
```

- Use one entry per stage, taking maxima across its tasks, arms and partitions. Quantities are per job on one machine, with VRAM per device. Include resident buffers in host RAM. Sendit additionally charges the full retained output against both RAM and disk. Count every exported byte including records, metrics and checkpoints. Use GiB for RAM and VRAM, whole bytes for scratch and output, CPU cores, seconds and USD. Use zero VRAM for CPU stages.
- `seconds` must cover the measured job duration. Sendit adds the transfer allowance, even when some transfer already overlaps computation. Include stalls, warm-up, initialization, safety margin and retry exposure in the bounds. Startup and teardown apply once to the whole main run. For a leased target, both must be positive. Use zero cost on free targets.
- Use `coverage` of `passed`, `failed` or `unknown` and a `basis` of `analytical`, `second_size` or `unsupported`. Explain evidence in `assumptions` without secrets or scores. List missing quantities in `missing`. Only passed coverage with supported scaling and an empty list advances. Never substitute zeros for missing values. Invalid fields, negative or nonfinite quantities, duplicate keys, symlinks and reports over 256 KiB fail closed.

## Bounds and recovery

Each projection must cover its observed maximum, which must cover the available smoke readings. The scheduler reserves CPU and shareable VRAM per job. Sendit checks these reservations and declared host RAM, plus machine capacity and concurrent host use. It bounds concurrency by CPU reservations when the target specifies CPUs, GPU seats across all possible machine sizes, and job count. With two concurrent jobs, the example requires at least 2.2 GiB of host RAM even though device use is unchanged. A 2 GiB host fails.

Every projected CPU requirement must fit its job's CPU request. A shared GPU job must also fit its VRAM reservation. At each placement, [NodeLoad.try_place](../src/sendit/domain/placement.py) sums CPU reservations on the host and VRAM reservations on each actual device, including jobs from other stages. A four-seat cap on a 16 GiB GPU cannot admit three jobs reserving 6 GiB each. Jobs without VRAM reservations hold a whole device, and a seat count without a VRAM reservation is invalid.

The conservative check allows all main outputs to remain on one worker alongside simultaneous scratch, charges the full export against local free space, and checks each job's total output against the store's single-file limit. It sums projected job and transfer times without assuming parallel speedup. The result plus startup and teardown must fit the nonrenewing lease and the reported dollar bound at the maximum permitted fleet rate. The main ceiling must still fit alongside the entire reserved smoke allowance. These upper bounds can reject a workload that would fit with more precise placement or overlap information.

Enable `auto_size = true` only for representative measurements. It proposes in-memory one-GPU sharing subject to stricter study limits. A failed projection stops the launch. To recover, run a new workflow with a validated conservative plan or restore a representative full smoke before removing the opt-in settings. Sendit never edits the manifest, retries the experiment to repair evidence or authorizes spending through this gate.

The [synthetic tests](../tests/drills/test_resource_report.py) exercise the real compiler, trusted hooks and replan with a fake paid provider, plus a two-stage local CPU pipeline.

### If the smoke reuses stored output

A fresh computation can produce the same bytes as an earlier run. When the store already has the bytes, the worker may spend only seconds publishing a large archive. Scaling those seconds by the ratio of export sizes understates the time to move new data.

For each remote stage, read `transfer_coverage` from the resource request. `export_bytes` and `unmatched_bytes` sum the stage's exported files. Sendit matches a file to a successful relay download or direct upload by job, digest and length. Each transfer counts at most once. Unobserved, truncated and old measurements can leave unmatched bytes. Local workflows are exempt.

- When `unmatched_bytes` is positive, supply `cold_transfer_seconds` alongside `observed` and `projected` for that stage. Bound a complete uncached main transfer using an independent measurement or a justified conservative network bound. Record the basis in `assumptions`. If evidence is unavailable, stop.
- The projected transfer allowance must cover that positive bound. Recalculate the duration, dollar projection and lease checks. Even full byte coverage does not mean final publication time includes earlier staged transfers. Include those intervals independently.
- For example, a fresh smoke transferring only 106,318 bytes of metadata cannot time a 45,174,408-byte archive that is already present. A separate full transfer on the same target can inform the cold bound. Preserve both observations.
