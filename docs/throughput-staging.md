# Transfer completed files while the job continues

Use this when the producer can close individual files well before finishing. Measure the complete run first. Rechecking every file and keeping immutable snapshots costs CPU and disk space. Staging is optional and ordinary file outputs need no changes.

## Declare a directory and write its parts

Declare one output in the producing stage of `study.toml` as usual.

```toml
outputs = [{ name = "payload", path = "pieces" }]
```

Use stable relative file names as part IDs. List every ID in the required manifest order before submitting any part. The sample writes a small directory that can also be saved normally when the helper lacks staging support.

```python
from pathlib import Path


def run_stage(ctx):
    if ctx["distributed"]["rank"] != 0:
        return {}
    ids = ["000.bin", "001.bin", "002.bin"]
    folder = Path(ctx["scratch_dir"]) / "pieces"
    folder.mkdir()
    stage = ctx.get("stage_output") if ctx["params"].get("overlap", False) else None
    if stage:
        ctx["declare_output"]("payload", ids)
    for i, part_id in enumerate(ids):
        path = folder / part_id
        path.write_bytes(bytes([i]) * 1024)
        if stage:
            stage("payload", part_id, path)
    return {"count": len(ids)}
```

Set `overlap = true` under `[params]` to opt into this example. Set it to false to roll back independently of the network window. Only rank zero can submit parts. Multi-node jobs and older helpers omit the callbacks and take the ordinary final-directory path here. This fallback assumes that the complete directory is available and independently checkable at job exit. Never catch and ignore a failed submission.

The coordinator supports its usual private shared folder, relay and configured direct object store. A shared folder skips network transfer. The code uses no additional destination or public link. A downstream task can open each file under `Path(ctx["inputs"]["train"]["payload"])` if the producing task is named `train`. Exports retain the `pieces/` paths. Use the declared IDs when consuming in order. Filesystem enumeration order is unspecified. Choose lexicographic IDs if the serial and staged tree manifests must also hash identically.

## Limits and failure behavior

- Supply a nonempty list or tuple of unique relative names, up to 512 UTF-8 bytes per ID and 4,096 IDs across staged outputs in a job. Use regular files of at most 128 MiB each. Links, absolute IDs and empty, `.` or `..` components are rejected.
- Close each file before submission and retain it unchanged until the job exits. The call waits for a local snapshot and an upload slot. A single uploader can transfer one part while the next is being snapshotted or waiting, at most 256 MiB of outstanding files per attempt. The channel has no additional backlog. Provision storage for the **whole** directory, cached copies, scratch files and concurrent jobs.
- Submitting identical bytes and executable permission for the same ID is idempotent. Changes, undeclared paths, missing or extra files, a conflicting declaration or an upload refusal fail the attempt. The agent rechecks the final directory, lengths and SHA-256 values after successful producer exit.
- Before commit, the coordinator verifies the result, ordered folder manifest and all referenced blobs. It rechecks the run's active machine, job, attempt and coordinator epoch. Only the normal write-once commit makes the result reusable. Downstream jobs, score visibility, export and checkpoint handling keep their existing gates.
- Cancellation, lease expiry or replacement invalidates the staged attempt. A blocked direct PUT can finish in the background, but its late response cannot publish a result. Orphaned content-addressed bytes can remain in the private cache. They have no result or checkpoint entry, and another job may reference the same bytes. The agent never deletes shared data on a failed job. No extra lease or upload service is requested.

## Local comparison

[All samples and environment details](throughput-staging.json) come from three alternating pairs per condition. Each invocation used an empty store, one seed, four 1 MiB files and a 160 ms wait per file to model evaluation. The delayed relay added 120 ms before each file download. Both modes used the same two-request network window. Elapsed time runs from coordinator submission through both jobs, machine release, fresh export, byte checks and the replay decision. Overlap is the intersection of measured evaluation and upload intervals on the worker clock.

| Relay | Publication | Elapsed median (range), s | Median overlap, s |
|---|---|---:|---:|
| Local | Final directory | 2.409 (2.332–2.545) | 0 |
| Local | Staged | 2.105 (1.995–2.171) | 0.123 |
| 120 ms added | Final directory | 3.156 (3.090–3.398) | 0 |
| 120 ms added | Staged | 2.848 (2.733–3.208) | 0.490 |

All 12 invocations produced identical canonical bytes and decisions, with two successful attempts apiece, no stranded machines and zero provider cost. Coordinator peak resident memory ranged from 70.6 to 76.6 MiB. Worker peak RAM was unmeasured. Timing includes local contention, startup and finalization, so the change in total elapsed time differs from measured overlap. These synthetic measurements cannot predict cloud training or full research pipeline speed.

Reproduce from the repository root with a rebuilt local helper and the test dependencies installed.

```bash
cargo build --release --manifest-path agent/Cargo.toml
PYTHONPATH=src:tests:tests/drills SENDIT_GET_WINDOW=2 uv run python scripts/benchmark_staging.py
uv run pytest tests/agent/test_staged_outputs.py tests/drills/test_staging.py
```

The drills also stop a producer before finalization, refuse a manifest, interrupt a direct transfer, corrupt verification and inject disk exhaustion during commit. They check downstream cancellation, absence of a reusable commit or exported result, attempt counts and provider teardown.
