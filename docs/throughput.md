# Shorter time to a verified result

[Spec 0009](spec/0009_research_throughput.md) extends the [0007 workflow](spec/0007_optimizations.md#usage). Existing studies can continue using the individual commands. Keep one working reference, change one thing at a time and check the full pipeline after combining changes.

## Choose what to enable

| Operation | Sendit behavior | Experiment responsibility and rollback |
|---|---|---|
| Timing | Doctor reports helper support. Receipts and profiles combine worker intervals and trusted hook durations. | Label expensive regions. Omit timers to return to coarse stage estimates. |
| [Reduced smoke](throughput-smoke.md) | With `reduced_smoke = true` the pipeline checks a fresh bound report before main. | Prove coverage, full-size assembly and conservative scaling. Restore full smoke before removing the flag. |
| [Relay downloads](throughput-transfers.md) | Two outstanding reads per connection. Current helpers negotiate binary bodies and optional compression. Legacy helpers retain Base64. PUTs remain serial. | For serial Base64 set `SENDIT_GET_WINDOW=1 SENDIT_GET_FORMAT=base64 SENDIT_GET_COMPRESSION=off` before coordinator startup. |
| [Staged output](throughput-staging.md) | Only a complete, verified directory from a successful current attempt becomes visible. | Declare immutable parts in order. Keep the complete directory and omit staging calls to roll back. |
| Dependency reuse | Existing image selection rules still apply. The worker reports the installation path it used. | Pin compatible locks, check effective identities and use ordinary installation for the reference. Preserve deliberate image overrides. |
| Replay, encoding and [device work](../examples/throughput/GPU.md) | The scheduler imports none of the examples. | Choose state identities, independent units, layout and device strategy. Keep serial replay, the old decoder and eager execution available. |

## Where shared code belongs

- Keep the coordinator, transport, practice checks, review packets, launch preparation, recovery, and cycle timing in Sendit. They operate on commands, receipts and opaque files.
- [Spec 0009, section 4](spec/0009_research_throughput.md#4-optional-research-helpers) assigns reusable research methods to the separate 0008 package. Start with [ordered assembly](../scripts/parallel_assembly.py), used by studies 00076–00080. Keep its entry point available for existing imports until callers migrate. [Replay grouping](../examples/throughput/replay.py) and [array framing](../examples/throughput/framing.py) are study-side examples until independent uses demonstrate a stable contract.
- Each study supplies its state identity, tensor layout, labels, thresholds, memory budget and independent reference. Neither the coordinator nor the Rust worker requires the research package.

## Measure the workflow

Build current helpers from the repository root with `scripts/build_agents.sh`. Run Sendit commands inside the study. Check `sendit doctor` and inspect the effective workers in receipts, since an existing daemon or image can still use older code.

To mark work in a mixed job, use the following pattern. Use the same labels in a trusted local hook with `from sendit.timing import phase` when the hook's Python environment includes Sendit.

```python
from contextlib import nullcontext

phase = ctx.get("phase", lambda *args, **kwargs: nullcontext())
with phase("evaluation", items=len(cases)):
    result = evaluate(cases)
    with phase("encoding"):
        write_result(result)
```

- Supported labels are `warmup`, `training`, `evaluation`, `encoding`, `artifact_transfer`, `verification`, `analysis`, `wait` and `finalization`. Use nonnegative integer `items` and `bytes` only for counts. Keep scores, identifiers, examples, secrets and paths out of timing data.
- Time batches or regions. The worker collects up to 1,024 intervals over up to 64 local ranks. Truncated or malformed samples may leave a partial trace. Look for `incomplete`, missing samples and unsupported versions. A zero sample count means unknown. Transfer details are capped at 1,024 records per attempt.
- Read `exports/workflows/<id>/receipt.json` for invocation wall time through release checks, export, replay, analysis and configured review. A release check measures the time spent checking status. Time waiting for actual teardown is already in the run. A missing scientific review leaves the decision unassessed.
- Use `sendit profile --last 20 --json` for attempts, failures, workers, queue time until the first machine request, resource observations, transfer modes, byte counts and cost. Local hook time includes subprocess startup. Nested hook intervals explain that duration without adding it again.
- `work_seconds` includes children. `covered_seconds` measures the union on one worker clock. Concurrent distinct leaf labels contribute to `overlap`. Ten seconds of evaluation and six seconds of transfer overlapping by four occupy twelve seconds. The machine breakdown divides concurrent jobs' time and charges each machine once. Summed machine time can exceed wall time.
- Worker offsets are anchored approximately at dispatch. Inspect `clock_gap_seconds` before attributing idle time. Current workers report the publication interval. Older measurements give only its duration, which is placed at the end of the job. Missing instrumentation falls back to stage names. Gaps remain unclassified. Image pulls are included in provisioning where no separate sample exists.

## Compare cold and warm starts

Capture the profile in the experiment and run the comparison with measured maintenance costs and an expected number of future uses. The numbers below are illustrative.

```bash
uv run sendit profile --last 20 --json > exports/profile.json
python3 ../../scripts/compare_startup.py exports/profile.json --build-seconds 120 --maintenance-seconds 30 --uses 10
```

Compare like hardware, backend, Python, platform, lock, pinned base and build inputs. Pin the base for both cold and warm runs. Incomplete identities are excluded. The [comparison script](../scripts/compare_startup.py) includes misses in the reuse average and reports break-even uses. Look at samples before relying on the mean.

An available image, a registry match, a configured volume and a verified cache hit convey different information. Check `candidate_count`, `registry_verified`, `source`, `verified_hit` and the selection or fallback reason. A reported incompatible Python or lock fails preparation. Legacy agents can report unknown. Use `--no-cache` to disable volume reuse. Image publication and storage purchases remain separate decisions. No production startup benefit has been established.

## Study checklist

1. Fix the input stream, main workload, masks, decisions, allowed error and reference first. Preserve training steps, every original observation, retries and release checks.
2. For smaller smoke, keep peak shapes and critical branches. Test full assembly on excluded fixtures. Require independent verification after release and conservative bounds on memory, time, output, disk and cost. Unknown scaling requires more evidence.
3. For frozen deterministic replay, [group](../examples/throughput/replay.py) by exact parent and complete state-affecting bytes. Start new roots at resets. Include random streams, masks and answer books where relevant. Restore all aliases with `Groups.restore`. Use `ordered` only for independent units, set numerical library thread counts explicitly and reserve memory for inputs, outputs and the OS before choosing `Limits`.
4. For [lossless framing](../examples/throughput/framing.py), supply the expected part ID, shape, dtype, byte order and axis permutation independently. Pass a reversible transform and inverse, cap decoded bytes and compare canonical bytes. Check every ID and the full ordered set separately.
5. Test [GPU changes](../examples/throughput/GPU.md) individually. Account for warm-up and capture. Keep eager execution where buffering would delay a required stop. Compare inputs, optimizer state, steps, gradients, predictions and decisions. Recheck peak memory before changing packing.
6. Verify reports and independent scores from fresh exports. Exercise cancellation, corruption and incomplete results. Record negative results, costs, missing samples and time to scientific review separately. Adopt a change only on the evidence for that study.

Run the [standard-library replay example](../examples/throughput/replay_demo.py) with `python -m examples.throughput.replay_demo` at the checkout root. It compares a serial implementation with exact reuse across repeated timestamps, divergent corrections, changed answer books and resets. It also restores a transposed archive and compares all 40 rows byte for byte.

## Local results

The [cycle test](../tests/drills/test_throughput_cycle.py) creates a fresh study for each configuration. Each cycle includes practice, smoke, main, release checks, export, verification, analysis and a deterministic review hook. The main always contains eight parts of 90,112 canonical bytes. The two-part smoke exercises the same fixed-size writer and decoder with less repetition. Its scaling argument applies only to this synthetic fixture.

| Configuration | Median wall time, s | Range, s |
|---|---:|---:|
| Full smoke, final directory | 9.003 | 8.349–9.258 |
| Full smoke, staged | 8.682 | 8.206–9.382 |
| Two-part smoke, staged | 8.126 | 6.896–9.376 |

[All nine cycles](throughput-cycles.jsonl) produced the same main digest and decision with zero failures and zero provider cost. They used a local arm64 Mac, Python 3.13.5, a protocol 1 helper on base revision `86adcce`, one CPU per job, system Python, no image or lock and seeds 1, 2 and 3 for practice, smoke and main. Host load varied. Peak RAM for the complete workflow was unmeasured. The ranges overlap and staging was slower in two of three full-smoke pairs. Use these results as a parity check.

- [Worker timing](throughput-timer.json) added a median 9.13 microseconds per interval in three paired 500-interval loops. This measurement covers the worker timer and file write alone.
- [Relay transfer](throughput-transfers.md) took 17.934 s serial and 8.607 s at window two for 238 MiB with 50 ms simulated delay. [Staging](throughput-staging.md) cut a separate four-file delayed local run from 3.156 s to 2.848 s at the median.
- On archived 00065 outputs the full verification and analysis medians were 65.715 s for smoke and 72.520 s for main, three samples each. All 13 tables and decisions matched each time. Substituting those times into the historical 45 min 54 s receipt projects about 32 min 11 s if every other phase stays unchanged. The new measurements exclude outer interpreter startup and temporary input copying. The original serial run was measured once.
- Three paired full-archive trials on the excluded 00065 smoke reduced total export size from 249,268,282 to 163,256,474 bytes (34.51%) with exact restoration of all five arrays. Median encoding fell from 24.79 to 9.12 s. Decoding rose from 1.06 to 2.89 s. Maximum process RSS rose from 1569.1 to 1691.6 MiB. The comparison includes layout, compression and framing together.
- The 9–14 minute production target remains open. The archived main training phase alone took 876.58 s. The live follow-up below changed the workload. Do not multiply component improvements.

Reproduce one local cycle per configuration from the checkout with test dependencies installed. Use a fresh record path for each benchmark series. The record is append-only. Repeat in reverse order for the second trial, then forward for the third.

```bash
PYTHONPATH=src SENDIT_BENCH_RECORD=/tmp/sendit-cycles.jsonl python -m pytest -q tests/drills/test_throughput_cycle.py
python scripts/benchmark_phase_timer.py
PYTHONPATH=src python -m pytest -q tests/unit/test_throughput_examples.py tests/unit/test_phase_accounting.py
```

## A live exploratory cycle

On 28 December 2026 study 00066 ran on three separate single-A100 leases. The first smoke finished its 15 updates but failed exact serial versus grouped CPU replay. A discrepancy of about 7.3e−12 left the winning label unchanged. Matching CPU batch width to the serial implementation eliminated the discrepancy in the checked cases. The verifier kept exact equality. All seven study test groups, practice and a fresh verification of the original export passed before the next workflow.

| Interval | Successful workflow |
|---|---:|
| Startup checks through smoke verification and replan | 166.2 s |
| Main including machine release | 605.6 s |
| Catalog and export | 2.4 s |
| CPU replay | 152.1 s |
| Analysis and independent recount | 67.7 s |
| Total including small gaps | 994.8 s |

- The main study timer included 242.37 s of training, 79.96 s of evaluation and 16.19 s of encoding. Publication added 196.53 s. The two-request relay moved a 395,460,306-byte bank in 191.81 s. The two separate installations cost about 77 s combined. The study used the original archive layout and final-file publication.
- The successful attempt took 16 min 35 s. The two paid workflows totaled 19 min 39 s. With intervening checks and repair, elapsed time reached 23 min 43 s. All machines were released. Total estimated charges were $0.5395. Scientific review followed separately.
- The improved training clock used the new study's fixed-shape graphs. Correctness checks included eager shadow passes on every smoke step and both endpoints per scale in main. Independent CPU checks matched 53,673,984 winners and 18,432 decisions. The previous 45 min 54 s study evaluated fewer models on main and more worlds on smoke. This comparison cannot estimate the effect of turning one feature on.
- The second smoke recomputed its results, yet the store already held the large file. The automatic transfer projection of 60 s was too short. An independent check using the earlier cold measurement allowed 405 s before main ran. The subsequent [transfer coverage check](throughput-smoke.md#if-the-smoke-reuses-stored-output) requires a separate cold bound for unmatched remote bytes.
- Previously, a repeated job ID could display a prior immutable commit's scalar values beside the new attempt's artifacts. Fresh results now report their own values and digest. Ordinary reuse still loads the first saved commit. Earlier historical records are unchanged. Inspect each exported record when auditing an older repeated smoke.
- These timings used an unpublished development workload. For users with the local study, the complete records are in `experiments/00066_expanding-write-directions/docs/notes/workflow-timing.md` and `exports/cycle.json`. Reproduce the public local checks above independently.

## Work between studies

- [Prepare follow-up tests and run independent analyses in parallel](parallel-reviews.md)
- [Group and verify reusable GPU environments](environment-reuse.md)
- [Recover an interrupted pipeline after smoke release](recovery.md)
- [Qualify a smaller smoke panel](throughput-smoke.md)

### Routine for overlapping work

1. Keep the runner and scientific inputs fixed for the lifetime of a pipeline. Develop and test optimizations in an isolated worktree. Promote changes between runs with before and after measurements on comparable workloads.
2. Run `sendit doctor --target TARGET` to check the selected provider and store along with local requirements. Use untargeted doctor for a full connection inventory. A failure on another provider need not block the selected one.
3. Prepare outcome-dependent follow-ups and excluded fixtures while a lease is active. Limit concurrent CPU work during replay. Defer work that could change the active study, compete with verification or start another rental.
4. After release, replay and analysis, run independent breakdowns together. Let reviewers inspect the same evidence independently. Record dissent, get the critic's response last and write down the decision before selecting a follow-up.
5. Track time from invocation to verified evidence, evidence to decision, and decision to the next launch. Count interruptions and repairs. Use worker setup times and measured image hits to decide whether reuse actually helps.

### Compare end-to-end intervals

Run the offline [interval report](../scripts/measure_cycles.py) on a continuous sequence of completed studies with timed workflow receipts. Provide the actual folders in place of the examples.

```bash
python3 scripts/measure_cycles.py experiments/00001_first experiments/00002_second
```

It uses the end of each workflow with a released main, passed replay and passed analysis as the boundary. The first verified result starts the clock. Time inside subsequent pipeline invocations includes failed attempts. Time outside them may include offline verification, user pauses, analysis, review, preparation and implementation. The script cannot distinguish those causes. It reports failures after the final result separately. A completed review phase can still leave the scientific decision unassessed.

Include all intervening receipts. Omitted workflows would count toward outside time. Use one nonoverlapping timeline on a single stable clock. An unfinished or untimed pipeline, absent prerequisite or overlap prevents a comparison. The report reads local receipt metadata only. Verify scientific evidence separately.

See [the end-to-end preparation guide](practice-packet.md) for a fresh single-job practice export, independent checks and reusable review evidence.
