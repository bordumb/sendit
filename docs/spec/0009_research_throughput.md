# 0009 · Shorter time to a verified experiment result

**Status** — Implemented on the cycle-time branch. See the [operator guide and local measurements](../throughput.md). One live A100 pipeline finished in 16 min 35 s after a failed attempt. The 9–14 minute target remains open. Extends [0007](0007_optimizations.md). The optional research helpers belong with the separate 0008 library. Neither project has to wait for the other.

**Objective** — Cut the elapsed time from starting an exploratory pipeline to an independently checked result. Preserve the research question, full main workload, evidence, safety checks and spending limits. Count failed attempts and time spent waiting for resources.

## 1. Who owns what?

| Work | Sendit core · repository implementation | Optional research library · separate package | Per experiment · standing responsibility |
|---|---|---|---|
| Timing | Record intervals, bytes, overlap, cost and missing measurements in receipts and profiles | Optional timers around reusable operations | Mark phases inside a job and supply comparable workloads |
| Smaller smoke | Accept resource evidence, validate projections, guard automatic sizing and replan | None required | Select representative cases, prove coverage, verify a full excluded fixture and supply scaling assumptions |
| CPU replay | Time and bound the existing trusted hooks | Deterministic prefix indexing, ordered independent work, inverse mapping | Define state identity and legal reuse, provide reference replay and independently recompute decisions |
| Smaller artifacts | Transport and verify opaque bytes | Optional versioned lossless framing and round-trip checks | Choose axes, codec, shard boundaries, decoder and canonical data checks |
| Faster transfer | Pipeline bounded requests, negotiate lossless binary downloads and stage completed shards during computation | None required | Declare complete outputs and when each part is immutable |
| Faster startup | Reuse 0007 resolution, record actual hits and misses, compare startup | None required | Pin compatible dependencies and choose whether reuse is appropriate |
| GPU execution | Expose timing and resource evidence | Only extract proven reusable utilities on demand | Profile, batch, reduce synchronization and test graph capture where valid |
| Correctness | Enforce artifact integrity, execution gates, budgets and release | Supply equality and alignment tools | Define scientific equivalence, keep independent checks and decide what the results mean |

**Boundary test.** Could the change work for a non-ML study producing arbitrary files? Put generic execution, transport and accounting in core. If it needs a definition of a world, history, tensor axis, loss, learner or scientific pass, that definition stays with the experiment. Share reusable algorithms through explicit caller inputs. Keep the coordinator and Rust agent independent of 0008, NumPy, PyTorch and CUDA.

**Standing rules apply to the evidence required when adopting a shortcut.** No study has to use a specific replay algorithm, worker count, GPU, archive, world count or model. A study may retain its reference implementation throughout. Preserve granular commands and existing studies with no new configuration.

## 2. Baseline and targets

The reference workload is exploratory experiment `00065_balancing-class-credit`, smoke `r301-f7321c` and main `r302-108a1c`. The local records live under the experiment's `docs/notes/workflow-timing.md` and `exports/workflows/eeda0fbd2fbe467086994b720a1fef59/receipt.json`. These ignored files are evidence from one workspace. Reproduce the tests with public synthetic fixtures in the repository.

| Interval | Starting point | Target for a comparable cycle |
|---|---|---|
| Smoke through verification and gate | 440.94 s cloud + 449.22 s verification + export and gate, about 15 min | 2–3 min |
| Main training | 876.58 s on A100 including initialization, 872.7 s between first and last logged steps | 5–8 min |
| Main evaluation, packing and transfer | 85.43 s evaluating 32 worlds, 27.65 s other work inside the timer, transfer unknown | 1–2 min on the critical path |
| Main CPU verification | 509.67 s, followed by 2.24 s for independent analysis | About 1 min for the entire callback |
| Automated pipeline | 2,754.21 s, or 45 min 54 s, with cached practice and no automated scientific verdict | 9–14 min including remaining overhead |

- Treat **3–5×** as an ambition. The total has its own clock. Phase budgets may overlap, and startup, replan, release, export, analysis and review still count. Report time to scientific review separately when human deliberation continues after the automated checks.
- The completed receipt revises the initial 42 min estimate to 45 min 54 s. At that rate eight hours fit 10 complete serial cycles. At 9–14 minutes the ideal range is 34–53. This arithmetic excludes time between experiments for design, implementation and discussion.
- The main pipeline phase took 1,342.87 s including startup. The job occupied 1,274.35 s, with 989.65 s inside the study timer. The remaining 284.70 s in the job and roughly 219 s in smoke are upper bounds on transfer. The deployed helper lacked that measurement. The 0.36 s local main export is a separate copy after release.
- Smoke plus main consumed about 37.4 min before main CPU replay. At the upper phase targets only two minutes remain for main startup and all other overhead. The combined benchmark must account for that time.
- The 0007 catalog recheck took 105.268 s before and 0.963 s after on the same 34,540 ledger entries and 65 studies, with identical rows and Markdown. That improvement applies to catalog computation alone. No compatible prebuilt image was recorded for this workflow.

### What has already worked offline?

| Excluded smoke diagnostic | Observation | Remaining proof |
|---|---|---|
| Identical prefixes | 933,952 transitions reduced to 150,760 before counting nine fits. Four matched worlds took 57.163 s versus 12.682 s with alternating execution order and exact raw scores | Verify all histories under the new study's own semantics |
| Independent worlds | Shared replay loop took 104.265 s on one worker and 45.581 s on four. All 41,213,952 winners and 13,824 gates matched across 32 worlds. Maximum grid error against stored scores was 0.000244140625 | Include loading, hashes, trace checks, scoring, tables and reporting in the timed verification |
| Lossless layout | Compressed grid shrank from 237,165,298 to 151,140,018 bytes, a 36.27% reduction. All 362,299,392 int16 values round-tripped. Encoding took 5.261 s | Measure the whole archive, peak memory, decoding and actual transfer time |

The 4.51× paired kernel result, four-worker loop time and byte savings have different denominators. Never multiply them into an end-to-end claim. The production run retained its original format and verifier.

## 3. Sendit core deliverables

### C1 · Attribute wall time and cost

- Extend `sendit profile`, its JSON and pipeline receipts. Keep 0007 totals and explain how the new breakdown reconciles to them. Add a capability/version marker for the coordinator and each worker. Detect missing instrumentation in doctor and record the effective capabilities after connection.
- Offer an optional scoped timer such as `with ctx["phase"]("evaluation"):` inside mixed jobs. Accept bounded labels and numeric counters. Ship monotonic offsets, elapsed time, attempt, machine, rank and parent interval. Exclude arbitrary payloads, paths, credentials, scores and examples.
- Distinguish queue, provisioning, image pull, environment setup, warm-up, training, evaluation, encoding, transfer, finalization, release, export, verification, analysis and review when observed. Report bytes, retries, throughput, wait time, peak resources and effective transfer mode. Break down hooks when supplied with nested timings.
- Show elapsed wall time, summed machine work and estimated billed dollars separately. Use interval unions on the same clock, retain overlaps explicitly and charge each machine interval once. Never subtract timestamps from unsynchronized hosts. Keep unclassified time, clock uncertainty, reuse, failed attempts and missing samples visible. A missing sample cannot establish zero cost or duration.
- **Acceptance** — Synthetic overlapping jobs, nested phases, interrupted attempts, local hooks and old receipts reconcile to known totals. A 10 s evaluation overlapping a 6 s transfer by 4 s occupies 12 s. Confirm that legacy reads work, hidden scores stay hidden and instrumentation overhead is measured on a short job.

### C2 · Guard reduced smoke and measured packing

- Extend the existing trusted smoke gate and replan. Let a study provide a versioned machine-readable resource report in the workflow directory. Bind it to the actual smoke run, artifact hashes, verifier version, intended main plan and environment. Record coverage verdict, observed maxima, projected main bounds, units, assumptions and missing values.
- Core checks schema, freshness, finite nonnegative values, consistent units and plan identity. Compare conservative projections for CPU, host RAM, VRAM, disk, output bytes, stage duration and lease cost with available resources and existing limits. Include concurrent jobs, resident buffers, startup, transfer and teardown. The experiment owns the scaling model.
- A reduced smoke cannot justify denser packing from the smaller footprint alone. Where the report is required, absent coverage, a changed target, an unsupported extrapolation or a failed bound blocks unattended advancement. Record why. Use a representative full smoke or a newly validated conservative plan before proceeding. Preserve ordinary 0007 behavior for studies outside this opt-in contract.
- **Acceptance** — A smaller sample with identical device shapes but an eightfold increase in retained output cannot authorize unsafe host packing. Reject stale evidence, impossible projections, changed locks and a main run exceeding the combined ceiling. Test a passing case and assert that the study manifest stays byte-identical.

### C3 · Remove serial network waits

The [coordinator link](../../src/sendit/adapters/agent/link.py) currently waits for each `get` reply before requesting the next offset. The [agent](../../agent/src/server.rs) reads up to 1 MiB per reply. Start with this path. Compare existing direct store transfers separately.

- Negotiate support, file length and chunk size. Keep existing request IDs, bind replies to digest, offset and length, and allow a bounded number of outstanding reads. Benchmark windows 1, 2, 4 and 8 with identical files and chunk size. Cap total in-flight bytes and requests per connection across jobs. Preserve control messages, heartbeats and cancellation.
- Reassemble in offset order with bounded buffering. Validate framing, final length, coverage and SHA-256 before atomic publication. Reject wrong or overlapping ranges, premature EOF, extra data and inconsistent retries. Discard late replies from obsolete attempts. Handle empty files and exact chunk boundaries.
- Retry only safe operations under existing deadlines, attempt and lease limits. On reconnect, resume from validated ranges or restart the transfer. Never retry a scientific job to repair a file. Support serial mode and older agents. Inspect upload timing separately. Require ordered commit and safe retry semantics before pipelining writes.
- **Acceptance** — Test reordered, duplicated, delayed, dropped, malformed and corrupt replies, disconnects, replacement, cancellation, memory limits and digest failures. Benchmark realistic sizes including a 238 MiB fixture across local and simulated high-latency links. Report raw and encoded bytes, CPU, memory, elapsed time and failed attempts. Choose the smallest useful window.

### C4 · Overlap completed output with ongoing work

- Offer an opt-in operation such as `ctx["stage_output"](output, part_id, path)` for closed, immutable parts of a declared output. Keep existing final-file outputs working. The study chooses stable IDs and declares the complete expected set and order before finalization.
- Stage to the configured private destination with bounded queues, byte limits and producer backpressure. Scope by run, job, attempt and coordinator epoch. Verify length and digest. Repeated identical submissions are idempotent. Reject changed parts, undeclared paths, conflicting IDs, stale attempts and missing or extra parts.
- Commit an ordered manifest atomically only after successful completion and verification of every part. Expose the same logical output through export and replay. No partial result, downstream consumption, score visibility or early scientific decision. Keep checkpoints separate. Never publish externally by default.
- Handle failed producers, full disks, interrupted consumers, cancellation and orphaned staging data without exposing partial results or extending leases silently. Preserve teardown on every exit. Unsupported transports use ordinary final output when safely available. Integrity errors stop the pipeline.
- **Acceptance** — Run the same fixture serially and overlapped. Compare canonical exported bytes and decisions. Inject failure before and during final commit. Verify no partial exports, duplicate charges or stranded machines. Show overlap and net wall-clock benefit after contention and finalization.

### C5 · Measure actual environment reuse

- Reuse the [0007 image selection rules](0007_optimizations.md#check-environment-reuse). Record candidate availability, chosen digest, registry verification, observed install path, fallback reason and effective runtime identity. Distinguish a configured volume, selected image and verified dependency hit.
- Compare cold and warm starts for the same target, hardware, base digest, lock, Python, platform and build inputs. Include image pulls, misses and amortized build and maintenance time. Preserve explicit overrides, frozen jobs, ordinary installation and `--no-cache`.
- **Acceptance** — Test hits, stale entries, registry failure, changed identities and opt-out with fake providers. Fail closed on an incompatible effective environment. Never automatically bake, publish, buy storage or alter inventory constraints to improve a timing.

## 4. Optional research helpers

Keep these in the experiment until a second use demonstrates a shared interface. When extracted, ship them independently with 0008. Keep the standard-library path usable and inject numerical operations through callbacks. No scheduler imports or automatic activation.

| Helper | Caller supplies | Helper guarantees |
|---|---|---|
| R1 · Prefix index | Complete identity keys for root, transition and query, plus a deterministic step and read | Stable groups, parent indices and an inverse map restoring every original occurrence |
| R2 · Ordered execution | Independent units, stable IDs, worker and memory limits, thread settings | Bounded work, deterministic assembly, explicit errors and a serial reference mode |
| R3 · Lossless framing | Canonical bytes, layout descriptor, reversible transforms and codec | Versioned metadata, bounded decoding, per-part and reconstructed checksums and strict round-trip validation |

- Test R1 with identical prefixes followed by different corrections, same query under different parents, repeated timestamps, zero spacing, duplicate reads, changed answer books and state resets. Reject incomplete keys. Use exact equality even when hashes collide.
- Test R2 with shuffled completion, a slow first unit, duplicate and missing IDs, exceptions, cancellation and a memory cap that forces serial execution. Never accept a partial set.
- Test R3 with invalid shapes, unknown versions, wrong byte order, corrupt lengths, reordered fragments and excessive decoded size. Preserve the old reader for archived studies.
- A reusable helper cannot certify that the caller provided every relevant state input. The experiment must demonstrate that independently.

## 5. Standing rules for experiment authors

When implementing this spec, put the short checklist in the experiment guide and starter notes. Keep research-specific recommendations in examples. Do not change existing plans, assign a default benchmark or require a shared library installation.

### E1 · Define the smallest defensible smoke

- Before launch, record which dimensions can shrink and why. Preserve maximum model and batch allocations, longest relevant sequence, curriculum scales, branches, arms, fits, extreme cases, shifts and the actual logging, archive, transfer, replay and scoring paths. Include enough steps to exercise warm-up, the optimizer and peak memory.
- For a study like 00065, try **four deterministic excluded worlds** spanning both orders, relocation codes and extreme spacings. Expand the set if the coverage matrix has gaps. Verify full 32-world assembly, counter boundaries, ties, failure cases and decisions separately on excluded fixtures. Keep every planned main world, seed, step, comparison and gate.
- Separate fixed startup from per-step, per-world and per-byte costs. For four of 32 worlds, eight is a candidate multiplier for linear world work only. Validate at a second size or bound analytically. Include retained outputs, scratch space, peak host memory, cold startup, transfer stalls, timeout and safety margin. Stress the full output size locally. If the bottleneck or scaling is unknown, use a larger smoke.
- Exclude smoke from selection and scientific evidence. CPU verification and the independent scorer must pass after release. A successful process alone cannot admit main.

### E2 · Reuse only identical replay work

- Keep an independent unoptimized replay. Limit prefix sharing to deterministic, frozen evaluation. Within a compatible world, geometry, model fit, initial state, schedule and random stream, group a transition only by the same parent node and identical bytes for every observed input, feedback and other state-affecting value. Respect reset boundaries and read-before-write order.
- Query reuse requires a pure read, the same state, query bytes, masks and answer book. Include hidden context that affects results or disable sharing. Never inspect future labels, train through the index, merge merely similar states or share across divergent randomness.
- Restore every requested row in original order, including aliases, ties, repeated reads, branches and conditions. Keep every observation and denominator in the analysis. Saved computation creates no extra independent evidence. Check frozen parameters for mutation.
- Parallelize independent worlds only. Begin with one, two and up to four bounded workers in the example, one intra-op thread each, no nested pools, one immutable bank and isolated mutable state. Cap workers by actual local resources. Reduce in stable order. Abort on worker failure and record it. A serial rerun must repeat the complete check.
- Compare the optimized path against both the reference and the stored predictions. Verify identities, raw scores, winners, per-condition gates, tables, paired gains and losses, and final decisions. Include file loading, digest and training-trace verification, reconstruction and reporting in the callback time.

### E3 · Preserve the full evidence in fewer bytes

- Benchmark layout, compression level and framing independently. In 00065 the per-world axes were geometry, schedule, fit, condition, branch, read, query, answer. The prototype applied permutation `[0, 2, 5, 6, 7, 1, 3, 4]` then zlib level 3 per world. This is an example for correlated arrays.
- Declare a schema version, IDs, shape, dtype, byte order, layout and inverse, codec settings, lengths and checksums. Validate bounds before allocation. Decode back to canonical order and compare every byte, including metadata relevant to scoring. Account for archive headers, encoding, decoding and peak memory.
- Keep precision, full predictions and independent scoring inputs. Never replace a grid with winners or summaries to claim faster transfer. Stage a part only after it is immutable. Verify that interrupted staging cannot become a completed result.

### E4 · Reuse compatible dependencies deliberately

- Keep stable, pinned locks across studies when scientifically appropriate. Recheck the resolved runtime after replanning. Record builds and compatible future uses needed to recover maintenance cost.
- A maintainer may prebuild an authorized dependency-only image for a recurring environment via 0007. Review build inputs and registry destination first. Exclude code, data, keys, results, history and secrets in dependency files. Keep publication separate from ordinary experiment launches.

### E5 · Optimize GPU work after profiling

1. Profile representative steps per scale, including data generation, copies, kernels, optimizer, evaluation and host waits. Use device events with synchronization at timing boundaries. Include warm-up, compilation and graph capture in end-to-end time.
2. Test batched evaluation with explicit inverse indices. Preserve example order, masking, branch identities, separate state and RNG streams. Recheck peak memory and packing.
3. Measure per-step host reads such as `loss.tolist()`, `norm.tolist()`, scalar conversion and unconditional device synchronization. Buffer metrics on device and drain at defined boundaries when safe. Keep original trace values, step IDs, non-finite detection, clipping, checkpoint, cancellation and stop behavior.
4. Test CUDA graphs for stable shapes, grouped by scale and any schedule or mask that changes execution. Use stable buffers. Isolate or restore parameters, gradients, optimizer moments, step counters, recurrent state and RNG after warm-up and capture. Count every real update once. Fall back to eager execution for unsupported cases.
5. On identical paired streams compare input hashes, initialization, losses, gradients, per-fit clipping, optimizer state, weights, predictions and final decisions. Include resume and failure paths. Keep precision, data order, examples, seeds, update count and learner memory budget unchanged.

### E6 · Keep the review and release gates

Use the [0007 workflow](0007_optimizations.md#run-and-verify) or its equivalent granular commands. An illustrative trusted hook configuration follows. The scripts belong to the experiment. These names are examples using existing 0007 keys.

```toml
version = "throughput-example-1"
timeout = 1800
auto_size = false
verify = ["python3", "audit.py", "{artifacts}", "smoke"]
smoke_gate = ["python3", "coverage.py", "{artifacts}", "{work}", "{run}"]
replay = ["python3", "audit.py", "{artifacts}", "main"]
analyze = ["python3", "score_independently.py", "{artifacts}", "{work}"]
review = ["python3", "review.py", "{work}"]
```

- Practice locally, check the target, price both leases, run capped smoke, confirm release, verify fresh exports and independent scores, then check coverage. Enable automatic sizing only with representative measurements and validated bounds.
- Replan with the effective environment and measured safe packing. Recheck the combined cap before main. After main, confirm release, verify fresh exports, replay, recompute tables, audit integrity and record the separate research verdict. Missing scientific review remains unassessed.
- Keep evidence for failed attempts. A missing release, budget breach, invalid artifact or failed check stops advancement. Use offline verification to diagnose existing runs. Never silently relaunch, freeze, amend, confirm or unseal to benchmark speed.

## 6. Delivery and acceptance

| Order | Owner and deliverable | Exit test |
|---|---|---|
| 1 | Core C1 and experiment reference fixtures | Reconcile wall and billed time. Rebuild coordinator-compatible local and Linux helpers. Check legacy telemetry and missing spans |
| 2 | Experiment E1–E3 and core C2 | Pass coverage, adverse scaling and parity tests. Measure full smoke and full CPU callbacks separately |
| 3 | Core C3 and C5, experiment E4 | Compare windows with fixed bytes and startup with fixed dependencies. Record misses and negative results |
| 4 | Core C4 and experiment shard producer if transfer remains material | Demonstrate real overlap, bounded resources, atomic recovery and lower elapsed time |
| 5 | Experiment E5, in parallel once C1 is available | Demonstrate each GPU change independently before testing combinations |
| 6 | Research helpers R1–R3 when shared, experiment E6 and documentation | Reproduce from a second caller without changing study semantics. Publish the checklist, compatibility matrix and end-to-end comparison |

### Required benchmark record

- Record revision, agent versions, hardware, thread limits, provider, lock and image identity, workload hashes, coverage, seeds, effective switches, cache state and budget. Use synthetic data, fake providers and existing excluded exports first. No paid launch or registry publication is required for repository tests.
- Keep a reference row, one row per isolated change and a combined row. Alternate order on matched inputs. For repeatable local tests use at least three paired runs and report all samples, median, range, peak RAM/VRAM, bytes, failures and cost. Report sparse cloud observations individually. Separate cold and warm measurements.
- Compare both fixed-workload runs and the proposed smaller smoke. Report the latter as reduced validation work with a coverage argument. Measure elapsed time from pipeline invocation through verified analysis and required automated review. Include release, retries and waits. Report time to the research decision separately.
- Require exact discrete outcomes, IDs, multiplicities, decisions and lossless byte restoration. For floating-point comparisons preserve the original declared tolerance, require finite values and report worst errors. When no tolerance exists require exact equality. Never widen a threshold after seeing a mismatch. Inject corrupted outputs, missing rows and altered state to prove the verifier still rejects them.
- Ship tests for protocol compatibility, resource limits, score hiding, cancellation, teardown and existing CLI behavior. Run repository lint, type checks, Python and Rust suites. Provide independent rollback to serial transfer, final-file publication, ordinary installation, full smoke, reference replay, legacy codec and eager execution.
- Adopt an optimization only after parity and a measured benefit on its intended workload. Keep regressions and inconclusive results visible. If the full cycle misses the target, report the measured time and remaining bottleneck. A component benchmark cannot certify the whole pipeline.
