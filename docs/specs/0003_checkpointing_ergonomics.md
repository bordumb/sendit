# 0003 · Checkpointing you actually use

- **Status:** Built (2026-12-27). Implemented and verified with unit and end-to-end checkpoint drills.
- **Scope:** Making step-based and time-based checkpointing effortless, deterministic, atomic, and verifiable across long cloud runs.
- **Builds on:** [0001](0001_initial_spec.md) (wall-clock `checkpoint_every`, `save_checkpoint`, `resume`, graceful preemption) and [0002](0002_scientific_rigor.md) (reproducible ledger & checks).

---

## 1. The problem

`sendit` already has the hard plumbing for checkpoints: a stage can set `checkpoint_every = "5m"`, the agent tracks timers and sends a grace signal before budget/lease stop, and `RunKeeper` automatically hands a saved checkpoint back to a retried or resumed job.

Yet in practice, **almost nobody wires checkpointing into new studies** until after they lose a 2-hour GPU run. Four friction points explain why:

1. **ML code thinks in steps, not only minutes.** Researchers want *"save every 500 steps (and also before preemption)"* so resumed runs align with evaluation boundaries and seed schedules.
2. **Boilerplate is tedious and error-prone.** Writing temp files, atomically replacing them, serializing model weights + optimizer state + Python/NumPy/JAX/PyTorch RNG state + multi-phase cursors, and branching on `ctx["resume"]` takes 40–60 lines of fragile glue per study.
3. **Broken resumes fail silently.** A forgotten optimizer slot or RNG key makes a resumed run subtly diverge from an uninterrupted run — invalidating a scientific comparison without raising an error.
4. **Storage piles up if retention isn't managed.** Large checkpoints (hundreds of MB to GB) saved every few minutes across 60 jobs quickly fill disk unless old checkpoints rotate automatically.

**The promise:** Adding rock-solid, bit-for-bit resumable checkpointing to a training loop should take **~5 lines of study code**, support both step and wall-clock cadences, survive mid-upload crashes atomically, and be verified automatically by `sendit check`.

---

## 2. Configuration in `study.toml`

Keep wall-clock `checkpoint_every` working exactly as today, and add optional step-based cadence and retention settings on `[[stages]]`:

```toml
[[stages]]
name = "train"
inputs = ["phase1.phase1"]
datasets = ["wikitext2"]
outputs = [
  { name = "predictions", path = "predictions.json" },
  { name = "audit_bundle", path = "audit_bundle.npz" },
]
resources = { cpus = 2, gpus = 1, vram_gb = 8, max_jobs_per_gpu = 4 }
timeout = "2h"

[stages.checkpoint]
every_steps = 500        # save every 500 training steps
every = "10m"            # OR whenever 10m have passed (whichever fires first)
keep_last = 2            # retain the 2 newest verified checkpoints per job
keep_best = false        # optional: also pin the checkpoint with best metric
on_preempt = true        # always trigger checkpoint_due() during grace shutdown
```

### Rules & backwards compatibility

| Rule | Behavior |
|---|---|
| `checkpoint_every = "5m"` (existing shorthand) | Continues to work unchanged; equivalent to `[stages.checkpoint] every = "5m"`. |
| Both `every_steps` and `every` set | Fires when **either** threshold is reached, and resets both counters upon a successful save. |
| `on_preempt = true` (default) | When the agent receives a lease/budget/preemption grace signal, `checkpoint_due()` immediately returns `True` so the loop saves on the next iteration before exiting cleanly. |
| Version fingerprinting | Changing checkpoint cadence or retention does **not** change a job's scientific fingerprint or create a new `@vN` version — checkpoint policy is infrastructure, not experimental logic. |
| `sendit plan` display | Shows exact policy clearly: `Checkpoints  train every 500 steps or 10m (keep 2); verify restarts from zero`. |

---

## 3. Developer ergonomics in study code

### 3.1 Existing low-level hooks (kept, enhanced)

`ctx["checkpoint_due"](step: int | None = None) -> bool` accepts an optional `step` argument:
- If `step` is passed and `every_steps` is configured, returns `True` when `step - last_saved_step >= every_steps` (and `step > 0`).
- Also returns `True` when the wall-clock timer expires or a graceful stop/preemption signal has arrived.
- `ctx["stopping"]() -> bool` lets a loop exit cleanly right after saving a preemption checkpoint instead of continuing work that will be killed.

### 3.2 High-level `ctx["checkpoint"]` helper (5-line integration)

Provide a stdlib + optional-NumPy/PyTree helper on `ctx` (no framework lock-in) so common loops need almost zero glue:

```python
ckpt = ctx["checkpoint"]
state = ckpt.load() or {
    "phase": "t1",
    "step": 0,
    "params": init_params,
    "opt": init_opt,
    "rng": rng.bit_generator.state,
}

for step in range(state["step"] + 1, total_steps + 1):
    state = train_step(state)
    if ckpt.maybe_save(step=step, state=state):
        if ctx["stopping"]():
            return  # clean preemption exit; coordinator keeps job resumable
```

#### What `ckpt.maybe_save(...)` does under the hood
1. Checks `ctx["checkpoint_due"](step=step)`. If `False`, returns `False` in nanoseconds (zero I/O).
2. Writes state to a **temporary staging file/directory** (`checkpoint.tmp.<pid>.<step>`) using a pluggable serializer:
   - Built-in `"npz"` / `"pickle+json"` / `"dir"` (for PyTorch `.pt`, Orbax/Safetensors directories, or arbitrary file trees via `save_fn` / `load_fn` callbacks).
   - Stores a small `meta.json` sidecar (`step`, `phase`, `schema_version`, `created_at`, `sha256`).
3. Atomically renames into place (`os.replace`) and streams to the coordinator's content-addressed blob store (reusing `sendit`'s heartbeat-safe streaming transfer).
4. **Never clobbers the last good checkpoint:** the coordinator records the new checkpoint in the ledger *only after* the full blob transfer passes SHA-256 verification. If the pod dies mid-upload, the previous verified checkpoint remains active.

### 3.3 Multi-phase studies (e.g., Track 1 → Track 2 → Track 3)

Real studies often run multiple sequential sub-loops inside one `train` stage. The helper supports a `phase` cursor:
- `ckpt.maybe_save(step=step, phase="t2", state=...)` records `(phase, step)` in metadata and surfaces `"t2 step 500"` in `sendit status`.
- On resume, completed phases are skipped immediately using the restored checkpoint state rather than re-running Track 1 from scratch.

---

## 4. Retention, cleanup & storage bounds

Without rotation, 60 jobs × 10 checkpoints × 50 MB = 30 GB of dead blobs per run.

- **`keep_last = 2` (default):** Once checkpoint $N$ is verified in the ledger, checkpoint $N - 2$ is marked unpinned (unless referenced by `keep_best` or another active run).
- **Post-completion cleanup:** When a job reaches `DONE` and its declared `outputs` are verified in the store, intermediate crash-recovery checkpoints are eligible for `sendit clean` (while keeping `keep_best` if explicitly configured, or all checkpoints if `keep_after_done = true`).
- **Atomic ledger safety:** Deletion never removes a blob referenced by any `RUNNING`, `WAITING`, or pinned checkpoint pointer.

---

## 5. Verifying resume correctness (`sendit check --checkpoint`)

The hardest bug in checkpointing is a *silent resume divergence* (e.g., forgetting to save the NumPy/JAX RNG state, Adam step counter, or learning-rate schedule offset).

Add an opt-in check mode (also runnable automatically in `sendit check` whenever a stage enables `[stages.checkpoint]`):

```mermaid
flowchart LR
    A["Run 1: 6 uninterrupted steps<br/>(practice size)"] --> C["Compare final metrics<br/>& output hashes"]
    B1["Run 2a: 3 steps → force checkpoint → stop"] --> B2["Run 2b: resume from step 3 → step 6"] --> C
```

- **Pass condition:** Final scalar outputs match within configurable tolerance (default `1e-5` on GPU, `1e-12` on CPU; exact bit match for deterministic CPU runs), and the resumed job actually loaded the step-3 checkpoint (`resumed_from == 3`).
- **Failure output:** Prints the exact diverging keys (e.g., `t1_loss differed by 0.142 after resume — check RNG or optimizer state serialization`).

---

## 6. Failure modes & edge cases

| Failure mode | Required behavior |
|---|---|
| Pod killed mid-checkpoint write or upload | Staging file ignored; previous verified checkpoint stays valid; job resumes cleanly on a new pod. |
| Checkpoint schema changed after editing study code | Job ID changes when code changes, so old incompatible checkpoints are never fed to new code. |
| Non-finite (`NaN`/`Inf`) weights right when checkpoint is due | If `max_non_finite` or NaN-guard triggers, **refuse** to save a poisoned checkpoint so retries resume from the last healthy checkpoint instead of a corrupted one. |
| Preemption happens during a checkpoint save | Grace window waits up to `grace_seconds` (default 60s) for the in-flight upload to complete before terminating the pod. |
| Disk full on worker during checkpoint staging | Clear `DISK_FULL` failure with size estimate; never corrupts existing files. |

---

## 7. Implementation & verification plan

1. **Domain & compiler:** Add `CheckpointConfig` (`every`, `every_steps`, `keep_last`, `keep_best`, `on_preempt`, `keep_after_done`) on `Stage`, backwards-compatible with `checkpoint_every`, excluded from scientific job hashing.
2. **Runtime & agent:** Pass `every_steps` and preemption state to the worker; expose `ctx["checkpoint_due"](step=...)`, `ctx["stopping"]()`, and the `ctx["checkpoint"]` helper.
3. **Coordinator & retention:** Verify SHA-256 before promoting a checkpoint; prune unreferenced old checkpoints beyond `keep_last`; record `resumed_from` and `checkpoint_phase` in `JobState` and views.
4. **Verification drills:**
   - Unit tests for step-cadence + time-cadence + preemption trigger logic and version-hash invariance.
   - Fault-injection drill killing a worker mid-upload and verifying fallback to checkpoint $N-1$.
   - End-to-end `sendit check --checkpoint` drill proving exact numerical agreement between a 6-step uninterrupted run and a 3+3 interrupted-and-resumed run.
