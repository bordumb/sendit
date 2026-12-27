# 0005 · Live metrics, custom metrics & observability

- **Status:** Built (2026-12-27). `[metrics.<name>]` schema, `ctx["progress"]`/`ctx["event"]` + full-resolution `metrics.jsonl`, bounded `JobState.live` & `NodeInfo.live`, `visible_live` confirm anti-peeking, `abort_above`/`abort_below` guards, live `status` / `status --watch`, `logs --events`, and `sendit metrics` implemented and verified.
- **Scope:** Holistic live visibility into running experiments — progress, custom user metrics, training health, hardware efficiency, and terminal/programmatic UX — without breaking scientific rigor or bloating the coordinator.
- **Builds on:** [0001](0001_initial_spec.md) (`ctx["log"]`, live events, tracker adapters) and [0002](0002_scientific_rigor.md) (`scores_hidden`, confirm anti-peeking, full ledger).

---

## 1. The problem

Right now, while a 15-minute or 3-hour study runs on cloud GPUs, `sendit status` tells you a job is `running`, which machine it's on, and how many dollars have been spent — **but nothing about what is happening inside the job** until it finishes.

During a live run, a developer wants to know five things at a glance:

1. **Where is it?** *"Track 2 · step 600 / 1,000 · 42% · ETA 4m 10s"*
2. **Is it learning?** *"loss 3.85 ↓ · val_acc 78.4% ↑ · rep_gt32 3.74 ↓"*
3. **Is it healthy?** *"grad_norm 2.1 · 0 NaNs"* — or an immediate warning if loss diverged, gradients exploded, or throughput stalled.
4. **Am I wasting money?** *"GPU 84% · 19.4 / 80 GB · \$6.57/hr · est. \$2.40 remaining"*
5. **Can I compare arms live (when allowed)?** Side-by-side table or sparklines across seeds & arms in `explore` mode — while **automatically hiding** sealed claim/test metrics during `confirm` runs.

**The promise:** Zero-boilerplate custom metrics that work out of the box with a one-line `ctx["log"](...)`, optional rich metadata in `study.toml`, crisp live visibility in `sendit status` / `sendit watch` / `sendit metrics`, and strict respect for `confirm`-mode anti-peeking.

---

## 2. What metrics people actually care about (5 layers)

Rather than treating every logged number as an undifferentiated blob, `sendit` organizes live observability into five clear layers:

| Layer | Examples | Source | Visible during `--confirm`? |
|---|---|---|---|
| **1. Progress & ETA** | `phase`, `step`, `total_steps`, `steps_per_sec`, `eta_seconds` | Optional `ctx["progress"](...)` or `total_steps` param | **Always visible** (reveals no test scores) |
| **2. System & hardware** | `gpu_percent`, `vram_gb`, `vram_total_gb`, `cpu_percent`, `ram_gb`, `compile_wait` | Automatic from agent every ~5s | **Always visible** |
| **3. Training health** | `train_loss`, `grad_norm`, `grad_clip_frac`, `lr`, `nan_steps`, `tokens_per_sec` | `ctx["log"](...)` | **Always visible** (unless marked as a claim metric) |
| **4. Custom domain metrics** | `t1_l2k_avg`, `t2_rep_gt32`, `babi_2k`, `kl_div`, `throughput`, `latency_p95` | `ctx["log"](...)` + final return dict | Hidden if tied to a sealed `confirm` claim; visible in `practice`/`explore` |
| **5. Run-level economics** | `spent_usd`, `burn_rate_usd_hr`, `est_remaining_usd`, `est_finish_at` | Coordinator from live machine rates + job progress | **Always visible** |

---

## 3. Enabling custom metrics cleanly (zero friction → full control)

### 3.1 Level 0 — Zero config (works today, upgraded)

Any scalar logged via `ctx["log"]` is automatically tracked as a live custom metric:

```python
ctx["log"]({"loss": 3.85, "grad_norm": 2.14, "lr": 0.0024}, step=600)
```

- Works with **any** user-chosen metric name (no pre-registration required).
- Accepts finite `int` / `float`; cleanly flags `NaN` / `Inf` in `non_finite_logged` without crashing JSON serialization or corrupting history.
- Optional `phase` or `total` lets `sendit` compute real progress bars and ETAs:

```python
ctx["progress"](step=600, total=1000, phase="Track 2 (WikiText)")
# or inline in log():
ctx["log"]({"loss": 3.85, "grad_norm": 2.14}, step=600, total=1000, phase="t2")
```

### 3.2 Level 1 — Optional `[metrics]` metadata in `study.toml`

When a study logs 15+ custom metrics, showing random first-3 keys in `status` is noisy. An optional `[metrics]` section lets developers tell `sendit` which metrics matter most, how to format them, and what "good" or "unhealthy" looks like:

```toml
[metrics.t1_l2k_avg]
label = "L=2k acc"          # short human label for tables & tickers
goal = "higher"             # "higher" | "lower" | "info"
format = ".1%"              # Python format spec (e.g. ".1%", ".3f", ".2e", "$,.2f")
headline = true             # shown in compact `sendit status` ticker & `sendit list`
group = "overflow"          # groups related metrics in `sendit metrics` / reports

[metrics.t2_rep_gt32]
label = "WT rep>32"
goal = "lower"
format = ".3f"
headline = true
group = "wikitext"

[metrics.t1_gnorm]
label = "gnorm"
goal = "info"
format = ".2g"
warn_above = 1000.0         # highlights in yellow in `status` / `watch`
abort_above = 1e20          # optional early-abort guard (generalizes max_non_finite!)
group = "health"
```

#### Rules for `[metrics]`
- **100% optional.** Studies without `[metrics]` still work cleanly: `sendit` shows up to 2–3 most recently logged metrics (preferring common names like `loss`, `val_loss`, `acc`, `score` if present).
- **Unknown keys rejected** inside each metric spec (catching typos like `warn_abov = 100` at `plan` time).
- **Display metadata does NOT alter scientific job fingerprints.** Changing a `label`, `format`, or `headline` flag never invalidates cached job results or bumps `@vN`!
- **Abort guards DO affect execution** (`abort_above`, `abort_below`, `max_non_finite`) and are recorded in the run manifest so early-aborted runs are always transparent in the report.

### 3.3 Custom structured / event metrics (extensibility)

Sometimes developers want more than a single scalar per step (e.g., per-layer grad norms, confusion counts, or latency histograms):
- **Namespaced scalars (`group/metric`):** `ctx["log"]({"grad/layer0": 1.2, "grad/layer1": 4.8}, step=600)` — automatically grouped under `grad` in `sendit metrics --group grad` without cluttering the top-level ticker.
- **Discrete milestones (`ctx["event"]`):** `ctx["event"]("phase_done", {"phase": "t1", "l2k_avg": 0.84, "wall_s": 142.0})` — written once to the job's event stream and shown cleanly in `sendit logs --events`.

---

## 4. Developer experience in the CLI

### 4.1 Upgraded `sendit status` (instant one-shot answer)

Show live progress, headline metrics with trend arrows, live GPU utilization, and ETA right in the `Detail` column (keeping it compact and scannable):

```text
r15-61038c  00001_differentiable-slot-killswitch  explore  running  6m 12s
12 of 42 jobs done · 14 running · 16 waiting · $1.25 of $20.00 spent · $6.57/h · ETA ~9m

Job                                    Status   Time   Where   Detail
seed-2380001-arm-swa_slot_stepdiff-tr  running  4m 05s pod-1   t2 600/1000 (60%) · loss 3.85↓ · gnorm 2.1 · ETA 3m
seed-2380001-arm-swa_slot_diff-train   running  4m 05s pod-1   t1 400/1600 (25%) · loss 8.71— · gnorm 1.6e31⚠ · 1 NaN
seed-2380001-arm-swa_32-train          done     2m 40s pod-5   L=2k acc=2.6%  WT rep>32=3.909  babi2k=15.6%

Machine  Status  GPUs          $/hour  Live load
pod-1    ready   1 × A100 80G  2.19    GPU 78% · VRAM 20.1/80G · CPU 62% · 4 jobs
pod-5    ready   1 × A100 80G  2.19    GPU 81% · VRAM 19.6/80G · CPU 58% · 4 jobs
```

Notice what a developer gets in **one glance**:
- Immediately spots that `swa_slot_stepdiff` is smoothly converging (`loss 3.85↓`, `gnorm 2.1`, 3 minutes left).
- Immediately spots that `swa_slot_diff` is diverging (`gnorm 1.6e31⚠`, `1 NaN`) — without waiting 15 minutes or digging through raw logs!
- Immediately sees GPU packing is healthy (`GPU 78–81%`, `20 GB / 80 GB`).

### 4.2 `sendit status --watch` (live terminal dashboard)

Instead of scrolling hundreds of repeated `"0 of 42 jobs done · $0.05"` lines when running interactively, `sendit status --watch` (and optionally `sendit attach`) renders a clean in-place `rich.Live` dashboard refreshing every 2s — automatically falling back to plain line-by-line output when stdout is not a TTY (CI, pipes, subagents).

### 4.3 `sendit metrics [RUN]` (deep dive & comparison)

A dedicated read-only command for inspecting live or completed metric histories across arms and seeds:

```bash
# Live / completed summary table grouped by arm (mean ± spread across seeds)
sendit metrics r15-61038c

# Inspect specific custom metrics with inline Unicode sparklines
sendit metrics r15-61038c --metric t1_loss --metric t1_gnorm --sparkline

# Filter to one arm or seed, or export full time-series for matplotlib / notebooks
sendit metrics r15-61038c --arm swa_slot_stepdiff --format csv > curves.csv
sendit metrics r15-61038c --json
```

Example terminal output with `--sparkline`:

```text
Job                                    Metric    Last    Min     Max     Trend
seed-2380001-arm-swa_slot_stepdiff-tr  t1_loss   0.42    0.41    8.96    █▆▄▃▂▂▁▁
seed-2380001-arm-swa_slot_stepdiff-tr  t1_gnorm  1.84    1.21    15.4    █▄▃▂▂▁▁▁
seed-2380001-arm-swa_slot_sg-train     t1_loss   0.61    0.58    8.96    █▆▅▃▃▂▂▁
```

### 4.4 External tracker interoperability (W&B, TensorBoard, MLflow)

Because `ctx["log"]` and `[metrics]` emit structured, typed time-series events through `sendit`'s coordinator, external tracker adapters (`src/sendit/adapters/trackers/`) receive the exact same custom metrics, groupings, and step axes automatically — while `sendit` remains **100% self-contained locally** with zero cloud tracker account required!

---

## 5. Architecture & performance bounds (don't bloat the coordinator!)

High-frequency logging (e.g., logging 20 metrics on every single step across 60 parallel jobs = 1,200 points/sec) must never choke the coordinator or inflate `status --json`.

```mermaid
flowchart LR
    W["Worker job<br/>ctx['log']()"] -->|"append local metrics.jsonl<br/>(full resolution)"| F["Job artifact<br/>metrics.jsonl"]
    W -->|"throttled snapshot<br/>(every >= 2s or phase change)"| C["Coordinator<br/>JobState.live"]
    C -->|"compact JSON view"| CLI["sendit status / watch / metrics"]
    F -->|"on job finish / on-demand"| S["Content-addressed store<br/>(full curves for export & reports)"]
```

### Key design invariants
1. **Two-tier storage:**
   - **Full resolution:** Every `ctx["log"]` call appends one compact JSONL line to the job's local `metrics.jsonl` (uploaded to the store on completion or checkpoint, accessible via `sendit metrics --full` or `sendit files`).
   - **Live coordinator state (`JobState.live`):** The agent throttles live wire updates to at most once every **2 seconds** (always flushing immediately on phase change, alert trigger, or job end), sending:
     - `progress`: `{ phase, step, total, updated_at, steps_per_sec }`
     - `latest`: `{ metric_name: value }` (only latest value per metric)
     - `summary`: `{ metric_name: { min, max, count, trend } }`
     - `spark`: bounded ring buffer of up to **32 downsampled points** per headline metric.
2. **Bounded memory:** `JobState.live` stays **< 8 KB per job** even for a 1,000,000-step training run, keeping `status --json` instantaneous!
3. **Live hardware heartbeat:** The agent's existing periodic heartbeat attaches current `{ gpu_percent, vram_gb, cpu_percent, ram_gb }` to `NodeInfo.live` so `status` shows live machine load with zero extra RPCs.

---

## 6. Scientific rigor: anti-peeking & honesty

Live observability must **never** weaken [Spec 0002](0002_scientific_rigor.md):

| Situation | Behavior |
|---|---|
| `--confirm` run active, `peeked == false` | `visible_live(run, state)` strips any metric whose name matches a declared claim metric (or belongs to a `score` stage) from `latest`, `summary`, `spark`, `status --watch`, `sendit metrics`, and `metrics.jsonl` reads. Safe operational fields (`phase`, `step`, `total`, `eta`, `gpu_percent`, `train_loss`, `grad_norm`, `nan_steps`) remain visible so the developer can verify the run is healthy without peeking at exam scores! |
| `--confirm` run with explicit `--peek` | Records the peek in the immutable ledger (as today) before revealing hidden live metrics. |
| Early abort triggered by `abort_above` / `max_non_finite` | Recorded in the ledger with exact step, metric name, and triggering value; included in `sendit report` so failed/aborted attempts can never be silently omitted. |
| Stale heartbeat / stalled job | If `now - progress.updated_at` exceeds `stall_warn` (default `5m` with 0 steps advanced and GPU < 5%), `status` flags `stalled? (5m no step)` in yellow. |

---

## 7. Implementation & verification plan

1. **Domain:** Add optional `MetricSpec` (`[metrics.<name>]`: `label`, `goal`, `format`, `headline`, `group`, `warn_above`, `warn_below`, `abort_above`, `abort_below`) to `StudyDocument`, keeping display-only fields out of job fingerprints.
2. **Worker & agent:** Add `ctx["progress"](step, total, phase)` and optional `total`/`phase` kwargs on `ctx["log"]`; write full-resolution `metrics.jsonl`; throttle `live` snapshots (<= 0.5 Hz + phase/alert flush) and attach live `gpu_percent`/`vram_gb`/`cpu_percent` to heartbeats.
3. **Coordinator & views:** Maintain bounded `JobState.live` & `NodeInfo.live`; add `visible_live(run, state)` enforcing `scores_hidden(run)`; generalize `_check_non_finite_limit()` into `_check_metric_guards()` supporting `abort_above`/`abort_below`; add `@operation("metrics", Power.READ)`.
4. **CLI:** Upgrade `show.py` (`Detail` ticker, live machine load, ETA, warning badges), add `sendit status --watch` (`rich.Live` with non-TTY fallback), and add `sendit metrics` (`--metric`, `--group`, `--arm`, `--sparkline`, `--format csv|json`).
5. **Verification drills:**
   - Unit tests for `[metrics]` schema validation, fingerprint invariance of display fields, ring-buffer downsampling bounds, and ETA calculation.
   - Rigor drill proving `--confirm` live `status` and `sendit metrics` reveal `step`/`eta`/`gpu_percent`/`grad_norm` while strictly hiding declared claim metrics until completion or `--peek`.
   - End-to-end drill verifying `warn_above` highlighting, `abort_above` early termination with ledger trail, `metrics.jsonl` persistence, and `sendit metrics --sparkline` + `--format csv`.
