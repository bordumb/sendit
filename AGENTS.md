# Setting up a new experiment

For AI agents, and for people who want every step. Experiments live in `experiments/`, which git ignores.

## Rules

1. Create experiments with `sendit new`. Never build the folders by hand
2. Run `sendit` from inside the experiment's folder. Elsewhere it starts a separate history
3. Obtain human approval before spending, freezing or amending a plan, or unsealing data. Honor existing authorization within its scope
4. Never edit or delete `experiments/.sendit/`. It holds every result
5. Never delete anything else in `experiments/` without asking. Git has no copy
6. Always run local `sendit run --practice`, then cloud `sendit smoke`, then `sendit run` in order — even for small pilots — and apply `smoke`'s measured `vram_gb` and `max_jobs_per_gpu` before `sendit run`

## Research reviews

For the learning-rule trilemma programme, use the independent review process in the research checkout’s `docs/research-reviews.md` at research decision points. The four project roles live in `.codex/agents/`. Keep initial verdicts separate, check material findings against evidence, and report disagreements before acting. Reviewers have no authority to launch jobs, change a plan or authorize spending.

## Standing research procedures

- Before practice, agree on the question, thresholds, seeds, array axes, precision, units, state budget and reference implementation. Divide independent work on the learner, fixtures, verifier and scorer when possible. Keep the oracle independent of the optimized path.
- During a run, prepare conditional next steps without seeing outcomes. Keep active inputs unchanged. Choose the next study after release, replay and scoring. Keep initial reviewer opinions separate and let the critic challenge the decision last.
- Put fast, failure-prone checks before practice. Derive smoke boundaries from the realized schedule. For learned rules, check gradients at matched weights and check accumulated optimizer drift separately. Keep the full post-practice checks. Overlap independent fixtures only within CPU and RAM limits, accounting for nested workers.
- Use the [practice runner](docs/practice-packet.md) to explain input drift. For eligible verifier changes, recheck the original fresh export in a new directory and rerun all checks. A cache hit cannot substitute for a fresh first attempt. When scientific inputs or their identities change, run a new practice.
- Run independent checks concurrently within CPU and RAM limits. Bind source, lock, configuration, practice run, exports and validation outputs to one review packet. Recheck hashes before launch. Rerun affected checks after edits. Preserve failed attempts.
- Preserve every main observation, seed, precision, threshold and tolerance. Check optimizations against the full reference on identical inputs, including ties and failures. Reuse frozen deterministic prefixes only for identical starting state, observed bytes, feedback, wiring and randomness. Restore all outputs in order. Never pool evidence across independent draws. Before enabling [shared replay](research/README.md), compare the restored per-row read schedule and exact output bytes against the unshared CPU path. Also check every archived GPU score and winner set at the original tolerance.
- Before reusing a GPU environment, verify the base digest, platform, Python version and lock. Keep ordinary installation available. Compare cold provisioning, setup, imports and warmup across expected leases, including cache fills, misses and maintenance. Use the [startup comparison](docs/environment-reuse.md) through the first training step. Keep fresh installation when evidence is unmatched. Image publication requires separate authorization.
- Use Sendit's automatic artifact transport where available. Keep scientific layout, lossless encoding and reconstruction checks in the experiment. Preserve complete predictions. Budget for uncompressed bytes and cold transfer. Stage only immutable finished outputs. Require original byte length and digest before accepting a download.
- Require smoke release, CPU verification, measured sizing and repricing within the authorized cap before main. After interruption, check released artifacts and recovery eligibility before renting again. Verify and report final release and spend.
- Track elapsed time since the previous verified result, first practice to launch, failures and repairs, setup, training, transfer, replay, teardown and review. Avoid double-counting overlaps. Give improvement targets in seconds and percentages. Separate measured changes from projections and note differences in workload.

Keep generic automation in Sendit, including practice, launch checks, transport, recovery and timing. After two studies demonstrate the same research interface, share it through the optional `sendit-research` library (0008). Preserve existing study imports and reference paths. Keep hypotheses, datasets, state identities, memory rules, layouts and scientific decisions in the study. Preserve individual CLI commands for granular control.

## 1. Create it

Once per clone, build the small program that runs jobs:

```bash
cargo build --release --manifest-path agent/Cargo.toml
```

Then, from the top of the repository:

```bash
uv run sendit new slot-vs-lfu
```

| You want to | Use |
|---|---|
| Try one idea | `sendit new NAME` |
| Claim that one method beats another | `sendit new NAME --template compare` |

This makes `experiments/00001_slot-vs-lfu/`. The next one is `00002_...`, and so on. `sendit` picks the number, so never add, change or reuse one yourself.

Name it after the question, in lowercase words joined by dashes. Leave out dates and version numbers, because the history records when things ran. Never change `study.name` after the first run, or the history splits in two.

## 2. Know where things go

```text
experiments/
├── sendit.toml            shared settings. Credentials are references, never values
├── targets/               shared machines, one file each
├── data/                  shared datasets: data/<dataset>/<version>/
├── .sendit/               history and results. Do not touch
└── 00001_slot-vs-lfu/
    ├── README.md          question, status, what you learned
    ├── study.toml         settings, seeds, stages, datasets
    ├── docs/
    │   ├── papers/        papers this builds on
    │   ├── notes/         running notes and ideas
    │   └── figures/       plots and diagrams
    ├── exports/           tables copied out of sendit. Safe to rebuild
    └── src/slot_vs_lfu/   the code
```

Experiments sit side by side in one numbered list, without subfolders by topic. There is no `docs/` at the top of `experiments/`. Each experiment has its own.

## 3. Make it yours

1. Write the question in `README.md`
2. Put the code in `src/<package>/`. The function named by `entrypoint` runs once per job
3. Set `[params]`, `[matrix] seeds` and `[[stages]]` in `study.toml`
4. Give `[practice]` tiny settings, so a local CPU pass takes seconds. For any GPU experiment, add `[smoke]` at full model dimensions and peak tensor shapes (longest curriculum sequence length, full batch size, fewer steps) so `sendit smoke` measures true peak VRAM and throughput rather than falling back to `[practice]`

The function takes one dictionary and returns a small one with finite numbers:

```python
def run_stage(ctx):
    steps, seed = ctx["params"]["steps"], ctx["seed"]
    ctx["log"]({"loss": 0.5}, step=1)
    return {"accuracy": 0.9}
```

| Key in `ctx` | Holds |
|---|---|
| `params`, `seed`, `axes`, `arm`, `stage`, `task` | What this job should do |
| `seeds` | Separate seeds: `init`, `data_order`, `split` |
| `datasets`, `inputs` | Paths to data, and to files from earlier stages |
| `resume_from` | A checkpoint to continue from, or `None` |
| `log`, `checkpoint_due`, `save_checkpoint` | Functions to call while running |

Save large files under a path declared in `outputs`. The example code from `sendit new` shows checkpoints and files passed between stages.

**Data.** Declare every file, with its path from the experiment's folder. Get the hash with `shasum -a 256 FILE`:

```toml
[[datasets]]
name = "wikitext2"
path = "../data/wikitext2/bpe4096/train.npz"
sha256 = "..."
```

Then list it in each stage that reads it: `datasets = ["wikitext2"]`.

**Packages.** List them in `requirements.in`, then lock them:

```bash
uv pip compile requirements.in -o requirements.lock --python-version 3.12
```

```toml
[environment]
python = "3.12"
lock = "requirements.lock"
```

Do not add a `pyproject.toml` to an experiment. `uv run sendit` would then use it and not find `sendit`.

## 4. Run it

From the experiment's folder, in this order. Stop at the first failure and read it with `uv run sendit logs`:

1. `uv run sendit run --practice` checks that the code works locally
2. `uv run sendit plan` shows the jobs, time and cost
3. `uv run sendit run` runs it on this computer

To rent machines, edit `experiments/targets/runpod.toml`, then:

1. `uv run sendit doctor --target runpod` checks the connection
2. `uv run sendit plan --target runpod` shows the highest possible cost. **Show the ceiling. If no existing approval covers it, wait for approval**
3. `uv run sendit smoke --target runpod --max-usd 1` tries one real machine at `[smoke]`'s peak memory shape; update `vram_gb` and `max_jobs_per_gpu` in `study.toml` from its reading before launching `run`
4. `uv run sendit run --target runpod --max-usd 20` runs it, up to the agreed limit

Cloud machines also need the Linux helper: `scripts/build_agents.sh`. Add `--json` to any command for output that programs can read.

### Faster runs

Use the [throughput guide](docs/throughput.md) for optional optimizations.

- Identify the reference implementation and preserve all main work, seeds, labels, scoring and existing tolerances. Verify exact identities, decisions and lossless reconstruction.
- State what a reduced smoke covers, what remains full size and how peak resources and time scale. Exercise all gates offline. Use the reduced smoke report for unattended advancement on reduced evidence.
- Bound workers and temporary storage. Document safe sharing, identity keys and resets. Never deduplicate evidence or skip an independent check.
- Time each change on paired inputs and the entire verified workflow. Report missed targets, regressions, failed attempts and unmeasured intervals. Keep a working reference path.

## 5. Make a claim

Only for experiments made with `--template compare`. Exploring needs none of this.

1. Edit `[[arms]]`, `[[claims]]` and `[[datasets]]`. Set `min_effect` to the smallest difference that would matter
2. `uv run sendit data seal` locks the test data. Do this before anything has read it
3. `uv run sendit run --tune` tunes every method equally
4. `uv run sendit check` looks for leaks and broken scoring
5. `uv run sendit freeze` fixes the plan. **A person approves this**
6. `uv run sendit run --confirm` runs it, with scores hidden until the end
7. `uv run sendit audit`, then `uv run sendit report`

Never tune one method more than another, and never remove failed runs. The report shows both.

## 6. Finish

- Update the status and what you learned in the experiment's `README.md`
- `uv run sendit list` shows all experiments and refreshes `experiments/INDEX.md`; `uv run sendit versions` shows `v1, v2, ...` and test-set touches
- `uv run sendit files [RUN]` inspects or copies saved job outputs (like `predictions.json`) read-only without touching `.sendit/`
- `uv run sendit status --all` lists every run
- `uv run sendit reap` finds machines that were left running
- Put provider keys like `RUNPOD_API_KEY` in `.env` at the repo root (auto-loaded, never overriding exported env vars)
- Set `max_non_finite = 3` on a stage to abort diverging training runs early when `ctx["log"]` emits repeated `NaN`/`Inf`
- Cloud targets default to `cpu_stages = "auto"`, releasing GPU machines once all GPU jobs finish and running tail `gpus = 0` stages locally (falling back cleanly to remote if the local environment is incompatible; set `cpu_stages = "remote"` to opt out)
- `sendit smoke` caps `max_jobs_per_gpu` by both VRAM headroom and machine CPUs/RAM, flags low GPU utilization, and recommends cheaper in-stock GPUs without editing your target file
- Report failed and inconclusive results as they are. "Not shown" does not mean "no difference"

More detail: [running experiments](docs/specs/0001_initial_spec.md) and [experiments you can trust](docs/specs/0002_scientific_rigor.md).

For a single-stage research cycle, see [parallel preparation and practice verification](docs/practice-packet.md). Keep the human and scientific review gates above.
