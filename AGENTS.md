# Setting up a new experiment

For AI agents, and for people who want every step. Experiments live in `experiments/`, which git ignores.

## Rules

1. Create experiments with `sendit new`. Never build the folders by hand
2. Run `sendit` from inside the experiment's folder. Elsewhere it starts a separate history
3. Ask a person before you spend money, freeze or amend a plan, or unseal data
4. Never edit or delete `experiments/.sendit/`. It holds every result
5. Never delete anything else in `experiments/` without asking. Git has no copy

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
4. Give `[practice]` tiny settings, so a local CPU pass takes seconds. Optionally add `[smoke]` to keep real model dimensions (with fewer steps) for accurate GPU memory/speed readings during `sendit smoke`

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
2. `uv run sendit plan --target runpod` shows the highest possible cost. **Show it to a person and wait for a yes**
3. `uv run sendit smoke --target runpod --max-usd 1` tries one real machine (using `[smoke]` if set, otherwise `[practice]`)
4. `uv run sendit run --target runpod --max-usd 20` runs it, up to the agreed limit

Cloud machines also need the Linux helper: `scripts/build_agents.sh`. Add `--json` to any command for output that programs can read.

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
