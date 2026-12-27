# sendit

Launch AI experiments with one command, run them anywhere from your laptop to a multi-GPU cluster, and get results you can defend.

Write your experiment as plain Python and describe it in one short, type-checked study file. `sendit` finds the machines, shares out the work, saves checkpoints, recovers from failures and shuts everything down when it is done. To move from your laptop to your own servers, a rented cloud GPU or a shared cluster, you change the target and leave the experiment alone. When an idea looks promising, the same tool helps you test it properly: it tunes every method equally, fixes the plan before you see results, keeps test data sealed, and reports every run, including the ones that failed.

## Start

```bash
uv run sendit init
```

```bash
uv run sendit run study.toml
```

`init` makes a small study that runs as it is. The second command runs it on this computer. Running it again does nothing, because every result is already there.

## Keep many experiments together

```bash
uv run sendit new slot-vs-lfu
```

This adds `experiments/slot-vs-lfu/`, with a study that runs and empty `docs/papers`, `docs/notes` and `docs/figures` folders. Every experiment in `experiments/` shares the same machines, history and results. Add `--template compare` to start with a rival, a claim, a scorer and an audit.

## What it does

- **Survives failures.** Lose a machine and its jobs resume elsewhere from their last checkpoint. Cloud runs can continue with your laptop closed
- **Watches the bill.** Paid runs need a budget, and leftover machines are found and shut down
- **Reuses results.** Add a seed and only that seed runs. Change a dataset and only its readers rerun
- **Finds GPUs.** Ask for 6 GPUs in any shape: 6 machines with 1, 2 with 3, or 1 with 6
- **Keeps you honest.** Frozen plans, sealed test data, equal tuning and reports that cannot hide failed runs

## Where it runs

Choose a target file with `--target targets/NAME.toml`:

| Backend | Tested so far |
|---|---|
| `local` | On macOS |
| `ssh`, `runpod`, `aws`, `fly`, `slurm`, `kubernetes` | Against pretend services only. Start small and watch the bill |

`sendit plan` shows jobs, cost and protections, and spends nothing. `sendit doctor` checks your credentials.

## From idea to claim

1. `sendit run study.toml --tune` tunes every method equally
2. `sendit check study.toml` looks for leaks and broken scoring
3. `sendit freeze study.toml` fixes the plan
4. `sendit run study.toml --confirm` runs it, with scores hidden until the end
5. `sendit audit study.toml`, then `sendit report study.toml`

## Learn more

- [Launching and running experiments](docs/specs/0001_initial_spec.md)
- [Experiments you can trust](docs/specs/0002_scientific_rigor.md)
- [Provider notes](docs/provider-apis.md)

To work on `sendit` itself, install `cargo`, run `scripts/build_agents.sh`, then `uv run pytest -n 4`.
