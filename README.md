# sendit

Type-driven hexagonal toolkit for reproducible research experiments across local CPU/GPU, ephemeral CPU fleets, and multi-GPU cloud clusters.

Write an experiment as plain Python. Run it on your laptop, your own machines or a cloud, without changing it.

## Start

```bash
uv run sendit init
```

```bash
uv run sendit run study.toml
```

`init` makes a small study that runs as it is. The second command runs it on this computer. Running it again does nothing, because every result is already there.

## What it does

- **Survives.** Close the laptop, lose a machine or crash the coordinator. Jobs resume from their last checkpoint
- **Never overspends.** Paid runs need a budget, and four separate mechanisms stop machines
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

## Work on it

The agent is Rust, so building it needs `cargo`:

```bash
scripts/build_agents.sh
```

```bash
uv run pytest -n 4
```

The design is in [0001](docs/specs/0001_initial_spec.md) and [0002](docs/specs/0002_scientific_rigor.md). The provider facts are in [provider-apis.md](docs/provider-apis.md).
