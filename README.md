# sendit

<img src="docs/images/logo.png" alt="sendit logo" width="256" />

[![CI](https://github.com/bordumb/sendit/actions/workflows/ci.yml/badge.svg)](https://github.com/bordumb/sendit/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![Rust agent](https://img.shields.io/badge/agent-rust-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Launch AI experiments with one command, run them anywhere from your laptop to a multi-GPU cluster, and get results you can defend.

Write your experiment as plain Python and describe it in one short, type-checked study file. `sendit` finds the machines, shares out the work, saves checkpoints, recovers from failures and shuts everything down when it is done. To move from your laptop to your own servers, a rented cloud GPU or a shared cluster, you change the target and leave the experiment alone. When an idea looks promising, the same tool helps you test it properly: it tunes every method equally, fixes the plan before you see results, keeps test data sealed, and reports every run, including the ones that failed.

## Start

You need [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs). Build the small program that runs your jobs, once:

```bash
cargo build --release --manifest-path agent/Cargo.toml
```

Create an experiment. Each one gets the next number, so this makes `experiments/00001_my-first-experiment/`:

```bash
uv run sendit new my-first-experiment
```

Run it on this computer:

```bash
cd experiments/00001_my-first-experiment && uv run sendit run study.toml
```

It works as it is. Running it again does nothing, because every result is already there. Now edit `study.toml` and the code in `src/` to make it yours:

```text
experiments/                    ignored by git, shared by every experiment
├── sendit.toml                 settings
├── targets/                    machines to run on
├── data/                       datasets
└── 00001_my-first-experiment/
    ├── README.md               question, status, what you learned
    ├── study.toml              settings, seeds, steps
    ├── docs/                   papers/, notes/, figures/
    ├── exports/                tables and plots
    └── src/                    your code
```

- **Comparing methods?** Add `--template compare` to start with rivals, a claim, a scorer and an audit
- **Stay in the experiment's folder** when you run `sendit`, so that all experiments share one history
- **Back it up.** Git ignores `experiments/`, so nothing in it is saved elsewhere unless you arrange it

AI agents and people who want every step: see [AGENTS.md](AGENTS.md).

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

## Faster exploration

Run `sendit pipeline` in an experiment to practice locally, check the target, verify a smoke run and decide whether to advance. For a rented target, `sendit pipeline --target runpod --max-usd 5` caps both launches together. Use `sendit profile --last 20` to see where recent runs spent time and money.

See [workflow options, trusted verification hooks and image reuse](docs/spec/0007_optimizations.md#usage). The [throughput guide](docs/throughput.md) covers phase timing, resource checks for smaller smoke runs, overlapping output transfers and verifying study-specific optimizations.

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
