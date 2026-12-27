# 0001 · `sendit`: launching AI experiments from one laptop to a GPU cluster

- **Status:** Revision 3 (2026-12-27). Built, and tested on one computer against pretend cloud services. §15 lists what has not met a real one
- **Scope:** Launching, running, resuming, recording and tearing down experiments
- **Next spec:** [0002](0002_scientific_rigor.md) covers scientific rigor: frozen plans, sealed data, tuning budgets, statistics and audits. This spec records the facts 0002 needs (§12)
- **Languages:** Python for the SDK, CLI and coordinator. Rust for the small program that runs on each machine
- **Tooling:** `uv`, `ruff`, `ty`, `deeplint`, `pytest`, `typer` + `rich`, `cargo`

---

## 1. What we are building

`sendit` takes an experiment written as plain Python and runs it anywhere, from one laptop core to many multi-GPU machines, without changing the experiment. It should be the best tool for launching AI experiments at small and large scale.

A researcher should never have to think about these four things:

1. **Where it runs.** Changing the target file moves the experiment
2. **Whether it survives.** Closing the laptop, losing a machine or a crash costs minutes of work, not the run
3. **What it costs.** No run can spend past its budget, and no machine is left billing
4. **What produced a result.** Every result names the exact code, data, environment and settings behind it

### 1.1 Scale targets

These are design targets. Each one needs a passing test before we claim it.

| Tier | Shape | First supported by |
|---|---|---|
| Small | One machine, CPU or 1 GPU, up to 100 jobs | Local |
| Medium | Up to 50 machines, several jobs per GPU, up to 2,000 jobs | Runpod, AWS, Slurm, Kubernetes |
| Large | One job across 8 machines × 8 GPUs, running for days | AWS, Slurm |

### 1.2 Decision: our own stack, Runpod first

We want full control of the launch stack, so every provider adapter is ours:

- **Runpod came first,** because it is the GPU provider in daily use. AWS, Slurm and Kubernetes followed
- **SkyPilot is on hold.** Revision 2 planned it as a bridge. The native adapters now cover the same four places, so the bridge has nothing left to reach. §9 says when we would pick it up again
- A provider only obtains and releases machines. Scheduling, retries, checkpoints, logs, budgets and records belong to `sendit`

**What this costs us:** we follow each provider's API changes ourselves, and clouds beyond these need a plugin.

### 1.3 Not goals

- Serving models in production
- A hosted, multi-tenant service. One coordinator serves one person or one trusted team
- Replacing PyTorch, JAX or `torchrun`. We start them and do not wrap them
- A general data pipeline tool

---

## 2. Core rules

1. **The laptop is only a client.** For cloud runs, no job, record or teardown depends on it staying awake
2. **Identity belongs to the job, not the plan.** Adding a seed runs only that seed. Changing a dataset reruns every job that reads it
3. **A result is reused only when everything behind it matches.** When unsure, rerun
4. **Nothing is deleted until its copy is verified.** This covers checkpoints, scratch folders and machines
5. **Every spend has a ceiling set before launch,** and more than one mechanism enforces it
6. **Say only what is checked.** If a protection is not enforced on a target, `plan` says so
7. **No provider-only features.** Everything must also work on the local provider

### 2.1 Engineering rules

- **Ports and adapters.** `domain` is pure. `ports` holds contracts. `application` uses only ports. `adapters` touch the outside world. `deeplint` enforces this in CI
- **Parse once at the edge** into frozen, strict models. Invalid states should fail at parse time
- **Providers are plugins.** Compute providers register through the `sendit.providers` entry point, and coordinator hosts through `sendit.coordinator_hosts`. No provider or host name appears in `domain`, `ports` or `application`
- **One shared test suite per port.** Every provider passes the same tests, including the failure tests

---

## 3. Architecture

```mermaid
flowchart TB
    subgraph Client["Client (laptop, CI or an AI agent)"]
        CLI["sendit CLI / Python SDK"]
    end

    subgraph Coord["Coordinator (always on for cloud runs)"]
        Compiler["Plan compiler"]
        Sched["Scheduler and retry policy"]
        Budget["Budget and lease keeper"]
        Reaper["Reaper"]
        Ledger[("Ledger: SQLite, append-only")]
    end

    subgraph Alloc["AllocationPort"]
        Local["Local (native)"]
        Own["SSH (machines you own)"]
        Cloud["Runpod, AWS, Fly.io"]
        Shared["Slurm, Kubernetes"]
    end

    subgraph Node["Each machine"]
        Agent["sendit-agent (Rust)"]
        Shim["Python shim (standard library only)"]
        User["Your experiment"]
        Agent --> Shim --> User
    end

    Blobs[("Blob store: S3, R2 or local disk")]

    CLI -->|"submit, attach, cancel"| Coord
    Compiler --> Sched
    Sched --> Budget
    Sched --> Ledger
    Sched --> Alloc
    Reaper --> Alloc
    Alloc -->|"start machine with agent"| Node
    Sched <-->|"SSH, reconnects freely"| Agent
    Agent <-->|"checkpoints, outputs, logs"| Blobs
```

### 3.1 The parts

| Part | Job | If it dies |
|---|---|---|
| Client | Submit, watch, cancel | Nothing happens to the run |
| Coordinator | Decide what runs where, and keep the ledger | Agents finish their current job. A restarted coordinator reads the ledger and reconnects |
| Agent | Run jobs, save checkpoints, stream logs, enforce the lease | The machine is treated as lost and its jobs move |
| Blob store | Hold every large file, named by its hash | Jobs keep output locally and retry the upload until the lease ends |

**Local runs** use the same coordinator, started in the background by the first command that needs it. It exits after 60 seconds with nothing to do. There is no server to set up, and closing the terminal does not stop a run.

**Cloud runs** need a coordinator that stays on. You point at one that exists, or name a host and `sendit` sets one up (§3.4). Fly.io is the default host and can be swapped. Running the coordinator on the laptop is allowed, and `plan` then warns that scheduling pauses while the laptop sleeps.

### 3.2 Why the coordinator connects to the agents

The coordinator opens SSH connections to agents. This works behind home networks and needs no public endpoint. The agent keeps running when the connection drops and replays missed events after reconnecting. The limit is the number of open connections. We test at 50 machines and add an agent-connects-out option only if a real run needs more.

### 3.3 Ports

| Port | Contract |
|---|---|
| `AllocationPort` | `request`, `describe`, `release`, `list_owned`. Asynchronous, so it fits clouds and queues alike |
| `CoordinatorHostPort` | `ensure`, `describe`, `destroy`. Puts a coordinator on some host and returns its endpoint |
| `NodeLinkPort` | Send work to an agent, receive events, resume from the last event seen |
| `BlobStorePort` | `put`, `get`, `stat` by SHA-256, plus short-lived upload links |
| `LedgerPort` | Append events, read current state |
| `StudyPort` | Build a plan, validate outputs, summarize |
| `SearchPort` | Look at finished jobs and propose new ones |
| `CredentialPort` | Turn a reference such as `env:NAME` into a credential at run time |
| `TrackerPort` | Copy finished runs to W&B, MLflow or files |

**One allocation port covers clouds and queues.** A provider's only job is to get N machines with an agent running on them. On AWS that means creating instances. On Slurm it means submitting a job whose command is the agent. After that, everything is the same.

### 3.4 Connecting to a coordinator

Connections live in `sendit.toml`, in the project or in `~/.config/sendit/`. The project file wins. There are two ways to connect, and the rest of `sendit` cannot tell them apart.

**Point at one that exists.** An address and a credential are all the client needs:

```toml
[coordinator]
url = "https://sendit.example.com"
credential = "env:SENDIT_TOKEN"
```

The client asks the coordinator for its API version, its targets and your permissions. The coordinator already holds the store and provider connections, so a new teammate, CI job or AI agent needs nothing else.

**Name a host and let `sendit` create it:**

```toml
[coordinator]
host = "fly"
region = "iad"
credential = "env:FLY_API_TOKEN"

[store]
url = "s3://my-experiments/sendit"
endpoint = "https://storage.example.com"
credential = "keychain:sendit-store"

[providers.runpod]
credential = "env:RUNPOD_API_KEY"
```

`sendit coordinator up` makes reality match this file. It is safe to run twice. It lists what it will create and which credentials it will copy, by name, and asks first. If no coordinator exists, `run` offers the same step. Without a terminal, `run` never creates one on its own.

**Changing the host is one edit.** For a machine you already own:

```toml
[coordinator]
host = "ssh"
address = "me@lab-box"
credential = "ssh-agent"
```

`sendit coordinator move` then takes a last ledger copy, starts the new host and retires the old one. Runs continue, because the agents keep working and accept the new coordinator.

#### What a host must provide

The coordinator travels as one package archive with the agents inside, so a host needs Python 3.12 and no image registry. Any host that offers these things can run it:

1. One process that is never stopped for being idle
2. A disk that survives restarts
3. Outgoing HTTPS and SSH
4. A way in: HTTPS, or an SSH tunnel with no public port

A host adapter has three functions and no scheduling logic. We ship `fly`, `ssh` and `local`. Kubernetes, AWS and others can be added as plugins without changing `sendit`, and all of them run the same host test suite.

The `ssh` host restarts a crashed coordinator, but not after the machine itself reboots. Run `sendit coordinator up` again then.

#### The Fly.io host

Fly.io can do all four, but some of its defaults work against us, so the adapter sets these itself:

- **Never sleep.** `fly launch` writes [settings that stop idle machines](https://docs.fly.io/launch/autostop-autostart). The adapter turns off both automatic stop and automatic start, and `doctor` checks that they stay off
- **The disk is not a backup.** A volume [lives on one physical server](https://docs.fly.io/volumes/overview), has no built-in replication and gets one snapshot a day. Fly.io advises at least two volumes per app. We run one coordinator with one volume and rely on the ledger copy in the store, so a lost server means a restart and not a lost run
- **Short tokens.** Fly.io tokens [last 20 years by default](https://docs.fly.io/security/tokens). The token that creates the app stays with the client. The coordinator gets one only if it also runs jobs on Fly.io. That token is limited to a separate app for jobs and has an expiry date
- **Secrets are environment variables inside the machine.** Fly.io does not show them again, but [anyone who can deploy to the app can read them](https://docs.fly.io/apps/secrets). The coordinator therefore gets its own app

#### Credentials

Files hold references, never values. The same references work for coordinators, stores and providers:

| Reference | Reads from |
|---|---|
| `env:NAME` | An environment variable |
| `keychain:NAME` | The system keychain |
| `file:PATH` | A file only you can read |
| `command:NAME` | A helper you configured, such as a password manager |
| `ssh-agent` | Your SSH agent |
| `ambient` | The cloud's own login chain, such as an AWS role |

A value pasted directly into a file is rejected with a message showing how to fix it. `sendit doctor` tests every connection and names the one that failed.

#### Staying safe when the coordinator moves or dies

- **The ledger is copied to the store** after every job commit, and at least once a minute. Losing the host's disk does not lose the run. Without a `[store]` there is no second copy, so `coordinator up` warns and `coordinator move` refuses
- **Only one coordinator is in charge.** Each start raises a number stored with the ledger. Agents refuse orders from a lower number
- **After a loss,** a new coordinator restores the ledger, lists the machines it owns and asks each agent what it is running

---

## 4. Job identity and storage

### 4.1 Job ID

Each job has a readable **key** (`seed-2371101-track1_prose`) and an **ID**. The ID is a SHA-256 over:

| Included | Recorded but not included |
|---|---|
| Entrypoint, stage and task name | Provider and region |
| Params, axes and seed | GPU model and driver version |
| Code files used by the stage | Price and timing |
| Environment lock, Python version, image digest | Secret names |
| Non-secret environment variables | Attempt number |
| SHA-256 of every dataset the stage declares | Machine name |
| IDs of parent jobs and which outputs are used | |
| Output declarations and ID format version | |

Rules:

- Every field is length-prefixed before hashing, so two different file trees cannot produce the same bytes
- Local paths never enter the ID. Two checkouts of the same commit give the same IDs
- GPU model can change numbers, so `pin_hardware = true` adds it to the ID. Mixed hardware inside one study is always reported
- The code bundler **stops with an error** on files it will not ship, such as compiled `.so` files. It never skips them silently. Executable bits are kept

### 4.2 The store

- Blobs are named by hash and written once
- A job commit is one small record: job ID, output hashes, parent output hashes, attempt and provenance
- **Order:** upload blobs, verify hashes, write the commit, then allow scratch cleanup. A crash at any point can be retried safely
- If two attempts of a job both finish, the first valid commit wins. The second is recorded, and a different result is flagged as nondeterminism
- One store serves many plans. It is not locked to a single plan
- Stored files are plain formats, readable without `sendit` or SkyPilot installed

### 4.3 Passing files between jobs

Jobs return a small JSON record and may declare named file outputs such as checkpoints. A later stage lists the outputs it needs and receives local paths. The JSON channel is capped at 1 MiB. Everything larger is a blob.

With an S3-compatible store, agents upload and download directly using short-lived links, so no storage password reaches a machine. One file may be up to 5 GB, the limit of a single S3 upload. A larger one fails with advice to split it. Without one, the coordinator copies files over SSH, which suits small runs only.

---

## 5. Configuration

### 5.1 `study.toml`

```toml
[study]
name = "natural-prose-lfu-babilong"
description = "Frozen ES slot memory vs human LFU-overwrite across 3 evaluation tracks"
entrypoint = "my_study.runner:run_stage"
summarizer = "my_study.measures:summarize_and_render"

[environment]
python = "3.12"
lock = "uv.lock"
image = "docker.io/runpod/pytorch@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

[code]
root = "src"
include = ["my_study"]

[params]
n_layers = 2
d_model = 256
n_heads = 4
es_gens = 2000
prose_steps = 2000

[practice]
seeds = [2371101]
params = { es_gens = 4, prose_steps = 2 }

[matrix]
seeds = [2371101, 2371102, 2371103, 2371104, 2371105, 2371106]

[[datasets]]
name = "wikitext2_bpe4096"
path = "runs/data/virgin_wikitext2_bpe4096.npz"
sha256 = "8066733da5adf466b6456ee0207103f518128aa52b00ee2f910bcfcf71300927"

[[datasets]]
name = "babilong_qa1"
path = "runs/data/babilong_qa1_official.json"
sha256 = "95b6ce0a623031ddc1c4fa102bfd8a9ddbe09d87ab61720141a3b977d8289b4a"

[[stages]]
name = "phase1"
tasks = ["p1_lfu", "p1_panels", "p1_slot_write_attn", "p1_slot_no_vmag", "p1_slot_sealed_occ"]
outputs = [{ name = "weights", path = "phase1" }]
resources = { gpus = 1, vram_gb = 10, max_jobs_per_gpu = 3, cpus = 1 }
timeout = "40m"

[[stages]]
name = "phase2"
tasks = ["track1_prose", "track2_bpe", "track3_babilong"]
inputs = ["phase1.weights"]
datasets = ["wikitext2_bpe4096", "babilong_qa1"]
outputs = [{ name = "audit_bundle", path = "audit" }]
resources = { gpus = 1, vram_gb = 10, max_jobs_per_gpu = 3, cpus = 1 }
timeout = "75m"
checkpoint_every = "10m"

[[stages]]
name = "merge"
tasks = ["merge_seed"]
needs = ["phase2"]
resources = { gpus = 0, cpus = 1 }
timeout = "5m"

[preflight]
command = ["python", "-m", "my_study.runner", "--fast-self-test"]
timeout = "3m"

[secrets]
names = ["HF_TOKEN"]
```

- **Stages are a graph.** `needs` waits for a stage. `inputs` waits for it and also delivers its files. By default a stage runs once per seed and axis combination. `scope = "study"` runs it once over all of them
- **Datasets are declared per stage.** A stage cannot see a dataset it did not list
- **Axes accept real values:**

```toml
[matrix]
seeds = [1, 2, 3, 4, 5, 6]

[matrix.axes]
arm = ["slot", "lfu", "delta"]
lr = [0.001, 0.0003]
n_layers = [2, 4]
```

An axis with the same name as a param overrides that param. Readable job keys are shortened when they get long. The job ID stays exact.

### 5.2 One job across many GPUs

```toml
[[stages]]
name = "pretrain"
tasks = ["pretrain"]
resources = { nodes = 4, gpus = 8, cpus = 64, memory_gb = 512 }
launcher = "torchrun"
timeout = "72h"
checkpoint_every = "20m"
```

`gpus`, `cpus` and `memory_gb` are per machine. A multi-machine job starts only when every machine is ready. If one is lost, all ranks stop and the job resumes from the last checkpoint on a full set. Launchers are `none`, `torchrun` and `jax`.

### 5.3 Target files

```toml
# targets/runpod-5090.toml
backend = "runpod"
total_gpus = 6
shapes = ["1x6", "2x3", "6x1"]
wait_for_stock = "30m"
retries = 1

[node]
gpu = "RTX5090"

[lease]
length = "3h"
renew = false
max_budget_usd = 30.00
max_hourly_usd_per_gpu = 1.39
```

```toml
# targets/fly-cpu.toml
backend = "fly"
region = "iad"
nodes = 4
retries = 1

[node]
size = "performance-16x"

[lease]
length = "3h"
renew = false
max_budget_usd = 15.00
max_hourly_usd_per_node = 0.7334
```

```toml
# targets/aws-train.toml
backend = "aws"
region = "us-east-1"
nodes = 4
spot = true
retries = 5

[node]
gpu = "H100"
gpus = 8

[lease]
length = "6h"
renew = true
max_budget_usd = 18000.00
max_hourly_usd_per_node = 60.00

[options]
security_groups = ["sg-0123456789abcdef0"]
```

**Changing provider means changing `backend`.** Study files and stored results do not change. GPU names are ours, and each adapter translates them.

**Two ways to ask for machines:**

- `nodes` with `node.gpus` asks for machines of one exact size
- `total_gpus` asks for a number of GPUs in any shape. `shapes` is tried in order, written as machines × GPUs. `1x6` is often in stock when `6x1` is sold out. Work starts as soon as some GPUs arrive, and different sizes can be mixed. If nothing arrives within `wait_for_stock`, the run ends with the reason and no bill

### 5.4 What each provider needs

| Backend | Reaches it with | Notes |
|---|---|---|
| `local` | Nothing | This computer |
| `ssh` | Your SSH agent | A list of machines you own |
| `runpod` | API v2 key | No spot pods, because v2 has none |
| `fly` | API token | CPU jobs only, because Fly.io has no GPUs any more. Needs `app`, a name for jobs only, and the `fly` program where the coordinator runs |
| `aws` | Signed EC2 calls, no AWS SDK | Needs `security_groups` or `ssh_from`. `sendit` never opens SSH to the world by itself. Machine images are used and container images refused. No fast networking between machines (EFA) |
| `slurm` | `sbatch` on this computer, or over SSH with `login` | One Slurm job per machine. Needs a shared home folder. The time limit is the hard stop |
| `kubernetes` | Your `kubectl` | One Job per machine, without access to the cluster's own API. The context is fixed when the run starts |

Slurm and Kubernetes report no price, so they need no `[lease]`. Without one, `options.hours` (default 24) is the hard stop.

---

## 6. Running jobs

### 6.1 What an experiment looks like

Experiments stay plain Python with no `sendit` import:

```python
def run_stage(ctx: dict) -> dict:
    state = load(ctx["resume_from"]) if ctx["resume_from"] else fresh(ctx["params"], ctx["seed"])
    for step in range(state.step, ctx["params"]["prose_steps"]):
        loss = train_step(state)
        ctx["log"]({"loss": loss}, step=step)
        if ctx["checkpoint_due"]():
            ctx["save_checkpoint"](state.save(ctx["scratch_dir"]), step=step + 1)
    return {"final_loss": evaluate(state)}
```

`ctx` also carries `axes`, `stage`, `task`, `datasets`, `inputs`, and the rank details for multi-GPU jobs. `ctx["seeds"]` splits the seed into separate ones for initialization, data order and data split.

### 6.2 The agent and the shim

The first revision ran `python -m sendit.worker` inside the research environment. That forced Python 3.12 and `pydantic` into every project. We split it:

- **`sendit-agent`** is one static Rust binary. It owns processes, the lease clock, heartbeats, logs, uploads and GPU readings. It needs nothing from the image
- **The shim** is one Python file using only the standard library, for Python 3.9 and later. It builds `ctx` and calls your function

They talk over a local socket, so stray prints cannot corrupt the protocol. The message format is versioned and described in language-neutral schemas.

**What this costs us:** a second toolchain, and Linux builds for x86-64 and ARM. In return the agent keeps working when the Python environment is broken, which is when we need it most.

### 6.3 Packing several jobs on one GPU

Two limits decide how many jobs share a GPU, and the lower one wins:

- `vram_gb` is the memory each job may use. With 32 GB and 10 GB jobs, memory allows three
- `max_jobs_per_gpu` is how many may run at once. Free memory does not mean free compute: eight 10 GB jobs fit on an 80 GB A100, while three may already use all of it

`vram_gb` without `max_jobs_per_gpu` is refused, so nobody shares a GPU by accident.

Turning off JAX preallocation does not cap memory, so declaring a size is not enough by itself:

- JAX jobs also get a memory fraction matching their request
- The agent watches use per process and stops the job that exceeds its own request, not its neighbours
- Where per-process readings are not available, `plan` reports packing as **not enforced**
- `sendit smoke` measures peak memory and compute, and suggests both values

#### Compiling once

JAX and `torch.compile` can spend minutes compiling a program that every seed shares. All GPUs of a machine use one cache:

- The first job of each program compiles while the others wait, for at most `compile_wait` (default 5 minutes)
- The cache is saved to the store when a machine ends, so the next launch starts warm. Copies are kept apart by GPU model, driver and environment
- If the first job crashes, the others stop waiting
- Repeat jobs and jobs that read sealed data never share. `share_compiled = false` turns it off for a stage

### 6.4 When things fail

| What happened | What we do | Uses a retry? |
|---|---|---|
| Machine lost or spot machine reclaimed | Replace it. Resume elsewhere from the last checkpoint | No |
| Machine fails 2 jobs in a row for its own reasons | Quarantine it and replace it | No |
| Out of GPU memory while sharing | Run once more alone on a GPU | Yes |
| Out of GPU memory while alone | Fail | No retry |
| Timeout, with a new checkpoint since the last attempt | Resume | Yes |
| Timeout, with no new checkpoint | Fail. It would only be paid for twice | No retry |
| Error in user code | Fail and show the traceback | No retry |
| Upload or download failed | Retry the transfer, keep the source file | No |

A machine must pass a health check before it gets work. A dead machine stops receiving jobs after its first missed heartbeat window, so it cannot drain the queue. Replacements are limited by the budget and by `max_replacements` (default: twice the machine count).

Each attempt has a number. Results from an older attempt are refused after a newer one starts.

### 6.5 Adding work while running

A plan can grow but never change: new jobs may be added, and existing jobs are never edited. Each addition records which finished jobs led to it. A study marked `fixed = true` refuses additions.

Search uses this. It runs on the coordinator, so it continues with the laptop closed:

```toml
[search]
method = "evolve"
trials = 60
at_once = 8
metric = "val_accuracy"
better = "higher"
patience = 20

[search.space]
lr = { low = 1e-5, high = 1e-2, log = true }
n_layers = [2, 4, 8]
```

- Methods are `random`, `grid`, `evolve`, or your own class as `module:Class`
- `stop_early` with `watch` ends poor trials while they run
- A failed trial does not fail the run. A search method that crashes ends its own run and no other
- Search works in explore mode only, and every trial counts as tuning effort in 0002

---

## 7. Money and cleanup

### 7.1 Budgets

- `max_budget_usd` is required for any paid target
- Spend counts every machine from request to confirmed release, including replacements
- A lease with `renew = true` extends only when spend so far, plus the next period for every machine, fits the budget. This replaces the old 24-hour limit
- At 80% of budget the user is told. Before the ceiling, jobs get a signal to save a checkpoint and stop
- `max_hourly_usd_per_node` or `max_hourly_usd_per_gpu` rejects expensive machines, and the real price is recorded at launch
- Storage and network charges are estimated separately and labelled as estimates

### 7.2 Four independent ways a machine gets stopped

1. **Normal teardown** by the coordinator, followed by checking the provider's list
2. **The agent's lease clock,** which works with no network
3. **A provider-side timer,** where one exists
4. **The reaper,** which runs every few minutes and compares the provider's list with the ledger

| Provider | Provider-side timer | Note |
|---|---|---|
| Runpod | [`stopAt`](https://docs.runpod.io/pods/pod-lifecycle.md) on the pod | It **stops** the pod and does not delete it. Volume storage keeps billing, so the reaper must delete it |
| AWS | EventBridge Scheduler, when `scheduler_role` is set | [`InstanceInitiatedShutdownBehavior=terminate`](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Using_ChangingInstanceInitiatedShutdownBehavior.html) turns the machine's own shutdown, set at first boot, into a termination. If the schedule cannot be made, the instance is terminated at once |
| Slurm | `--time` | The queue ends the job |
| Kubernetes | `activeDeadlineSeconds` | The cluster ends the Job |
| Fly.io | No lifetime setting found | Use [`auto_destroy`](https://docs.fly.io/machines/api/machines-resource) with the agent as the main process, so the machine goes when the agent exits |

`plan` shows which of the four are active for the chosen target.

### 7.3 Knowing which machines are ours

The name is written to the ledger **before** the machine is requested. Names look like `sendit-<owner>-<run>-<n>`. The reaper only touches names in our ledger or with our owner prefix. Other machines on the account are listed and never block a run, so two studies can run side by side.

---

## 8. Commands

| Command | Does |
|---|---|
| `new` | Add the next numbered experiment, such as `00001_slot-vs-lfu`, to `experiments/`, which shares settings, targets, history and results |
| `init`, `doctor` | Create a study that stands alone. Check tools and credentials without printing secrets |
| `plan` | Show jobs, reuse, time, cost and protections. Spends nothing |
| `smoke` | Run the preflight and a tiny job on one real machine |
| `run` | Start or resume. `--practice` for the small version, `--detach` to leave |
| `status`, `logs`, `attach` | Watch a run from any machine |
| `cancel` | Stop chosen jobs or a whole run, keeping finished results |
| `down`, `reap` | Release a run's machines. Find and release leftovers |
| `search`, `trials` | Start a run that adds trials as it learns. List them, best first |
| `export` | Copy a run to files, MLflow or W&B. Sending twice makes no copies |
| `mcp` | Serve AI agents (§8.3) |
| `coordinator up / status / move / down` | Manage the always-on coordinator |
| `check`, `freeze`, `amend`, `audit`, `report`, `data` | The rigor commands, defined in 0002 |

Every command supports `--json` and has documented exit codes. `run` accepts `--request-id`, so repeating a call cannot launch twice. Without a terminal, a paid run needs an explicit `--max-usd`. These rules make the CLI safe for AI agents and CI. Exit codes: 0 worked, 1 a job or check failed, 2 bad input, 3 refused, 4 cannot connect.

### 8.1 `sendit plan`

```text
$ sendit plan study.toml --target targets/runpod-5090.toml

Study        natural-prose-lfu-babilong
Machines     6 RTX 5090 (32 GB) on Runpod, as 1x6, 2x3 or 6x1
Jobs         54 total: 30 phase1, 18 phase2, 6 merge
Reuse        0 already done, 54 to run
Packing      3 jobs per GPU, 18 at once
Time         up to 2h 40m if every job hits its timeout (simulated, before retries)
Lease        3h 00m, leaving 20m spare
Cost         ceiling $25.02 of $30.00 budget
Checkpoints  phase2 every 10m. phase1 and merge restart from zero
Data         2 datasets, both match their SHA-256
Protections  teardown yes · agent clock yes · provider timer yes · reaper yes
Warning      coordinator is on this laptop: scheduling pauses if it sleeps
```

`plan` fails when the simulated time exceeds a lease that cannot renew, when the ceiling exceeds the budget, or when a job cannot fit on any machine. The simulation is an estimate. The lease and budget are the hard stops.

### 8.2 Life of a cloud run

```mermaid
sequenceDiagram
    actor User
    participant C as Coordinator
    participant P as Provider
    participant A as Agent
    participant B as Blob store

    User->>C: sendit run --detach
    C->>C: check budget, write machine names to ledger
    C->>P: request machines
    P-->>C: ready
    C->>A: start agent and lease clock, then health check
    User--xC: laptop closes
    C->>A: job and input hashes
    A->>B: fetch code, data and parent files
    A->>B: checkpoints and logs while running
    A->>B: final outputs
    A-->>C: finished, with output hashes
    C->>C: verify and commit
    C->>A: scratch may be deleted
    C->>P: release machines, confirm none remain
    User->>C: sendit status
```

### 8.3 AI agents

`sendit mcp` lets an AI agent use `sendit` over MCP. It can only read by default:

- `--allow-run` lets it start explore runs. `--max-usd` is its total spending limit, and the default is 0
- It gets its own token, which expires in a week and is revoked when the server exits. Everything it does is recorded as done by an agent
- It can only use study files inside the project, and it cannot approve plans or open sealed data

---

## 9. SkyPilot, and when a provider counts as proven

### 9.1 SkyPilot is on hold

No SkyPilot code exists. We would add an adapter only for a cloud that we do not cover and somebody needs. If so, it obtains and releases machines and does nothing else. Its managed jobs, pools, mounts, logs and dashboard stay unused, because each would become one more thing to rebuild.

### 9.2 When a provider counts as proven

Every adapter passes its tests against a pretend service in CI. That catches our mistakes and not the provider's surprises. A provider is called proven after all four pass on the real service, with the results in the repository:

1. **Same tests.** The failure drills in §11 pass
2. **Same results.** One reference study gives the same job IDs and equivalent outputs there and locally
3. **No leaks.** 100 scripted create-and-kill cycles leave zero machines. This only shows the leak rate is below about 3%, so the reaper stays on
4. **Known speed.** The median time from `run` to first job is recorded over 20 launches

These cost money, so a person starts them. None has been run yet.

---

## 10. Security

- **Host identity.** Each machine's SSH host key is recorded at first contact and must match afterwards. Turning host checks off is not allowed
- **Secrets.** Study files list names only. Values come from the environment or system keychain, go to the agent over the encrypted link, live in memory and are masked in logs. They never enter a plan, ledger, job ID or code bundle
- **Provider keys never reach a job machine.** Teardown from inside uses machine shutdown, not a cloud API key
- **The coordinator is the most sensitive part,** because it holds provider and store credentials. `coordinator up` copies only the ones listed in `sendit.toml`
- **Coordinator tokens** can be read-only, submit with a spending limit, or admin. They can expire and be revoked, and only a hash is stored. All traffic uses TLS or an SSH tunnel
- **Storage links** are short-lived and limited to one run
- **Code bundles** are scanned for likely secrets and unexpected data files before upload
- **Images** are named by digest. Tags are allowed only in practice runs

**Data isolation has two honest levels.** `declared` means only the listed datasets were sent and the code bundle holds no unlisted data files. `enforced` also blocks network access from the experiment process. Providers that cannot block it report `declared`. The words "air-gapped" and "provable" are gone, because the first revision checked only that the dataset list was empty.

---

## 11. Tests that must exist

Unit tests are assumed. These drills are what make the promises true. Each one runs on the local provider in CI, and on real providers before release.

| Drill | Must be true afterwards |
|---|---|
| Kill the client mid-run | The run finishes |
| Kill the coordinator, then restart it | No finished work is repeated. Running jobs reconnect |
| Delete the coordinator's disk mid-run | A new coordinator restores from the store, and the run finishes |
| Move the coordinator to another host mid-run | The run finishes. The old one can no longer give orders |
| Connect a clean machine with only a URL and a token | `plan`, `run` and `status` work |
| Kill a machine mid-job | The job resumes from its last checkpoint. No other job fails because of it |
| Make 1 of 18 slots fail instantly | It is quarantined, and all jobs finish |
| Cut the network during a checkpoint upload | The source file survives, and the upload completes later |
| Crash between saving files and committing | A rerun commits cleanly |
| Change one byte of a dataset | Only the stages that read it rerun |
| Add one seed | Only that seed runs |
| Check out the repository in another folder | Job IDs are identical |
| Block the coordinator from the provider | Every machine is still gone after its lease |
| Submit the same request twice | One launch happens |
| Run out of budget | Checkpoints are saved, machines released, spend at or under the ceiling |

---

## 12. What this spec records for 0002

Spec 0002 defines how `sendit` keeps experiments scientifically honest. That only works if the facts were captured, so 0001 records these for every run from the start:

- Every attempt, including failed, cancelled and practice ones. Nothing is silently dropped
- Params, axes, seed, code, environment, data and hardware for each job
- Which jobs led to which later jobs
- Every read of every dataset, by job and time
- Metrics as numbers with steps, not only log text
- Whether a run was practice, explore or confirm. Practice results use a separate store
- Which arm of a comparison each job belongs to
- Whether a person or an AI agent started it, and with which token
- Model size and GPU hours, where known
- A hash of the previous ledger entry, so later edits can be detected

---

## 13. Build order

| # | Built | Checked by |
|---|---|---|
| 1 | Job IDs, store, file passing, stage graph, typed axes | `test_basics.py` |
| 2 | Rust agent, shim, ledger, background coordinator, checkpoints | `test_crashes.py`, `test_commands.py` |
| 3 | Native Runpod, blob store, budgets, reaper, flexible shapes, `ssh` host | `test_runpod.py`, `test_stock.py`, `test_bucket.py`, `test_hosts.py` |
| 4 | GPU sharing, shared compiler cache, jobs across machines, spot recovery | `test_compiled.py`, `test_many_machines.py` |
| 5 | The rigor features in 0002 | `test_rigor.py`, `test_labels.py`, `test_anchors.py` |
| 6 | Search, W&B, MLflow and file export, MCP server | `test_search.py`, `test_connect.py` |
| 7 | Native AWS, Slurm and Kubernetes | `test_clouds.py` |
| 8 | Fly.io, as a coordinator host and for CPU jobs | `test_fly.py` |

### 13.1 What changes in the code we already have

| Today | Change |
|---|---|
| `ExecutionPlan.digest()` guards the whole store | Per-job IDs. The store accepts many plans |
| Dataset hashes are missing from job payloads, and absolute local paths are present | Hashes in, paths out |
| `[[waves]]` with string-only axes | `[[stages]]` graph with typed axes |
| `Artifact.data` carries all handoffs inside a 64 MiB frame | Small JSON plus blob references |
| `CUDA_VISIBLE_DEVICES` is one device per slot | Resource requests and placement |
| `LeasePolicy.lease_seconds` is capped at 24h | Renewable leases inside a budget |
| `FailureKind.is_transient` includes timeouts | The policy in §6.4 |
| Each worker loop keeps pulling jobs after its machine dies | Machine health, quarantine and replacement |
| Provider names are a `Literal` repeated across layers | Provider plugins |
| `FleetProviderPort` and `ProvisionedClusterPort` | `AllocationPort` and `NodeLinkPort` |
| `sendit.worker` needs Python 3.12 and `pydantic` | Agent plus shim |
| Sidecar transfer deletes the remote copy even when the download fails | Delete only after the hash is verified |
| A crash between sidecar publish and commit blocks every rerun | The commit order in §4.2 |
| SSH host checking is disabled | Recorded host keys |

What stays: the ring structure, strict parsing, the `deeplint` policies, deterministic bundling and the write-once idea.

---

## 14. Open questions

1. **Does Runpod's `stopAt` also delete a pod that has `terminateOnExit`?** If not, a stopped pod waits for the reaper
2. **Does EventBridge accept our one-time terminate target?** The exact target name is inferred from the documentation
3. **Does `docs/lineage.md` belong here?** It documents the SwaSlot paper rather than this tool. Proposed: move it to that project

---

## 15. Not yet checked against the real thing

Everything above is tested on macOS against pretend services. These have not been tried:

- Any real cloud account, GPU, Slurm queue or Kubernetes cluster
- Any real SSH server, S3 bucket, MLflow server or W&B account
- The agent running on Linux. It is built for x86-64 and ARM, and only the macOS build has run
- JAX and PyTorch jobs, including the compiler cache with a real compiler

One thing is not built: `doctor` cannot tell when a provider key allows more than `sendit` needs. Give it a limited key yourself.
