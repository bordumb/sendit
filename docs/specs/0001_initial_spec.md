# 0001 · `sendit`: Type-Driven Hexagonal Experiment & Cloud Fleet Toolkit

- **Status:** Accepted · Initial Architecture & Product Specification
- **Build & Tooling:** `uv` (`uv_build`), `ruff` (Google docstrings + strict lint), `ty` (static type checker), `deeplint` (architectural import boundaries), `typer` + `rich` (CLI)
- **Target Workloads:** Local CPU/GPU prototyping, massive air-gapped CPU discovery fleets (Fly.io), and multi-node / multi-GPU / shared-GPU cloud training & evaluation campaigns (Runpod, AWS EC2) with zero-framework multi-core independent auditing.

---

## 1. Motivation & Design Philosophy

Across hundreds of continual-learning and memory-discovery experiments, research code naturally scales along a steep operational curve:

1. **Fast local CPU sweeps** over seeds and synthetic streams.
2. **High-concurrency air-gapped CPU fleets** (e.g., 4 × 16-vCPU ephemeral Fly.io machines running 24–32 single-threaded evolutionary search slots) where zero evaluation data may touch remote hosts.
3. **Hierarchical multi-GPU cloud campaigns** (e.g., 6 × RTX 5090/4090 pods on Runpod or AWS EC2) where even a *single GPU* executes multiple independent jobs concurrently (such as 5 parallel Phase-1 discovery/tuning stages followed by 3 parallel Phase-2 Transformer evaluation tracks), sharing an on-host persistent compiler cache (`JAX` / `Triton` / `TorchInductor`), streaming live progress, pulling back multi-megabyte float32/float64 checkpoint bundles atomically as each seed finishes, and guaranteeing verified-empty cloud teardown under hard time and dollar lease caps.
4. **Zero-framework local multi-core audits** verifying saved checkpoints in pure float64 math across spawned CPU processes that enforce zero `jax` or `torch` imports.

Historically, scaling along this curve required writing a bespoke ~350-line orchestration script per study. `sendit` eliminates all per-study infrastructure code by separating **what an experiment computes** from **where and how it executes**.

### Core Engineering Rules

1. **Hexagonal Architecture (Ports & Adapters):**
   - The **Domain** ring contains pure immutable value types, cycle-checked job DAGs, device topologies, and wire protocol frames—zero I/O, zero subprocesses, zero cloud SDKs, zero CLI frameworks, and zero ML libraries.
   - The **Ports** ring defines structural `Protocol` contracts for fleet provisioning, execution slots, write-once artifact storage, audit journals, and studies.
   - The **Application** ring implements dependency-driven async DAG scheduling, deterministic source tarballing, SHA-256 dataset verification, declarative TOML DAG compilation, universal worker framing, and spawned multi-core isolated auditing strictly over ports.
   - The **Adapters** ring provides concrete driving adapters (`typer` CLI and Python SDK) and driven adapters (`local` CPU/GPU, `fly` CPU, `runpod` GPU, `aws` EC2 GPU/CPU, filesystem write-once store, and JSON fleet journal).
   - Import boundaries are enforced mechanically on every check via `deeplint` policies and architectural import tests.

2. **Type-Driven Development ("Parse, Don't Validate"):**
   - All boundaries parse raw TOML/JSON once into `frozen=True, extra="forbid", strict=True` immutable models.
   - Illegal operational states are **unconstructable**:
     - `slots_per_gpu > 1` combined with `preallocate_vram = true` is rejected at parse time, preventing deterministic multi-process VRAM OOMs.
     - `job_timeout_seconds > lease_seconds` or `max_compute_usd > max_budget_usd` is rejected before any cloud API call can be made.
     - Cyclic, duplicate, missing, self-referential, or format-mismatched DAG edges cannot form an `ExecutionPlan`.
     - Staged datasets require a validated 64-character lowercase `Sha256` digest and traversal-free `RemotePosixPath`; omitting datasets makes `manifest.is_air_gapped == True` hold by construction.

3. **Dual Authoring Ergonomics (100% Declarative TOML + Typed Python SDK):**
   - **Config-Driven Mode (default):** Researchers write plain Python science functions with zero `sendit` imports and declare sweeps or multi-wave pipelines (`Phase 1 -> Phase 2 -> Merge`) in `study.toml`.
   - **Typed Python SDK Mode:** Advanced dynamic graphs construct `ExecutionPlan` or implement `StudyPort` directly in Python and run on the exact same engine and target presets.

4. **Financial & Scientific Safety Invariants:**
   - Pre-flight clean-fleet guard (`allow_unrelated_instances = false` by default).
   - Dual-layer lease enforcement: coordinator timeouts + detached in-guest self-termination watchdogs (`sleep <lease> && self-terminate`) that fire even if the laptop loses Wi-Fi or crashes.
   - Forced teardown in `finally:` with active polling confirming `verified_empty = true`, recorded in immutable `lease.json`, `hosts.json`, and `closed.json` receipts.
   - Write-once atomic commits (`os.link` / atomic rename) storing plan digests, parent provenance digests, and sidecar SHA-256 receipts so interrupted runs resume cleanly even across different providers.

---

## 2. Hexagonal System Architecture

```mermaid
flowchart TB
    subgraph Driving["Driving Adapters (Inbound)"]
        CLI["Typer + Rich CLI (sendit)"]
        TOML["Declarative TOML Loader"]
        SDK["Typed Python SDK"]
    end

    subgraph Hexagon["Pure Core (Enforced by DeepLint + ty)"]
        subgraph App["Application Services"]
            Compiler["Declarative Matrix & Wave DAG Compiler"]
            Campaign["Campaign & Preflight Orchestrator"]
            Scheduler["Async Topological DAG Scheduler"]
            Bundler["Deterministic Code & SHA-256 Asset Bundler"]
            Auditor["Spawned Zero-Framework Multi-Core Auditor"]
            WorkerLoop["Request-Pinned NDJSON Worker Runtime"]
        end

        subgraph Ports["Hexagonal Ports (Protocols)"]
            StudyP["StudyPort"]
            FleetP["FleetProviderPort & ProvisionedClusterPort"]
            SlotP["ExecutionSlotPort"]
            StoreP["ArtifactStorePort"]
            JournalP["FleetJournalPort"]
        end

        subgraph Domain["Pure Domain Value Objects"]
            GraphD["ExecutionPlan, Job, Artifact, SidecarOutput"]
            TopoD["CpuSlotTopology, GpuSlotTopology, SlotCoordinate"]
            LeaseD["LeasePolicy, PinnedDataset, WorkspaceManifest"]
            ProtoD["WireFrame, FailureKind, JobOutcome"]
        end
    end

    subgraph Driven["Driven Adapters (Outbound Infrastructure)"]
        LocalA["Local Adapter (In-Process, Multi-CPU, Multi/Shared-GPU)"]
        FlyA["Fly.io Adapter (Ephemeral Multi-vCPU Machines)"]
        RunpodA["Runpod Adapter (Multi-Pod x Multi-GPU x Shared-GPU Slots)"]
        AwsA["AWS EC2 Adapter (Tagged GPU/CPU Fleet + UserData Lease)"]
        FsStore["Write-Once Atomic Filesystem Store"]
        FsJournal["JSON Fleet Audit Journal (lease / hosts / closed)"]
    end

    CLI --> TOML
    CLI --> Campaign
    CLI --> Auditor
    SDK --> Campaign
    TOML --> Compiler
    Compiler --> StudyP
    Campaign --> Scheduler
    Campaign --> Bundler
    Campaign --> FleetP
    Scheduler --> SlotP
    Scheduler --> StoreP
    Campaign --> JournalP
    Ports --> Domain
    App --> Ports

    LocalA -.->|"implements"| FleetP
    FlyA -.->|"implements"| FleetP
    RunpodA -.->|"implements"| FleetP
    AwsA -.->|"implements"| FleetP
    LocalA -.->|"spawns"| SlotP
    FlyA -.->|"spawns"| SlotP
    RunpodA -.->|"spawns"| SlotP
    AwsA -.->|"spawns"| SlotP
    FsStore -.->|"implements"| StoreP
    FsJournal -.->|"implements"| JournalP
```

---

## 3. Configuration Schemas (`study.toml` & `targets/*.toml`)

### 3.1 Declarative `study.toml` (Multi-Wave GPU Study Example)

```toml
[study]
name = "natural-prose-lfu-babilong"
description = "Frozen ES slot memory vs human LFU-overwrite across 3 evaluation tracks"
entrypoint = "my_study.runner:run_stage"
summarizer = "my_study.measures:summarize_and_render"

[params]
n_layers = 2
d_model = 256
n_heads = 4
es_gens = 2000
prose_steps = 2000

[practice_overrides]
es_gens = 4
prose_steps = 2

[workspace]
code_root = "src"
include = ["my_study"]

[[workspace.datasets]]
name = "wikitext2_bpe4096"
local_path = "runs/data/virgin_wikitext2_bpe4096.npz"
remote_path = "/tmp/data/virgin_wikitext2_bpe4096.npz"
sha256 = "8066733da5adf466b6456ee0207103f518128aa52b00ee2f910bcfcf71300927"

[[workspace.datasets]]
name = "babilong_qa1"
local_path = "runs/data/babilong_qa1_official.json"
remote_path = "/tmp/data/babilong_qa1_official.json"
sha256 = "95b6ce0a623031ddc1c4fa102bfd8a9ddbe09d87ab61720141a3b977d8289b4a"

[workspace.preflight]
command = ["python3", "-m", "my_study.runner", "--fast-self-test"]
timeout_seconds = 180

[matrix]
seeds = [2371101, 2371102, 2371103, 2371104, 2371105, 2371106]
practice_seeds = [2371101]

[[waves]]
name = "phase1"
stages = ["p1_lfu", "p1_panels", "p1_slot_write_attn", "p1_slot_no_vmag", "p1_slot_sealed_occ"]
sidecars = [{ name = "phase1_weights", relative_path = "phase1" }]

[[waves]]
name = "phase2"
stages = ["track1_prose", "track2_bpe", "track3_babilong"]
sidecars = [{ name = "audit_bundle", relative_path = "audit" }]

[[waves]]
name = "merge"
stages = ["merge_seed"]

[audit]
auditor_target = "my_study.audit:verify_seed_f64"
workers = 6
forbidden_modules = ["jax", "torch"]
timeout_seconds = 1800
```

> **Note:** For simpler studies without intra-seed waves, omit `[[waves]]`. Setting `seeds = [1, 2, 3, 4, 5, 6]` creates 6 independent jobs; adding `[matrix.axes] arm = ["vsml", "neuro", "assoc"]` expands the Cartesian grid (`6 × 3 = 18` independent root jobs). Omitting `[[workspace.datasets]]` marks the run provably `air_gapped = true`.

### 3.2 Reusable Target Presets (`targets/*.toml`)

```toml
# targets/local-cpu.toml
provider = "local"
retries = 0
timeout_seconds = 7200

[topology]
accelerator = "cpu"
slots_per_node = 6
threads_per_slot = 1
pin_jax_cpu = true
```

```toml
# targets/runpod-5090.toml
provider = "runpod"
name_prefix = "btsp-0237"
image = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
gpu_id = "NVIDIA GeForce RTX 5090"
min_cuda_version = "12.8"
cloud_type = "SECURE"
node_count = 6
retries = 1
allow_unrelated_instances = false

[topology]
accelerator = "gpu"
gpus_per_node = 1
slots_per_gpu = 3
host_threads_per_slot = 1
compiler_cache_dir = "/tmp/sendit_compiler_cache"
preallocate_vram = false
pin_jax_cuda = true

[lease]
lease_seconds = 10800
job_timeout_seconds = 7200
hourly_rate_usd_per_node = 1.39
max_budget_usd = 30.00
```

```toml
# targets/fly-cpu.toml
provider = "fly"
app = "btsp-workers"
region = "iad"
vm_size = "performance-16x"
image = "registry.fly.io/btsp-workers@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
node_count = 4
retries = 1

[topology]
accelerator = "cpu"
slots_per_node = 6
threads_per_slot = 1

[lease]
lease_seconds = 10800
job_timeout_seconds = 9000
hourly_rate_usd_per_node = 0.7334
max_budget_usd = 15.00
```

```toml
# targets/aws-g6e.toml
provider = "aws"
name_prefix = "sendit-gpu"
region = "us-east-1"
instance_type = "g6e.2xlarge"
ami_id = "ami-0abcdef1234567890"
key_name = "research-ephemeral"
security_group_id = "sg-0123456789abcdef0"
subnet_id = "subnet-0123456789abcdef0"
node_count = 6
spot = true
retries = 1

[topology]
accelerator = "gpu"
gpus_per_node = 1
slots_per_gpu = 3
compiler_cache_dir = "/tmp/sendit_compiler_cache"
preallocate_vram = false

[lease]
lease_seconds = 10800
job_timeout_seconds = 7200
hourly_rate_usd_per_node = 0.98
max_budget_usd = 25.00
```

---

## 4. The Six Core CLI Workflows & System/DAG Diagrams

In addition to `sendit init <dir>` (scaffolding a new study + target presets) and `sendit doctor` (probing local tools, GPUs, and cloud credentials without leaking secrets), day-to-day research revolves around **six core execution workflows**.

---

### Use Case 1: Zero-Spend Static Verification, Checksums & Cost Plan (`sendit plan`)

Before touching any compute or spending a cent, `sendit plan` parses both TOML files into immutable domain objects, verifies every local dataset's SHA-256 against its pinned hash, compiles the complete multi-wave DAG, checks for cycles and format mismatches, computes round-robin slot packing, and checks the worst-case lease ceiling against `max_budget_usd`.

```bash
$ sendit plan study.toml --target targets/runpod-5090.toml
```

```text
╭─────────────────────── sendit Execution Plan (Zero-Spend Check) ───────────────────────╮
│ Study           natural-prose-lfu-babilong                                             │
│ Provider        runpod (gpu · 6 nodes × 1 GPU × 3 slots/GPU = 18 concurrent slots)     │
│ Source Revision a94f10c8...d831 (deterministic SHA-256)                                │
│ DAG Topology    54 jobs across 3 waves (18 jobs/wave -> 1.0 slot wave per DAG wave)    │
│ Air-Gapped      False (2 pinned datasets verified locally via SHA-256)                 │
│ Compiler Cache  /tmp/sendit_compiler_cache (VRAM prealloc disabled for shared GPU)     │
│ Hard Lease Cap  10800s (3.00h) · Max Ceiling: $25.02 <= Budget Cap: $30.00             │
╰────────────────────────────────────────────────────────────────────────────────────────╯
```

```mermaid
flowchart LR
    TOML1["study.toml"] --> Parse["Strict Domain Parser"]
    TOML2["targets/runpod-5090.toml"] --> Parse
    Parse --> Hash["Verify Local Dataset SHA-256s"]
    Parse --> Compile["Compile Matrix x Waves into ExecutionPlan"]
    Compile --> Cycle["Topological Cycle & Format Check"]
    Parse --> Budget["Verify Lease Ceiling <= Max Budget USD"]
    Hash --> Report["Render Topology, Waves & Cost Table (Zero Cloud Calls)"]
    Cycle --> Report
    Budget --> Report
```

---

### Use Case 2: Local CPU / GPU Practice Prototyping (`sendit run --practice`)

While iterating on a new memory rule locally, `--practice` automatically clamps `seeds` to `practice_seeds`, applies `[practice_overrides]` (e.g., 4 ES generations and 2 training steps), isolates outputs inside `runs/<id>/practice` and `store_practice` (never polluting confirmatory results), and enforces single-thread BLAS/XLA CPU isolation (`OMP_NUM_THREADS=1`, etc.) across local cores.

```bash
$ sendit run study.toml --target targets/local-cpu.toml --run-dir runs/0237 --practice
```

```mermaid
flowchart TD
    subgraph Seed1["Practice Slice: Seed 2371101 (Clamped Steps & Gens)"]
        subgraph Wave1["Wave 1: Phase 1 Discovery & Tuning"]
            P1A["p1_lfu"]
            P1B["p1_panels"]
            P1C["p1_slot_write_attn"]
            P1D["p1_slot_no_vmag"]
            P1E["p1_slot_sealed_occ"]
        end
        subgraph Wave2["Wave 2: Phase 2 Evaluation Tracks"]
            T1["track1_prose"]
            T2["track2_bpe"]
            T3["track3_babilong"]
        end
        subgraph Wave3["Wave 3: Seed Aggregation"]
            M1["merge_seed"]
        end
    end

    P1A & P1B & P1C & P1D & P1E -->|"Typed Artifact Handoffs"| T1 & T2 & T3
    T1 & T2 & T3 -->|"Typed Artifact Handoffs"| M1
    M1 --> Store["Write-Once Practice Store (runs/0237/store_practice)"]
    Store --> Summary["Render practice_report/summary.json & results.md"]
```

---

### Use Case 3: 15-Second Live 1-Node Cloud Smoke Test (`sendit smoke`)

Before launching a 6-GPU fleet, `sendit smoke` provisions **1 ephemeral node** with a clamped 10-minute lease (~$0.01–$0.02), arms the detached in-guest self-destruct timer, uploads the deterministic source tarball, verifies GPU visibility and invariants via `[workspace.preflight]` (`--fast-self-test`), forcibly terminates the node in `finally:`, and asserts `verified_empty = true`.

```bash
$ sendit smoke study.toml --target targets/runpod-5090.toml --run-dir runs/0237-smoke
```

```mermaid
sequenceDiagram
    actor User
    participant CLI as "sendit smoke"
    participant Guard as "Clean-Fleet Guard"
    participant Cloud as "Cloud Control Plane (1 Pod)"
    participant Guest as "Remote GPU Host (SSH)"
    participant Journal as "Fleet Journal"

    User->>CLI: sendit smoke study.toml --target runpod-5090.toml
    CLI->>Guard: list_instances() -> verify no stray active pods
    CLI->>Journal: write lease.json (1 node, 600s cap, max $0.23)
    CLI->>Cloud: create_instance(count=1, min_cuda=12.8)
    Cloud-->>CLI: SSH endpoint ready
    CLI->>Guest: arm detached guest lease watchdog (sleep 600 -> self-delete)
    CLI->>Journal: write hosts.json
    CLI->>Guest: stage deterministic code bundle + init compiler cache
    CLI->>Guest: run preflight gate (--fast-self-test: CUDA + invariants)
    Guest-->>CLI: preflight PASSED (14.2s)
    CLI->>Cloud: finally: delete_instance() + poll until 0 alive
    Cloud-->>CLI: verified_empty = true
    CLI->>Journal: write closed.json (estimated_usd=$0.018, verified_empty=true)
    CLI-->>User: Smoke PASSED & verified empty
```

---

### Use Case 4: Full Multi-GPU + Shared-GPU Cloud Run with Incremental Checkpoints & Resume (`sendit run`)

In the full confirmatory campaign, `sendit` provisions 6 parallel GPU pods (`1 GPU/pod × 3 concurrent slots/GPU = 18 slots`). Each GPU runs multiple independent stages of a seed **simultaneously** without VRAM collisions (`XLA_PYTHON_CLIENT_PREALLOCATE=false`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) while sharing `/tmp/sendit_compiler_cache` so compiled kernels are reused immediately across slots. As each stage finishes, primary results and sidecar checkpoint bundles (`audit_bundle`) commit atomically to local disk—so an interrupted run resumes from already-committed checkpoints automatically.

```bash
$ sendit run study.toml --target targets/runpod-5090.toml --run-dir runs/0237
```

```mermaid
flowchart TB
    subgraph Coord["Local Coordinator (Laptop / Workstation)"]
        Sched["Topological DAG Scheduler (54 Jobs)"]
        Store["Write-Once Atomic Store + Sidecar Bundles"]
        Journal["Audit Receipts (lease.json / hosts.json / closed.json)"]
    end

    subgraph Pod0["Pod 0 · RTX 5090 (CUDA_VISIBLE_DEVICES=0)"]
        Cache0["Shared Compiler Cache (/tmp/sendit_compiler_cache)"]
        Slot00["Slot 0 (XLA prealloc=false, threads=1)"]
        Slot01["Slot 1 (XLA prealloc=false, threads=1)"]
        Slot02["Slot 2 (XLA prealloc=false, threads=1)"]
        Slot00 & Slot01 & Slot02 --- Cache0
    end

    subgraph PodN["Pods 1..5 · RTX 5090 (Identical 3-Slot Shared-GPU Layout)"]
        CacheN["Shared Compiler Cache"]
        SlotN0["Slots 0..2 per GPU"]
        SlotN0 --- CacheN
    end

    Sched -->|"NDJSON RequestFrame over SSH"| Slot00 & Slot01 & Slot02
    Sched -->|"NDJSON RequestFrame over SSH"| SlotN0
    Slot00 & Slot01 & Slot02 -->|"Live Progress + Result + Tarred Sidecars"| Store
    SlotN0 -->|"Live Progress + Result + Tarred Sidecars"| Store
    Coord -->|"finally: forced teardown & active 0-pod check"| Journal
```

---

### Use Case 5: Zero-Code Cloud Portability Across Fly.io CPU & AWS GPU (`sendit run --target ...`)

Because studies depend strictly on `StudyPort` and `ExecutionPlan`, moving an air-gapped Phase-1 ES study to 4 × 16-vCPU Fly.io machines—or migrating a 6-GPU Runpod study to AWS EC2 `g6e` instances—requires **zero changes** to study code or `study.toml`. Only the `--target` preset changes:

```bash
# Run air-gapped CPU evolutionary search across 4 x 16-vCPU Fly.io machines (24 slots)
$ sendit run es_discovery.toml --target targets/fly-cpu.toml --run-dir runs/es-fly

# Run full GPU Transformer campaign on AWS EC2 instead of Runpod
$ sendit run study.toml --target targets/aws-g6e.toml --run-dir runs/0237-aws
```

```mermaid
flowchart LR
    Study["Unchanged study.toml + Pure Science Code"] --> Engine["sendit Application Engine"]
    Engine --> Port["FleetProviderPort (Hexagonal Boundary)"]

    Port -->|"--target local-cpu.toml"| Local["Local Subprocess / In-Process Adapter"]
    Port -->|"--target local-gpu.toml"| LocalGPU["Local Multi-GPU Shared-Cache Adapter"]
    Port -->|"--target fly-cpu.toml"| Fly["Fly.io Machine Adapter (/bin/sleep Lease)"]
    Port -->|"--target runpod-5090.toml"| Runpod["Runpod Pod Adapter (Guest Watchdog Lease)"]
    Port -->|"--target aws-g6e.toml"| AWS["AWS EC2 Adapter (UserData Shutdown Lease)"]
```

---

### Use Case 6: Independent Multi-Core Zero-Framework CPU Audit (`sendit audit`)

After cloud GPUs finish training and their float32/float64 sidecar checkpoints are committed locally, `sendit audit` spawns fresh `spawn`-context local CPU worker processes across `N` cores (e.g., 6 cores with single-thread BLAS hygiene). Every worker asserts **before import, after import, and after execution** that `sys.modules` contains zero forbidden accelerator frameworks (`jax`, `torch`), replays checkpoints in independent float64 reference math, and writes `audit.json` (`allow_nan=False`).

```bash
$ sendit audit study.toml --run-dir runs/0237
```

```mermaid
flowchart LR
    Store["Committed Store & Sidecars (runs/0237/store)"] --> Coordinator["sendit audit Coordinator"]
    Coordinator -->|"multiprocessing spawn (clean sys.modules)"| W1["Core 1: Seed 2371101"]
    Coordinator -->|"multiprocessing spawn (clean sys.modules)"| W2["Core 2: Seed 2371102"]
    Coordinator -->|"multiprocessing spawn (clean sys.modules)"| W6["Cores 3..6: Seeds 2371103..06"]

    subgraph Guard["Per-Process Isolation Gate"]
        G1["Assert jax, torch not in sys.modules (pre/post)"]
    end

    W1 & W2 & W6 --> G1
    G1 --> Verdict["Aggregate Max |diff| & Gate Pass/Fail -> runs/0237/audit.json"]
```

---

## 5. Additional Recommended Engineering & Research-Integrity Rules

Beyond Hexagonal Architecture, Type-Driven Development, DRY Google-docstrings, and Conventional Commits, `sendit` codifies five additional rules learned from scaling `07-btsp` through Study 0237:

1. **Mechanical Boundary Enforcement (`deeplint` + Import Tests):** Architectural layers erode unless enforced in CI. Neither `domain`, `ports`, nor `application` may import concrete adapters, CLI libraries (`typer`, `rich`), or numerical frameworks (`numpy`, `jax`, `torch`).
2. **Air-Gap by Construction:** Remote synthetic discovery jobs declare `datasets = ()`; `WorkspaceManifest.is_air_gapped` is recorded in `lease.json` so benchmark virginity is machine-verifiable.
3. **Dual-Ended Lease Watchdogs & Verified-Empty Teardown:** Never rely solely on a client `finally:` block to stop hourly cloud billing. Every cloud instance arms an in-guest self-termination timer on boot, and cleanup actively re-queries the provider API until zero managed instances remain alive (`verified_empty = true`).
4. **No NaN/Inf Serialization & Content-Addressed Provenance:** All JSON summaries and audit artifacts enforce `allow_nan=False`, and every write-once job commit records the exact `ExecutionPlan` SHA-256 plus all parent commit digests so stale artifacts can never silently mix with modified code or configs.
5. **Process-Spawned Framework Isolation for Audits:** Independent verification runs in freshly spawned Python processes (`multiprocessing.get_context("spawn")`) that actively reject `jax` or `torch` in `sys.modules` before and after execution.
