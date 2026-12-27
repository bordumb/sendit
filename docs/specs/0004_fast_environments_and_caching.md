# 0004 · Fast environments & safe caching

- **Status:** Built (2026-12-27). Implemented and verified with startup telemetry, Layer A `[cache]`, Layer B `sendit image bake`, and unit/drill tests.
- **Scope:** Cutting cloud GPU pod startup from 1–4 minutes down to ~15–30 seconds without weakening reproducibility or polluting experiments.
- **Builds on:** [0001](0001_initial_spec.md) (locked environments & provider adapters) and [0002](0002_scientific_rigor.md) (pinned digests & immutable provenance).

---

## 1. The problem

On live Runpod A100 runs, we observed two consistent sources of dead GPU billing before a single training step executes:

1. **Image pull + cold pod startup:** 25 seconds to 3.5 minutes on a fresh pod.
2. **Runtime package installation (`uv pip install -r requirements.lock`):** Downloading and unpacking multi-gigabyte CUDA wheels (`jax[cuda12]`, `torch`, cuDNN, NCCL) on *every* new pod — while paying \$2–\$4/hour for an idle 0% GPU.
3. **Cold compiler caches:** Recompiling XLA/JAX or TorchInductor graphs from scratch whenever a pod restarts or a new wave boots on a different host.

On a 10-minute smoke or kill-switch run, 3 minutes of cold boot + install is **30% of the entire cloud bill** spent doing zero science.

**The promise:** Keep the exact same lockfile-driven reproducibility guarantees, while letting developers opt into **shared warm caches** and **content-addressed pre-baked images** so GPUs start training almost immediately — and show exact boot/install vs compute time in `sendit status` and `smoke`.

---

## 2. Core invariant: caches accelerate, never change truth

Every optimization in this spec must obey four strict rules:

1. **Lockfile is the single source of truth.** A cache or pre-baked image may only satisfy the exact packages pinned in `requirements.lock` (or `uv.lock`). If a lockfile changes by one byte, stale environments are never reused.
2. **Cache miss = clean fallback, never a failure.** If a cache volume is unavailable, read-only, corrupted, or on a different datacenter, `sendit` logs a short notice and falls back transparently to fresh runtime installation.
3. **Zero cross-study data leakage.** Shared caches may hold *immutable* build/install artifacts (wheels, `uv` cache, XLA/Triton compiled kernels keyed by full compiler+GPU+HLO hash) — **never** datasets, model checkpoints, or study outputs.
4. **Digest-pinned in confirm mode.** Pre-baked images used in `--confirm` runs must be pinned by exact `@sha256:...` digest, never mutable tags like `:latest`.

---

## 3. Two complementary layers

Different teams have different infrastructure comfort levels, so `sendit` supports two independent layers that compose cleanly:

| Layer | Setup effort | Cold-start time | Best for |
|---|---|---|---|
| **Layer A: Persistent package & compiler cache** | 1 line in target config (e.g. Runpod network volume or local cache dir) | ~20–40s (no wheel downloads, warm XLA cache) | Fast iteration while dependencies still change weekly |
| **Layer B: Content-addressed pre-baked images** | `sendit image bake` (builds once per lockfile hash) | ~10–25s (venv already inside image, zero install step) | Stable stacks (`jax[cuda12]`, `torch`) & multi-pod studies across any datacenter |

---

## 4. Layer A · Shared package & compiler cache

### 4.1 Configuration in target file (`targets/runpod.toml`)

```toml
[cache]
# Provider-native persistent volume (optional; mounted at /sendit-cache)
volume_id = "nv_abc123"     # or name = "sendit-cache-us"
mount_path = "/sendit-cache"
uv_cache = true             # UV_CACHE_DIR=/sendit-cache/uv
compiler_cache = true       # JAX_COMPILATION_CACHE_DIR, TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR
max_gb = 40                 # LRU trim when volume exceeds soft cap
```

### 4.2 Cache layout & isolation

All cached paths are namespaced by platform + CUDA + Python ABI so incompatible binaries never collide:

```text
/sendit-cache/
├── uv/                                   # uv global wheel/archive cache (content-addressed)
├── venvs/<env_fingerprint>/              # optional ready-to-use venvs (atomic rename + .complete marker)
└── compilers/
    ├── jax/<jax_ver>-<cuda>-<gpu_arch>/  # XLA persistent compilation cache
    └── torch/<torch_ver>-<cuda>-<gpu_arch>/
```

Where `<env_fingerprint> = sha256(base_image_digest, python_version, lockfile_sha256, os, arch)[:16]`.

### 4.3 Concurrency & crash safety

Multiple pods (or multiple jobs on one pod) may mount the same cache concurrently:
- **Lock-free read / atomic publish:** Installing a venv builds into `<env_fingerprint>.tmp.<node_id>` and atomically moves into place with a `.complete` marker containing the lockfile SHA-256.
- **No partial corruption:** If a pod dies mid-install, stale `.tmp.*` directories older than 30 minutes are ignored and pruned lazily.
- **Datacenter constraint awareness:** Runpod network volumes are datacenter-scoped. `sendit plan` explicitly checks stock *in the volume's datacenter* and warns clearly if attaching the volume narrows GPU availability (`"Cache volume nv_abc123 restricts stock to US-TX-3 (A100 stock: none). Run with --no-cache to use all datacenters"`).

---

## 5. Layer B · Content-addressed pre-baked images

For multi-pod runs spanning any datacenter (where a datacenter-pinned network volume would hurt GPU stock), pre-baking the locked environment into a container image eliminates *both* datacenter lock-in and runtime wheel installation.

### 5.1 Workflow

```bash
# Build & push a reproducible image for this study's base image + requirements.lock
sendit image bake --registry ghcr.io/myuser/sendit-envs

# Inspect baked images and which studies use them
sendit image list
```

### 5.2 Deterministic image tagging & pinning

1. `sendit` computes `env_hash = sha256(base_image_digest + python + requirements.lock)[:16]`.
2. Checks the registry first: if `ghcr.io/myuser/sendit-envs:env-<env_hash>` already exists, skips building completely and returns its `@sha256:...` digest.
3. Otherwise generates a minimal deterministic `Dockerfile` in a temp build context:
   - `FROM <pinned_base_image_digest>`
   - Installs `uv` + runs `uv venv /opt/sendit-venv --python <ver>` + `uv pip install --no-cache -r requirements.lock`
   - Writes `/opt/sendit-venv/.sendit-env.json` with `{ "env_hash": ..., "lock_sha256": ..., "base_digest": ... }`.
4. Builds (via local Docker/Buildx for `linux/amd64`, or an optional cheap remote CPU builder so Apple Silicon Macs don't emulate x86_64 slowly!) and pushes to the configured registry.
5. Writes the immutable digest into `study.toml` (or records a local image map in `experiments/.sendit/images.json` when using `--auto-pin`):

```toml
[environment]
python = "3.12"
lock = "requirements.lock"
image = "runpod/pytorch@sha256:61a4aafb..."
baked_image = "ghcr.io/myuser/sendit-envs@sha256:9f3c..."  # verified against env_hash at launch!
```

### 5.3 Runtime verification on the GPU pod

When the agent starts inside a `baked_image`:
- Reads `/opt/sendit-venv/.sendit-env.json` and verifies `lock_sha256 == study.lock_sha256`.
- **Match:** Skips `uv pip install` completely — starts executing jobs in **< 2 seconds** after container boot!
- **Mismatch** (e.g., user edited `requirements.lock` without re-baking): prints a clear warning (`"baked_image is stale for current requirements.lock; falling back to runtime install — run 'sendit image bake' to update"`) and installs cleanly into a fresh venv. Never silently runs wrong package versions!

---

## 6. Startup breakdown telemetry (measure before optimizing)

Add three lightweight timing fields to `NodeInfo` / `Usage`:
- `boot_seconds`: machine requested → agent connected
- `prepare_seconds`: agent connected → environment ready (venv + dataset sync)
- `compute_seconds`: actual job execution time

Display this transparently in `sendit smoke` and `sendit status`:

```text
Startup   boot 28s · install 64s · data sync 4s (96s before first job, $0.06)
Tip       install took 64s on every pod — run 'sendit image bake' or attach a [cache] volume to save ~1m/pod
```

Developers only pay the complexity of image baking when the measured startup breakdown proves it actually saves meaningful time or money.

---

## 7. Security & failure modes

| Failure mode | Required behavior |
|---|---|
| Registry credentials needed for private baked images | Reuse `sendit`'s `.env` / provider registry credential config; never log tokens or bake secrets into image layers (Dockerfile copies *only* `requirements.lock`). |
| Apple Silicon Mac building `linux/amd64` CUDA wheels | Warn if QEMU emulation is detected and recommend `--builder remote` (or Layer A cache volume) so builds stay fast. |
| Corrupted XLA/Triton cache entry causing job crash | On repeated compiler crash when cache is enabled, automatically retry once with a fresh node-local compiler cache dir and mark the shared entry suspect. |
| `baked_image` deleted from registry | `sendit plan` checks manifest existence (best-effort) and cleanly falls back to `base_image` + runtime install if missing. |

---

## 8. Implementation & verification plan

1. **Startup timing telemetry:** Record `boot_seconds` and `prepare_seconds` per node and surface them in `status` and `smoke` advisor.
2. **Layer A (`[cache]`):** Add optional `CacheConfig` on `Target`, wire `UV_CACHE_DIR` & compiler cache paths into agent `prepare`, and add datacenter-aware stock warning in `planning.py`.
3. **Layer B (`sendit image bake`):** Add deterministic `env_hash` calculation, Dockerfile generator, runtime `.sendit-env.json` lockfile verification, and automatic fallback when stale.
4. **Verification drills:**
   - Unit tests for `env_hash` determinism, stale `baked_image` fallback, and datacenter stock warning.
   - Local drill proving a warm cache skips re-downloading wheels and a corrupted `.tmp` directory is safely ignored.
   - Confirm-mode drill rejecting unpinned `:latest` `baked_image` tags.
