# Prepare one Runpod image for several studies

A machine normally installs packages when it starts. If several studies need the same
packages, one container image can supply them all. Pulling the image still takes time.
Check the worker's report to see whether it actually used the packages.

## Check before building

Run this from a study directory. Replace the repository with one you control. The
command reads the local catalog and asks the public registry for digests. It starts
no coordinator, Docker build or rental and writes no files.

```sh
uv run sendit image prepare --target runpod --registry ghcr.io/owner/sendit-envs
```

To compare several studies, add their files in the same command. Only the listed
studies are examined. With no files, Sendit reads the current `study.toml`.

```sh
uv run sendit image prepare study.toml ../00002_other/study.toml \
  --target runpod --registry ghcr.io/owner/sendit-envs --json
```

Each group shares the same base image digest, Python version, Linux x86-64 platform
and exact bytes of `requirements.lock`. A changed comment in the lock creates a new
group. The hash identifies the group. The registry tag ends in that hash. A digest
identifies the actual image uploaded to the registry.

| Status | What to do |
| --- | --- |
| `ready` | The catalog and registry agree. Check the selected digest in your next plan. |
| `missing` | The registry returned a missing manifest and there is no local record. Review the proposed build. |
| `unverified` | Check connectivity and public read access. A denied request can also mean the repository does not yet exist. Sendit cannot safely build or register this tag. |
| `unregistered` | The tag exists. Ask the trusted publisher for the digest and build inputs. |
| `conflict` | Check `sendit image list` and the publisher's records. The command leaves existing entries alone. |

For a read-only automated check, add `--check --json`. Exit 0 means every group
is ready. Exit 1 means at least one is unavailable. Invalid inputs or an unresolved
base digest give exit 2. A failed check leaves the ordinary installation path available.

## Prepare a single group

If a trusted publisher already built the image, obtain the exact digest independently
from its build record. A registry tag alone cannot establish what is inside. The
following command checks the digest against the expected tag and saves a local
catalog entry. Replace the example digest with all 64 hexadecimal digits.

```sh
uv run sendit image prepare --target runpod --registry ghcr.io/owner/sendit-envs \
  --register ghcr.io/owner/sendit-envs@sha256:FULL_DIGEST
```

If the tag is missing and publication is authorized, review the displayed Dockerfile,
registry destination and every line of the lock, including comments. Both files go
to the Docker builder. The lock is visible in the image. Exclude credentials, paths
to private code and any other sensitive text. Use a trusted Docker Buildx builder,
a publicly readable repository with restricted writers, and preferably immutable
tags to prevent concurrent replacement. Confirm any builder, transfer or storage
charges with a person first. Replace the example hash with the reviewed group hash.

```sh
uv run sendit image prepare --target runpod --registry ghcr.io/owner/sendit-envs \
  --publish ENV_HASH
```

This builds and pushes once. The catalog is updated only after the registry digest
matches the Buildx result. If verification fails after the push, the image may still
exist remotely. Inspect the published digest before deciding whether to register it.
Neither action edits a study or starts a job. One registration serves all compatible
studies in the same workspace, including future studies.

The shortcut accepts a numeric Python version and a plain `requirements.lock` with
`package==version` pins, optional platform markers and comments. For other dependency
formats see [image bake](spec/0007_optimizations.md#check-environment-reuse). Use
a local Runpod target file or a name from `targets/`. The default Runpod base
is resolved automatically. Explicit bases must use an immutable digest. Studies
with their own `baked_image` already control that choice.

## Verify the result

Keep the usual practice, cost approval, cloud smoke, sizing and replan steps. On
exploratory Runpod runs and smoke, the planner rechecks the registry and selects
only a compatible catalog entry. Frozen and precompiled jobs keep their own choices.
Use `--no-cache` to opt out of automatic selection and target cache volumes.

Check `sendit plan --target runpod --json` for the selected digest. After an
approved run, check `sendit profile --last 20 --json` for the worker's recorded
startup path, verified hit and any fallback. Compare boot plus preparation on
matched hardware and software. Include misses, image pulls, build time and
maintenance when deciding whether repeated use saves time. See the
[throughput guide](throughput.md) for measurements and comparison tools.

## When a network cache helps

Use fresh installation for a short pair of leases unless measured reuse covers the fill. Never carry a temporary volume forward just to reach a predicted saving. For existing trusted volumes, include the region constraint and billable storage time. Match the platform, immutable base and build inputs, Python and full lock. Preserve the smoke, release, replay and cost checks.

Record these three durations on each lease, without adding worker setup twice.

- The worker reports setup time. It is part of machine preparation.
- The time from worker dispatch to the first training interval includes imports and warmup when marked.
- For broader startup comparisons add machine boot, preparation and the dispatch-to-training interval. Measure the whole cycle too, since queueing, transfers and teardown can change independently.

For a fresh lease taking F seconds, a first fill taking C seconds and a hit taking H seconds, estimate N fresh leases as N × F. Compare with C + (N − 1) × H plus one-time costs. Do this per timing definition and include misses. If H is at least F, repeated hits alone cannot recover a slow fill. Use a paired trial before making a default change.

In an exploratory A100 trial with a common Python 3.12 lock, ten fresh leases had median setup of 32.73 s. A network fill took 86.64 s and a hit took 0.005 s. With dispatch-to-training included the estimates became 40.66 s fresh, 106.78 s fill and 14.30 s hit. That scenario requires four leases including the fill to beat fresh installs before counting provisioning or storage. The workflows differed and lacked matching recorded base digests. This observation can guide a benchmark, but cannot predict another site's saving.

## Plan offline and compare measured leases

To group explicitly named studies without looking up the registry or opening the
catalog, run the following inside the first study. Omit `--base-digest` if all
studies already pin their base. Otherwise substitute the complete previously
verified default Runpod digest for `FULL_DIGEST`.

```sh
uv run sendit image prepare study.toml ../00002_other/study.toml \
  --target runpod --registry ghcr.io/owner/sendit-envs \
  --offline --base-digest runpod/pytorch@sha256:FULL_DIGEST --json
```

The `offline` status describes compatible build inputs only. The supplied digest
applies to studies without an explicit image and never changes their files. Repeat
the command online without `--offline` or `--base-digest`, add `--check` and verify
the same environment hash and selected image digest before counting on a hit.
Offline mode rejects checking, registration and publication.

Runpod shares a volume's Python environment only when the actual container
reference has a complete digest. Its key includes the image, Linux amd64,
Python, the lock archive and install command. The first use of the new key needs
a fresh fill even if an older key exists. Mutable or implicit base tags without
a pinned baked image use local installation. The configured mount, placement
constraints and associated costs still apply. Check `volume_eligible` in the plan.

For a paired trial, pin the same base in the study before practice. Keep the
workload, data center, GPU and worker versions fixed. Use the ordinary pipeline
with `--no-cache` for the baseline and retain each pipeline receipt. Mark the
actual start of training with `ctx["phase"]("training")` and optionally mark
warmup separately. Capture a profile after release.

```sh
uv run sendit profile --last 30 --json > exports/profile.json
python3 ../../scripts/compare_startup.py exports/profile.json \
  --uses 6 --build-seconds 120 --maintenance-seconds 30
python3 ../../scripts/compare_startup.py exports/profile.json \
  --uses 6 --build-seconds 0 --maintenance-seconds 10 --fill-run RUN_ID
```

These are illustrative scenarios. Supply one-time build and maintenance seconds
for the path being evaluated. The first example evaluates a baked image. The
second uses a single-machine volume installation independently confirmed to be
a first fill. Repeat `--fill-run` for independent fill trials to use their mean.
Use `--warm-volume` only if a trusted volume was already filled before the
comparison period. Without either flag the script withholds a volume decision.

- The profile's `seconds` covers provisioning plus preparation, including any
  image pull. `setup_seconds` is nested inside preparation.
- `first_training_seconds` estimates elapsed time from machine request to first
  training. It adds the coordinator's request-to-dispatch duration to the
  worker's offset to training. That offset includes imports, warmup and any
  other work before training. Imports have no separate timer. `warmup_seconds`
  measures the union of marked warmup intervals before training. Inspect
  `clock_gap_seconds` for dispatch and completion uncertainty.
- The script compares each observed image digest and volume configuration
  separately with matching fresh installs. It separates studies, purposes,
  regions, hardware and build identities. Check data center, workload and
  worker versions yourself. Missing identities, including older runs without
  environment receipts, contribute to `unmatched`. Inspect excluded samples
  and preflight failures before deciding whether the comparison is representative.
- `through_first_training` uses the mean of the observed steady hits and misses,
  including worker fallbacks. A measured fill replaces one of the expected
  leases. `break_even_uses` counts leases needed to recover costs, including
  equality. The decision favors fresh installation on a tie. Missing first
  dispatch markers, hidden intervals or incomplete measurements leave the
  broader comparison unavailable. A comparison also needs a worker-confirmed
  hit. Even a fast fallback installation cannot establish a reuse benefit.
  Keep the fresh path when evidence is insufficient.
- `total_seconds_saved` and `percent_saved` are projections over the requested
  horizon. They exclude queueing before request, the training itself, storage
  charges and teardown. Compare the full verified cycle and price separately.
