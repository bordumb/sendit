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
