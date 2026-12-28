# 0007 · Faster experiment workflows

This spec follows [0006](../specs/0006_localhost_dashboard.md). It covers four workflow changes. Spec 0008 covers the research library separately. The baseline came from 64 experiments with 34,379 ledger entries. The catalog took 101.4 seconds and an in-memory prototype took 1.3 seconds for the same Markdown. Boot and installation accounted for 40% of elapsed time across nine A100 runs. Five experiments shared one lockfile. One further smoke spent 1,165 seconds in preparation. These are measurements from one workspace. Compute, network, inventory and registry latency vary.

## P0 · Build the catalog once

Take one ledger snapshot per refresh. Fold each study once, preserving reads of shared data from other studies. Build the global run-to-version map once from default summaries. Use it for provenance-aware summaries. Reuse the default summaries for test touches. Follow disk overrides, pinned ancestors and cycles exactly as before. Include disk-only and ledger-only studies. Generate the complete atomic INDEX.md and filter the same rows for display on list. Never cache histories across calls. Keep versions, refresh after new and run, and confirm score hiding consistent.

Acceptance requires byte-identical Markdown and equal rows on the baseline, one history fold and at most two version computations per study, fresh entries visible immediately, and tests for filters, ancestry and reuse. Provide a read-only repeatable benchmark.

## P0 · Reuse environments

Resolve effective base images consistently across planning, doctor, image bake and container providers. Accept a named target for baking when the study leaves the base implicit. Detect matching dependency locks across sibling studies. Report lock identity, Python, platform, base, cache volume eligibility, verified image digest, recommendations and reasons for misses in text and JSON. Avoid registry traffic on ordinary planning with no candidate. Keep volume locality and stock checks. Distinguish a configured volume from a measured hit.

Reuse a compatible locally recorded, registry-verified digest automatically for exploratory Runpod jobs including smoke. Match the immutable base, Python, platform, lock and build inputs. Keep explicit choices authoritative. Skip ambiguous, stale, unpushed and incompatible entries. Never silently change frozen submissions. Preserve agent-side lock validation and runtime fallback. Provide an opt-out. Never bake, push, buy volumes or copy study code, data, credentials, results or history into images automatically. Keep the build context restricted to dependency inputs. Show elapsed provisioning and preparation while the worker starts, including in status JSON. Compare observed startup, including image pull time, for ordinary and accelerated setups with the same environment. Distinguish configured reuse from proof of a cache hit.

## P1 · Run an exploratory pipeline

From the experiment directory support `sendit pipeline --target runpod --max-usd 5`, local operation, JSON and an explicitly supplied trusted TOML file of argument vectors. Use the existing coordinator, compiler, doctor, cost and lease controls, smoke planner, files API and packing advice. Run local practice, doctor, plan, smoke, export and verify smoke, replan with measured sizing, run, export, replay, analyze and review in that order. A smoke can exercise reduced dimensions. Require explicit permission for measured GPU sharing, respect stricter user limits and leave manifests untouched.

Use one combined spending cap for both leases. Refuse unaffordable combinations before spending, reserve the first allocation even when the observed charge is lower, and recheck the second submission. Keep interactive assent and non-interactive limits. Do not tune, freeze, confirm, amend or unseal. Stop on any failed phase, missing release, hidden score, corrupt output, timed out command or failed decision gate. Leave a readable local record and the existing run ID on interruption. Never silently retry a paid job.

Record completion, teardown, export, verification, replay, analysis and review separately. Work on fresh, hash-checked exports. Pass paths and IDs as arguments without a shell. Store local receipts with run ID, artifact hashes, verifier identity/version, timing, outcome and logs. Detect changed inputs. Absent scientific checks remain visibly unassessed. Require an explicit smoke decision to advance and a separate research decision after analysis. Never infer scientific success from a successful process. Provide a way to check an existing run without launching another.

## P1 · Measure time and money

`sendit profile --last 20` reports individual runs and aggregate seconds and estimated dollars for provisioning, installation, training, evaluation, artifact transfer, verification and local bookkeeping. Include workflow analysis and review. Include failed attempts where recorded. Use recorded billing totals, expose unclassified time and cost, and avoid double-counting concurrent jobs, reused jobs or local work. Explain estimation, coverage, parallel machine time and missing telemetry. Historical runs must work with no new records. Offer machine-readable output and comparable startup groups. Keep private scores, credentials and artifact contents out of reports.

## Verification

Run the repository's lint, type checks, local integration tests and regression suite. Use fake providers and temporary workspaces for negative cases. Verify capped launches, teardown, decisions and evidence before testing speed. Measure the real catalog read-only. No live rental or registry publication is required to exercise the implementation. Report any unmeasured production speedups as unknown.

## Usage

Run commands inside a study. Update the coordinator and rebuild the local and Linux agents to collect all new timings. The profiler can read older ledgers through the updated coordinator. Live preparation clocks start when the worker connects and are ephemeral until the ready event records both startup durations.

### Check environment reuse

```bash
sendit doctor --target runpod
sendit plan --target runpod --json
sendit image bake --target runpod --registry ghcr.io/OWNER/sendit-envs --dry-run --no-push
sendit image list
```

Replace the target and registry with your own. Dry runs can query the registry. To publish, review the dependency files and Dockerfile, then run the bake command with `--push` in place of `--dry-run --no-push`. Use only registries you trust. A digest identifies the bytes supplied by that registry. It does not audit those bytes. A bake uses the lock and, for uv.lock, the adjacent pyproject.toml. Keep credentials out of both.

The default Runpod Python image works without adding a mutable tag to study.toml. An explicit study base still follows normal pinning rules. The image catalog records published digests with Python and platform. Run the bake command again to validate and register an older image that lacks those fields. The planner checks a matching candidate against the registry before use. Registry or identity mismatches leave the ordinary installation path in place. Auto-selection is limited to Runpod linux/amd64 exploration and smoke. Frozen and precompiled jobs bypass it. The selected digest contributes to job identity. Explicit baked images take precedence.

Use `--no-cache` on plan, smoke, run or pipeline to disable automatic images and remove target cache constraints for that invocation. A configured volume may constrain available datacenters. The planner never creates one. To compare configurations, use comparable fresh smokes and inspect `profile` groups for the same backend, GPU count and model, lock, Python and base. Compare boot plus preparation and include image pull time. Machines can differ even within a group.

### Run and verify

```bash
sendit pipeline
sendit pipeline --target runpod --max-usd 5 --config checks.toml
sendit pipeline --verify-run RUN_ID --config checks.toml --json
sendit profile --last 20
```

Local execution uses local practice, smoke and main. The second command can spend money. The last two commands submit no jobs. For a leased target, the default budget reserves a full main lease at the maximum rate and allocates the remainder to smoke up to the target limit. An explicit smoke allocation can leave room for renewal. For instance a $5 limit with a $1.65 smoke allowance and $3.25 per-lease cap gives at most $3.25 to the main run. Sendit checks the target's normal budget, timeout and token permissions. Existing job retry and replacement controls still apply within each submission.

Configure only checks you trust. Example checks.toml with user-supplied local scripts follows.

```toml
version = "analysis-1"
timeout = 1800
smoke_usd = 1.65
auto_size = true
verify = ["python3", "audit.py", "{artifacts}", "smoke"]
smoke_gate = ["python3", "check_capacity.py", "{work}", "{run}"]
replay = ["python3", "audit.py", "{artifacts}", "main"]
analyze = ["python3", "analysis.py", "{artifacts}", "{work}"]
review = ["python3", "review.py", "{work}"]
```

The commands run locally from the study folder. Each placeholder must occupy a whole argument. The command receives the run ID through SENDIT_RUN_ID as well. `{artifacts}` is a new read-only copy of the files for that run, using the same single-job or per-job layout as `files --out`. Write results to `{work}`, which holds receipt.json and the logs for this invocation. Hooks inherit the user's environment and privileges. They are trusted programs and can perform their own I/O. Keep them local and free of spending or publication actions. The spending cap covers Sendit leases only. The receipt records a hash of the command, executable, file arguments and version. Change the version when imported code or other verifier dependencies change.

1. Any nonzero exit, timeout or changed input stops advancement. A missing hook is recorded as unassessed.
2. A successful configured smoke_gate permits the main run. Otherwise a terminal prompt requests the decision. For unattended use, pass a gate or `--approve-smoke` to accept smoke after all configured checks. A failed gate always stops. The spending flag `--yes` is independent.
3. Enable auto_size only when smoke represents production dimensions. It applies conservative per-stage CPU, RAM and VRAM packing advice to eligible single-GPU jobs in memory, then replans. It never changes the manifest, model, seeds or GPU type.
4. Review is a separate command, after replay and analysis. A successful replay and review produce the label “review gate passed”. The reviewer determines its criteria. Missing replay or review leaves the decision unassessed. A pipeline neither promotes a candidate nor runs a confirmation.
5. On interruption, inspect `exports/workflows/<invocation>/receipt.json` and `sendit status RUN_ID`. An already submitted run can continue. Use `pipeline --verify-run RUN_ID` to re-export and verify an ended run. A smoke replay runs verify only and cannot start a dependent run. A new full invocation starts a new workflow. Receipts and logs remain local. They are diagnostic records, outside the scientific ledger.

### Read the profile

Use `--json` for per-run and aggregate results. The limit is 1–500 runs. Dollar totals come from recorded machine windows at each node's hourly rate. These estimates may differ from invoices. Wall time runs from submission to finish. Phase time counts machine-seconds, including concurrent machines, plus local workflow seconds reported separately by phase. Split each overlapping machine interval evenly across its running attempts. Job reuse creates no execution window. Failed attempts and idle or unclassified intervals remain visible.

Installation includes preflight and setup. Evaluation covers scoring jobs and stages starting with eval, evaluate, evaluation, score, validate, validation or test as an underscore-delimited word. Other job intervals count as training. For a combined train-and-evaluate job the profiler cannot split the tasks inside a single stage. The updated agent measures lead-rank output storage and publication. The profiler locates this interval at the end of the attempt, bounded by its duration. Older jobs include this time in their stage. Transfer also includes timed local downloads. Local replay, analysis, review, downloads, planning and catalog updates carry zero cloud charge. Standalone run and files commands save small timing files in exports/workflows/timings when invoked in a study. Only receipts available on the current computer contribute local times. Zero samples mean no measurement is available.

### Reproduce the catalog measurement

From a checkout with Sendit installed, run `.venv/bin/python scripts/benchmark_catalog.py /path/to/experiments`. Compare the same script against the previous checkout's interpreter. It opens SQLite in read-only mode, times collection and rendering separately from data loading and prints counters and hashes. Check the snapshot ID, row checksum and Markdown checksum before comparing time. No files are exported or rewritten.
