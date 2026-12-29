# Prepare the next study while the current one runs

Use two independent commands in the same study folder. The first runs the ordinary exploratory pipeline. The second watches the exact receipt printed by the first. Nothing in the second command can authorize a paid launch or replace a pipeline check.

```sh
uv run sendit handoff exports/workflows/WORKFLOW/receipt.json \
  --config handoff.toml --wait-seconds 3600 --json
```

Use the actual workflow directory in place of WORKFLOW. The default wait is zero for a completed workflow. The command only reads local evidence and runs the commands you explicitly supply. It does not rent a machine, submit a second run or start an AI reviewer. A stopped or slow handoff leaves the research pipeline alone.

## Trusted commands

Create a configuration for the study. These example scripts stand for local programs supplied by the experiment author. Remove any unused sections. Use a separate file for pipeline hooks.

```toml
workers = 2
timeout = 300

[prepare]
cases = ["python", "excluded_cases.py", "{out}"]
branches = ["python", "next_options.py", "{out}"]

[analysis]
recount = ["python", "recount.py", "{artifacts}", "{out}"]
breakdown = ["python", "breakdown.py", "{artifacts}", "{out}"]

[review]
controls = ["python", "controls.py", "{work}", "{out}"]
statistics = ["python", "statistics_check.py", "{work}", "{out}"]

[critic]
objections = ["python", "challenge.py", "{work}", "{out}"]
```

- **Preparation** starts while the main workflow is active. Use excluded fixtures, document options for each plausible outcome and prepare new tests. No live artifact path is passed. Use a fresh output folder, never edit files bound into the active workflow. Keep real decisions open.
- **Analysis** waits for successful main completion, release, export, replay, analysis and a completed pipeline review step. The pipeline's optional review can be unassessed. The handoff checks the export manifest and artifact hashes before making them available. Use this for independent recomputation and breakdowns that go beyond the required pipeline checks.
- **Review** starts after every analysis succeeds. Keep each initial verdict private until all are available. With Codex research roles, use the same verified evidence and give each a fresh context. If the slots are busy, stagger the reviews. Exchange objections after the independent round.
- **Critic** runs after all configured review tasks finish. Scripts can test counterexamples. The research critic still gets the last challenge after seeing the group's strongest arguments. The lead records the decision separately in the study notes. A successful packet does not establish a scientific pass.

Commands are trusted local processes with the user's permissions, normal environment and working directory. There is no shell interpolation and no sandbox. Use reviewed, result-blind commands for preparation. Use separate task output folders for independence. The program does not enforce blinding against a command that deliberately reads other files. Keep external services, paid launches, main scoring, source changes, plan amendments and automatic selection out of these commands.

Placeholders must be entire arguments. Each task receives a separate `{out}` under `exports/handoffs/ID/STAGE/TASK` with a captured task.log. After preparation, `{work}` points to the handoff directory, `{run}` names the main run and `{artifacts}` points to its read-only export. Read products from earlier stages using `{work}`. Timeouts apply per command. At most eight tasks may run at once. Failures stop later stages. Keep failed attempts and check the handoff.json status before using the results. The summary includes command fingerprints, times and the receipt digest. At launch each command must still match its original executable, arguments and explicitly named files. Imported helpers and external resources are outside this check. Logs and generated files stay local.

## Minimize repeated work

Use [image preparation](environment-reuse.md) before the first GPU run on a shared dependency lock. Verify actual startup and install time in the profile. Use [smaller smoke panels](throughput-smoke.md) only where a full excluded fixture verifies the larger dimensions and the resource report covers remaining growth. If local verification stops after a successful release, check [recovery eligibility](recovery.md) before renting another machine.

Measure the pipeline clock, time outside the pipeline, and time from verified evidence to the scientific decision separately. Include failed runs and repairs. Do not count branch preparation as a second independent experiment.

## Report where time can be saved

For optimization updates, lead with the elapsed time between verified results. Rank areas by potential seconds saved. For each area report measured time, percentage of the full cycle, proposed target, seconds saved and percentage reduction within the area. Label projected savings separately from measured comparisons. Name the intervention and the next test. Include misses, failed attempts and availability limits.

Run this from the repository root with explicitly selected consecutive studies. Use [local checks](local-checks.md) to compare serial and bounded parallel execution on identical inputs.

```sh
python scripts/measure_cycles.py "$previous" "$current" \
  --practice "$current/exports/practice-01.json" --targets targets.json
```

Use a saved first practice status with the study name, mode and submission time. Omit targets for the measured breakdown alone. Example targets in seconds for a short GPU study follow. They are planning assumptions. They do not change jobs, deadlines, staffing or scientific gates.

```json
{"before_practice":300,"practice_to_launch":180,"environment":35,"replay":20}
```

The first two buckets include any intervening work and idle time. They cannot establish how long a particular person or reviewer worked. Environment counts measured worker setup across the two leases. Boot and other waits remain with their respective smoke and main phases. Larger image pulls or concurrent work elsewhere may offset individual improvements. The projection holds all other durations fixed.

This breakdown requires one final verified pipeline in the second study with one worker per lease. Include all earlier timed failures. The first launch ends preparation. Failed pipelines count toward pipeline time in a separate bucket including their setup. Recovery covers the time between attempts. Only the successful pair contributes to the environment bucket. For several verified results use the ordinary command with no flags over all relevant studies. It counts timed failed attempts and shows the interval median and total outside time. Never drop failed attempts to improve a comparison.

For a single job per lease add `--split-worker` with `--practice`. This separates timed work such as `main_work_training` and `main_work_artifact_transfer` from the remainder of the lease. Timings must be complete and nonoverlapping, with durations that reconcile to the measured worker interval. Targets can use any reported area name. When a study stages artifacts concurrently, retain the unsplit totals and use its overlap profile instead.
