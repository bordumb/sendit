# Prepare the next study and verify practice once

Measure time between verified results. Include failed attempts, work before practice, the interval from the first practice submission to launch, and both GPU leases. Report the subsequent scientific review time separately. Keep the preparation clock running if a local practice fails.

## While the current workflow runs

1. Use the [outcome-blind contract](prepare-research.md) in a handoff preparation task. Write conditional options. Do not commit to a scientific conclusion, spend or change the current plan.
2. Agree on axis order, identifiers, exact counting units, state budget, matched controls and tests before anyone implements them. Give the verifier the specification and input interface. Keep its reference independent of the implementation. Keep the recount independent of scoring internals.
3. Once the team has interpreted the evidence, select the next question and use Sendit to create the experiment. Give implementation work to separate owners using the verified contract. The test author, scorer and analyst can work while the model is being implemented. Keep the final critical challenge sequential.
4. Before starting practice, test the excluded generator across every index used by training and evaluation. Make sure source edits have finished. Start the full-size local fixture once inputs settle, in parallel with other work where CPU and RAM permit.

## From a new practice to a review packet

[practice_packet.py](../scripts/practice_packet.py) wraps [prepare_launch.py](prepare-launch.md) for a **single-stage, single-seed local practice**. Prepare one reusable JSON template before running practice. Use the existing checks, needs and outputs format. Replace the inputs mapping with a pin list of study-relative file paths or glob patterns. Each pattern must match at least one file. The example assumes the experiment supplies the two named programs. Include every other scientific check required for the study. Use a locked interpreter.

```json
{
  "workers": 3,
  "timeout": 180,
  "pin": ["src/**/*.py", "*.py", "docs/notes/plan.md"],
  "checks": {
    "audit": ["python", "audit.py", "{practice}", "{seed}"],
    "score": ["python", "score.py", "{practice}", "{out}/decision.json"],
    "recount": ["python", "recount.py", "{practice}", "{out}/decision.json"]
  },
  "needs": {"recount": ["score"]},
  "outputs": {"score": ["decision.json"]}
}
```

### One local command

Run inside the experiment on Python 3.12+ with a trusted Sendit executable on PATH, or pass its path with `--cli`. Set SCRIPTS to the absolute scripts directory of this checkout.

```sh
python3 "$SCRIPTS/practice_review.py" docs/notes/checks.json exports/local-01
python3 "$SCRIPTS/practice_review.py" docs/notes/checks.json exports/local-01 --verify
```

The [runner](../scripts/practice_review.py) fingerprints the declared inputs and checks the dependency graph before submitting one local practice. It exports only that run, verifies the inputs again, executes the parallel checks and saves times.json. Any failure stops the sequence and retains its directory for inspection. A new attempt needs a new directory. The second command rechecks the existing packet without executing the CLI or validation commands. This path does not launch smoke or main. Use the scientific audit to check the source identity recorded inside the run.

### When a practice already exists

Keep the CLI in the experiment directory. Set SCRIPTS to the absolute scripts directory of this checkout. Use fresh filenames for every new attempt. Use the actual Sendit executable for the checkout. On any failure inspect the logs before continuing.

```sh
set -eC
uv run sendit run --practice --json > exports/practice-01.json
run=$(python3 -c 'import json; d=json.load(open("exports/practice-01.json")); assert d["outcome"]=="done"; print(d["run"])')
uv run sendit files "$run" --out exports/practice-01 --json > exports/files-01.json
python3 "$SCRIPTS/practice_packet.py" docs/notes/checks.json exports/practice-01.json exports/files-01.json exports/review-01
python3 "$SCRIPTS/practice_packet.py" docs/notes/checks.json exports/practice-01.json exports/files-01.json exports/review-01 --verify
```

The wrapper checks local completion, cost, first attempt, seed, stage, study, run identity, dependency lock, Python, reported outputs and metric record if present. It snapshots the selected inputs and the entire exported file set. Verification rebuilds the file list and detects additions under the declared patterns. The output contains bound.json and review/packet.json with timings and log and product digests. Reviewers can read the same evidence independently.

Only run trusted commands. These are ordinary local processes. Validate source and artifact provenance inside the scientific audit, including the training-source digest saved by the job. The wrapper cannot reconstruct that evidence or prove that the author's pin list includes every dependency. External helpers require separate version control or hashes. Never accept a stale packet by refreshing the hashes. Keep old evidence and run a new attempt after diagnosing any discrepancy.

For multi-stage jobs use the generic runner and study-specific evidence checks. The helpers never skip or approve any review, cloud, replay, cost or release gate.

## GPU environment

Read [environment reuse](environment-reuse.md) before selecting a cache. Measure a cold fill, a verified hit and a fresh baseline. Include imports, warmup, provisioning, failed attempts, storage lifetime and region constraints. A cached interpreter can defer work until the first import. Use the existing lockfile in every case. Require explicit resource ownership and bounded cleanup for temporary volumes.
