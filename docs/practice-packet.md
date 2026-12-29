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

### Catch errors earlier and rerun verification

The following optional fields belong in the same template when using `practice_review.py`. Declare them before the first practice. The scripts are examples supplied by the study. The `*.py` pin above covers all four files.

```json
{
  "precheck": {
    "schedule": ["python", "check_schedule.py"],
    "gradient": ["python", "check_gradient.py"]
  },
  "fixture": {"peak": ["python", "full_fixture.py"]},
  "verifier_only": ["audit.py"]
}
```

- Use `precheck` for quick independent tests on excluded inputs, such as covering every scheduled index and comparing a tiny gradient against the reference. A failure stops before Sendit starts.
- Use `fixture` for independent full-size local tests. Practice reserves the stage's declared CPU count, defaulting to one. With spare `workers`, fixtures run alongside practice and export using the remaining slots. Otherwise fixtures finish before practice starts. Set `workers` within available CPU and RAM, limit each check to one CPU and budget separately for library threads. These are command limits. The runner cannot constrain nested threads or memory.
- Both groups accept independent argv arrays, inherit the timeout and have their own logs and packet under the attempt directory. They can use `{out}` for scratch space. They take no practice or seed placeholders. Keep product dependencies in `checks`. Review waits for every group to succeed. Check the total in `times.json` to count overlaps once.
- Use `verifier_only` to name exact pinned files used exclusively by validation. The runner must be able to import the same Sendit package as the CLI. This option requires bundled code, a lockfile, no sealed datasets and a matching single practice job ID from the local compiler. For `uv.lock`, pin its adjacent `pyproject.toml` too. Never list a scientific plan, threshold, training dependency, fixture definition or data file as verifier code.

After diagnosing a verifier failure or editing an eligible verifier, inspect the original attempt, then recheck into a fresh directory. Keep the original location for subsequent verification.

```sh
python3 "$SCRIPTS/practice_review.py" docs/notes/checks.json exports/local-01 --explain
python3 "$SCRIPTS/practice_review.py" docs/notes/checks.json exports/local-02 --recheck exports/local-01
python3 "$SCRIPTS/practice_review.py" docs/notes/checks.json exports/local-02 --recheck exports/local-01 --verify
```

`--explain` prints changed pinned paths and, if eligible, which commands will run. It executes no commands. `--recheck` reruns **every** offline and post-export check against the original practice files. It never calls Sendit or reuses a check verdict. The original post-export packet may have failed. Its binding and receipts must remain intact, and the practice itself must have passed. A changed job identity, export, lock, study, template, other pin or file set requires a fresh practice. Keep all earlier attempts, including failures. Protect the original records against rewrites and keep the independent provenance audit.

To extend a passing older `practice_review.py` packet, leave its original template and **all** original pins and glob matches untouched. Put the opt-in fields and any extra commands in a second template. Keep the original checks, dependencies and outputs. Pass that second template as the first argument and append `--original-template docs/notes/old-checks.json` to each command above. The runner verifies the old packet in full before accepting it and binds both sets of inputs to the new evidence. A cached practice with reused jobs remains ineligible.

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
