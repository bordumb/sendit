# Prepare local evidence for launch review

Run [prepare_launch.py](../scripts/prepare_launch.py) from the study directory on a POSIX machine with Python 3.12+ and the check dependencies installed. This extends the [local checks](local-checks.md) format with prerequisites and SHA-256 bindings. Use it after a successful local practice and a fresh export. Keep the actual practice, export, cloud smoke and main run separate.

A passing packet means every listed local command exited successfully and its declared files matched. **Scientific review remains unassessed.** The packet never authorizes spending or changes a plan. Keep independent initial verdicts and the final critical challenge. Show the plan and cost for human approval. Apply smoke measurements before any main run. All existing Sendit gates still apply.

## Prepare a manifest

Agree on identifiers, array shapes, denominators and validation rules before practice. Write the independent recount separately from the scorer. Prepare the commands and their dependency graph ahead of time. After export, confirm the run, study, practice outcome and artifact identities against the source records before binding those files. A hash of an old export cannot establish that it belongs to today's study.

Start from the existing JSON checks file. This example assumes the study supplies the named scripts and each command returns a nonzero exit status for disagreement. Adapt the arguments, expected products and input list to the study. Use the same locked local environment as the reference checks.

```python
import hashlib
import json
from pathlib import Path

plan = json.loads(Path("docs/notes/checks-01.json").read_text())
plan["checks"].update({
    "fixture": ["python", "fixture.py"],
    "audit": ["python", "audit.py", "exports/practice-01"],
    "score": ["python", "score.py", "exports/practice-01", "{out}/decision.json"],
    "recount": ["python", "recount.py", "exports/practice-01",
                "{out}/decision.json", "{out}/counts.json"],
})
plan["needs"] = {"recount": ["score"]}
plan["outputs"] = {"score": ["decision.json"], "recount": ["counts.json"]}
files = [
    Path("study.toml"), Path("requirements.lock"), Path("docs/notes/checks-01.json"),
    Path("exports/practice-01.json"), Path("exports/practice-01/bank.npz"),
    Path("exports/practice-01/summary.json"), *Path("src").rglob("*.py"), *Path(".").glob("*.py"),
]
plan["inputs"] = {}
for path in files:
    with path.open("rb") as stream:
        plan["inputs"][str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
with Path("docs/notes/prepare-01.json").open("x") as stream:
    json.dump(plan, stream, indent=2)
```

- Each entry in `checks` is an executable and literal argument array. Use only trusted local commands. They inherit the working directory, environment and permissions. There is no sandbox. Never include credentials, cloud operations, Sendit commands, plan changes, writes to shared inputs or review decisions.
- Pin **all** evidence, source, dependencies and scripts needed for this attempt. Include imported helpers, practice records, test scripts and any protocols or settings the checks read. Paths in `inputs` are relative to the working directory unless absolute. The helper cannot infer omitted files or assess whether the check list is complete.
- Independent checks can overlap. Use `needs` for every producer a command relies on. Here the recount reads the raw practice files independently and compares its counts to the score as soon as the score is available. Omit the dependency if both can run independently and add a separate comparison depending on both.
- The helper replaces `{out}` in arguments with the absolute fresh output directory. Declare every required generated file in `outputs` relative to that directory. Commands must use separate scratch space, create any needed subdirectories and wait for all children. Each output belongs to one producer. Empty or malformed content must fail the study-specific validation.
- `workers` limits simultaneous commands to 1–8 (default 2). Set `timeout` to 1–86400 whole seconds per command (default 300). Budget for nested workers, library threads, temporary data, logs and memory.

## Run and recheck

```sh
python ../../scripts/prepare_launch.py docs/notes/prepare-01.json --out exports/prepare-01
python ../../scripts/prepare_launch.py docs/notes/prepare-01.json --out exports/prepare-01 --verify
```

The first command requires a new directory. Before starting each command and at completion it checks the manifest, pinned inputs and completed products. Keep inputs small enough for repeated hashing. Each command uses the same timeout and process-group handling as the independent check runner. Unrelated commands can continue after failures. A missing or failed prerequisite blocks dependent work.

Read `packet.json` with its referenced configuration. It records the manifest and input digests, dependency graph, per-command log names, exit codes and statuses. Successful checks also bind logs and products by SHA-256. The per-command `start_s` and `elapsed_s` are relative to the start of local preparation and include process startup. Total `elapsed_s` counts overlaps once and includes evidence checks through final validation.

Use `--verify` just before review to recheck the completed packet and files without rerunning commands. It detects drift against the retained packet. Keep the packet and manifest with trusted records, since anyone able to rewrite both can replace the evidence. Missing, failed, interrupted or stale evidence requires investigation and a fresh attempt. Keep prior attempts.

## Synthetic timing check

Six Python commands shared three practice labels. A score produced a count, an independent recount checked it and four other commands checked file existence. Every command waited 80 ms to simulate independent latency. All six runs on an arm64 Mac with Python 3.13.5 succeeded with identical log and output digests.

| Pair | Worker order | Serial packet, s | Three-worker packet, s | Serial with CLI and recheck, s | Three workers with CLI and recheck, s |
|---|---|---:|---:|---:|---:|
| 1 | 1 then 3 | 0.703 | 0.232 | 0.835 | 0.363 |
| 2 | 3 then 1 | 0.702 | 0.233 | 0.834 | 0.369 |
| 3 | 1 then 3 | 0.700 | 0.228 | 0.829 | 0.357 |

The median including both CLI invocations fell from 0.834 to 0.363 s (56%). These synthetic delays demonstrate scheduling overlap only. Study preparation, real archive hashing, review time and the full practice-to-launch interval remain unmeasured here. Track [both sides of practice](parallel-reviews.md#report-where-time-can-be-saved) in actual studies.

Reproduce from the repository root with the test environment active.

```sh
python - <<'PY'
import json, runpy, tempfile, time
from pathlib import Path

test = runpy.run_path("tests/unit/test_prepare_launch.py")
baseline = None
for pair, order in enumerate(((1, 3), (3, 1), (1, 3)), start=1):
    for workers in order:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = test["setup_manifest"](root, workers=workers)
            for name in ("fixture", "audit", "reference", "controls"):
                config["checks"][name] = test["command"]("assert Path('practice').is_file()")
            for argv in config["checks"].values():
                argv[2] += "; time.sleep(0.08)"
            (root / "prepare.json").write_text(json.dumps(config))
            start = time.monotonic()
            for flags in ([], ["--verify"]):
                test["invoke"](root, *flags).check_returncode()
            elapsed = time.monotonic() - start
            packet = test["packet"](root)
            evidence = {name: row["sha256"] for name, row in packet["checks"].items()}
            if baseline is None:
                baseline = evidence
            assert evidence == baseline
            print(pair, workers, round(packet["elapsed_s"], 3), round(elapsed, 3))
PY
```
