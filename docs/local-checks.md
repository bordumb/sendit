# Run independent local checks together

Run this helper from the directory where the checks normally run. It needs Python 3.12+ on a POSIX system and uses only the standard library. No workflow receipt is required. Use [handoff](parallel-reviews.md) for staged work that depends on verified pipeline results.

For example, save this as `checks.toml` in a checkout with the test dependencies installed.

```toml
workers = 2
timeout = 300

[checks]
cycles = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/unit/test_measure_cycles.py"]
runner = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/unit/test_run_checks.py"]
```

```sh
python scripts/run_checks.py checks.toml --out /tmp/local-checks-001
```

A `.json` file accepts the same fields. Each name must start with a letter or digit and contain up to 63 ASCII letters, digits, underscores or hyphens. Names must be unique ignoring case. The defaults above allow two concurrent commands and 300 seconds **per command**. Choose 1–8 workers and a timeout of 1–86400 whole seconds. Use one worker for a serial baseline and a fresh directory for each attempt.

Use only trusted local commands. Each array names an executable and its literal arguments. Commands inherit your working directory, environment and permissions, with standard input closed to user interaction. There is no shell expansion or sandbox. Keep paid work, external services, Sendit runs and changes to shared state out of these commands. Share only immutable inputs. Give commands separate scratch paths and account for nested workers, memory and log size. Keep dependent checks in separate batches.

The output directory must be new. Each `NAME.log` captures stdout and stderr together. A timeout kills the command's process group. Commands must wait for their children and keep them in the group. Other independent checks still run after failures.

Inspect `summary.json` for overall `status`, `config_sha256`, settings and wall time in `elapsed_s`. Each entry in `checks` gives its log, start offset in `start_s`, elapsed seconds, exit code and status (`passed`, `failed`, `launch_failed` or `timed_out`). Overlapping durations count once in the overall time. A successful batch requires exit code zero and a complete passing summary. Missing or interrupted results give no clearance to proceed. This helper leaves all required workflow gates and research reviews in place.

## Assemble independent parts of one local validation archive

Use [parallel assembly](../scripts/parallel_assembly.py) as the default for local validation archives with independent parts. The experiment defines the inputs, scientific checks and final layout. This helper uses only the Python 3.12+ standard library. It has no role in a submitted cloud job.

Put the checkout's scripts directory on the local Python path, then call the helper in a guarded main function from the study. For example, the following combines four independently evaluated bases.

```python
from parallel_assembly import assemble

if __name__ == "__main__":
    bank = assemble(range(4), evaluate_basis, combine_in_order)
```

- Define the worker as a top-level function. Reconstruct the same fixed inputs and parameters in each worker. Validate the smoke subset against its full part before returning. Use one library thread per process and avoid nested process pools.
- The default is four processes at most, capped by the number of parts and available CPU count. Set `workers=1` for a serial comparison or when memory is limited. Parts and final arrays can coexist in RAM during assembly.
- Only the parent combines results, preserving input order. If any worker raises an exception, the combine function never runs. Keep writes out of the workers. Use a fresh destination and require successful validation before accepting the output.
- Compare the completed result with a trusted serial reference byte for byte before adopting the path. Retain the full workload, precision, checks and seeds. An experiment with dependent state across steps must keep those steps together within a part.
