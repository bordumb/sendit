# Sendit research library

Python primitives for paired experiments, exact replay and descriptive plots. The
package runs independently and uses the Python standard library.

## Install and run

From the Sendit repository root, with Python 3.12 or later:

```sh
python -m pip install ./research
python research/examples/paired_workflow.py /tmp/paired-effects.svg
```

The example defines its own world with two branches and computes the classmates
shared across those branches before applying its thresholds. It compares the same
three worlds under both conditions and shows a gain, a regression and a tie.

## Choose the unit of comparison

Pass an iterable of `(id, value)` pairs to `align_pairs`, `binary_changes`, or
`matched_effects`. Identifiers are nonempty strings and matching is exact.
Pairing preserves baseline order and checks that both sides contain the same
unique IDs. Use `align_pairs` with structured values when you need to inspect or
score a transition yourself. `binary_changes` expects boolean outcomes.
`matched_effects` takes numeric scores and computes candidate minus baseline. Give
an exact mapping of unit IDs to group labels for subgroup means.

Define the unit at the level needed for your experiment. For example, a world
can contain multiple correlated branches, several time points and a set of
shared hypotheses. Keep those identifiers in the values, calculate within-world
statistics using your existing code, then use world IDs when reporting world
means. Group labels summarize a breakdown. They leave the weights of the units
in the overall mean unchanged.

## Compose checks

Use `score_observation(scores, floors)` on one observation with exactly one
finite numeric score for each requirement. Floors are inclusive. The order of
the floor mapping determines the first failure. Supply the actual measurements
and thresholds yourself, including any intersections across branches, retention
requirements or custom failure rules.

Use `replay(predict, inputs, expected, snapshot=..., equal=...)` to compare all
ordered predictions, with zero-based indices for mismatches. Each input needs
one expected output. The snapshot is a callback returning immutable bytes of
the frozen model, such as a stable serialization of learned parameters. It is
checked after each comparison and at the end of the stream. Keep mutable
per-stream state outside the snapshot. A custom comparator can compare arrays
or apply the tolerance defined by your experiment.

`plot_effects(effects.units)` returns a standalone SVG with a shared zero line
and signed effect values. Write it to a file using UTF-8.

## Bundle for remote execution

When a worker must import the library, copy `research/src/sendit_research` into
your experiment's code root. Include the MIT license from this directory with
the vendored source, for example as `src/sendit_research/LICENSE`. If your code
root is `src`, list both packages in the study's manifest:

```toml
[code]
root = "src"
include = ["your_experiment", "sendit_research"]
```

Sendit bundles those files with the job. The library has no dependencies to add
to the worker's lockfile. Update the vendored copy deliberately so the study's
code hashes track the exact version it used.

## Share work without changing the evidence

The scheduler never imports this package.

- `assemble(inputs, build, combine, workers=4)` builds independent parts in spawned CPU processes. Use a main guard, a picklable builder and one numerical thread per process. It preserves order and repeated inputs. Set `workers=1` for the serial reference. A failed build prevents combination.
- `ordered(work, run, Limits(...))` bounds concurrent threads by CPU and memory and validates one result per stable ID. Reserve memory for shared inputs and the complete returned list separately.
- `group(parent, identities)` returns first occurrences and an inverse map. At each depth, evaluate `first` and call `restore` to recover every observation. Separate resets, models, wiring, bases and random contexts. Immutable byte tuples must encode all remaining influences, including timing, feedback, probes and answer books. Compare to unshared replay first.
- `Layout`, `encode` and `decode` preserve SF01 files. Obtain the descriptor independently, cap decoded length, reverse any transform and compare reconstructed bytes. Verify the complete ordered set of part IDs separately. Sendit transports the result as an opaque file.
- `joint_passes(conditions)` returns IDs passing every named panel in the first panel's order. Supply every unit, including failures. Two conditions can each have two successes while only one start passes both.

```python
from sendit_research import joint_passes

common = joint_passes({
    "original": [("A", True), ("B", True), ("C", False)],
    "rotated": [("C", True), ("B", True), ("A", False)],
})
assert common == ("B",)
```

The legacy paths `scripts/parallel_assembly.py`, `examples/throughput/replay.py` and `examples/throughput/framing.py` are relative links to the standalone modules. Old checkout imports require symlink support. Copy file contents when vendoring a single module. Prefer the package for new studies and pin the exact source. Existing vendored copies retain their own version.

## Replay deterministic prefixes

Use `replay_prefixes` for equal-length rows with one write and an optional pure
read after each write. Row and step indices start at zero. The default path runs
one full row at a time and ignores write keys. With `reuse=True`, each step
evaluates unique transitions under their exact parent, then unique queries under
their resulting state. Every requested output returns in row and step order.

```python
from sendit_research import replay_prefixes

model = b"fixed"
feedback = (b"AB", b"AC", b"AB")
books = (b"left", b"right", b"left")
options = dict(
    contexts=[(model, b"draw-1", b"zero-reset")] * 3,
    steps=2,
    reset=lambda i: b"",
    write_key=lambda i, t: (b"x", feedback[i][t:t+1]),
    write=lambda state, i, t: state + b"x" + feedback[i][t:t+1],
    read_key=lambda i, t: (b"q", books[i]) if t == 1 else None,
    read=lambda state, i, t: model + state + b"q" + books[i],
    snapshot=lambda: model,
)
reference = replay_prefixes(**options)
shared = replay_prefixes(**options, reuse=True)
shared.verify(reference.rows, times=((1,),) * 3, encode=bytes)
assert (reference.writes, reference.reads) == (6, 3)
assert (shared.writes, shared.reads) == (3, 2)
```

Supply a tuple of nonempty byte fields for each identity. Include reset, fit,
basis, wiring, independent draw and random stream in each context where relevant.
Include the observation, feedback and every other transition input such as time
or masks in the write key. Read keys include the query and all influences on
that read. Return `None` to skip it. Start a fresh call at a reset. Keep any
internal read-before-write computation inside `write`. Use `group` directly
for other schedules.

Callbacks must be deterministic. Return fresh state without mutating a parent
and treat restored aliases as read-only. The helper compares the frozen snapshot
after every reset, write and read, and at completion. Budget for these copies,
two adjacent levels of states and all returned observations.

The study must establish that keys are complete. Check the recovered schedules,
full predictions, ties and decisions against an independent reference before
adopting reuse. For arrays, check shape and dtype or include them in the exact
byte encoding used by `verify`. A missing row, changed schedule or different
output raises an error. Keep all rows for scoring and retain independent draw
boundaries.

## Derive smoke coverage from the schedule

Generate the full ordered sequence of immutable execution signatures with the actual smoke seed. Supply an independent set of expected signatures so a missing case fails the check. The helper deduplicates coincident boundaries and stress checks. It never chooses the model inputs, error tolerances or pass criteria.

```python
from sendit_research import schedule_coverage

coverage = schedule_coverage(["short", "long", "short", "short"],
                             expected={"short", "long"}, extra=[2])
assert coverage.steps == (0, 1, 2, 3)
coverage.verify([0, 1, 2, 3])  # Supply recorded successful checks here.
```

Use the first and last occurrence of each signature to exercise initial capture and later reuse. When checking the output, reconstruct the schedule independently and pass the recorded step IDs to `verify`. An empty schedule, duplicate or invalid index, or missing check fails. An extra valid check is allowed.
