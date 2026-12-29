# 0008 · Reusable research library

This is a separate deliverable from [0007](0007_optimizations.md). Its users are experiment authors working on local exported predictions or inside their own research packages. Installation and execution must work independently of the coordinator.

## Scope

Ship a separately importable, dependency-light library alongside Sendit. Include strict paired comparisons by stable IDs, wins and regressions, conjunctive scoring with floors and first failures, frozen-model replay with mismatch and mutation detection, matched intervention effects and plotting. Include an executable example and tests with missing pairs, ties, changed state and reversals. Do not import this library in the scheduler or encode a memory policy, benchmark threshold or statistical claim in orchestration.

## Contract and acceptance

- Align pairs by unique nonempty identifiers. Reject missing, extra or duplicate observations. Preserve baseline ordering. Return gained, lost, unchanged and net counts on binary outcomes.
- Score all declared requirements for the same observation with inclusive floors. Reject invalid scores and inconsistent requirement sets. Record individual failures and the first failed requirement in declared order.
- Let a caller supply the frozen predictor, expected outputs, input sequence and model snapshot. Compare every prediction in order, reject length mismatches and detect changes to the frozen model. Keep per-stream state distinct from frozen parameters.
- For interventions, report matched differences per unit and their average, including subgroup summaries. Preserve sign and group membership. Avoid treating correlated branches as independent replicates.
- Render a portable labelled plot with a zero reference, readable signed values and escaped text. Demonstrate the complete workflow with synthetic data, including a regression. Document how to bundle the same library for remote execution. Run the example and tests without any numerical or plotting dependency.

## Implementation

The `sendit-research` package builds and installs separately. See the [usage and
bundling guide](../../research/README.md) and the [synthetic example](../../research/examples/paired_workflow.py).
Pair alignment and replay accept caller-defined values so experiment code can retain
its own history representation, thresholds, and aggregation.

The archived 00064 smoke run `r292-718758` exercised the API around the
study's existing CPU replay and scoring code. Across 48 batches the replay
matched 20,127,744 labels and 6,912 gates. The paired prefix and whole-world
counts and joint pass composition agreed with 288 world rows and 72 summary
rows. This check used the study's own numerical dependencies. The synthetic
example and package run with the standard library.

## Shared helpers from 0009

The package owns deterministic assembly, resource-bounded ordered work, exact parent-aware grouping with restoration, SF01 lossless array frames and cross-condition intersections of explicit per-unit outcomes. Existing standalone entry points resolve to the same source. The [library guide](../../research/README.md#share-work-without-changing-the-evidence) defines the contracts and limits.

Run `tests/unit/test_research_helpers.py` together with the original assembly and throughput example suites. Include mismatched IDs, different passing sets with equal margins, changed query books, reset boundaries, duplicate observations, standalone copies, invalid lengths, worker failure and serial parity. Keep launch, transport, timing, hardware and study-specific scientific logic outside this package.

### Schedule coverage

Derive zero-based first and last positions from an ordered iterable of execution signatures. Accept independent expected signatures and additional stress steps. Validate actual checks and report missing indices. Regression tests include changed ordering, singleton signatures, absent patterns, extras and invalid IDs. Callers define each execution signature and the numerical assertions.
