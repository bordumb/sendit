# Resume after a released smoke

Use this when a pipeline stopped after recording smoke release and before submitting main. A local verifier error or interruption can qualify. A rejected gate, a failed job, an unreleased worker or an attempted main cannot. Older receipts without a `smoke_binding` lack the plan identity required for recovery.

## Check the failure first

From inside the study, open the original `exports/workflows/<workflow>/receipt.json`. Look for a successful practice, a successful smoke completion and release, then read `verify.log`. To test a correction without starting any jobs, use the exact smoke run ID from that receipt.

```bash
uv run sendit pipeline --verify-run "$SMOKE_RUN" --config pipeline.toml
```

This produces a separate receipt. Keep the original path for recovery. No prior approval, gate result, verifier output or local export will be reused.

## Continue the pipeline

Supply the original target, cache setting and an explicitly trusted local configuration with a `verify` command. For a paid target get approval for the combined budget before continuing. This example assumes a configured `smoke_gate` and a reviewed change to the local verifier.

```bash
uv run sendit pipeline --resume-smoke "$ORIGINAL_RECEIPT" \
    --target runpod --config pipeline.toml --max-usd "$APPROVED_TOTAL" \
    --allow-verifier-change
```

Omit `--allow-verifier-change` when the verifier is unchanged. If there is no configured gate, approve the smoke interactively or supply `--approve-smoke` after review. The normal main spending prompt and noninteractive budget rules apply.

- **Verifier corrections.** The opt-in covers the verify command, executable, explicit file arguments and version. It records both identities. Keep verification code separate from shipped code and other hooks. Changing a shared script also changes those identities and requires a new pipeline. As with ordinary checks, explicitly name relevant files or bump the version for changes to imported helpers. Sendit does not discover arbitrary transitive dependencies.
- **Eligibility.** Practice and smoke must still be the latest two runs for this study, with no active run or reusable main work. Every smoke job must have finished on its first attempt without reuse or checkpoint recovery. All machines must have recorded release and consistent runtime evidence. A verified dependency cache hit is compatible with a fresh job.
- **Identity.** The coordinator's smoke request ID binds the original workflow, practice, scientific plans, resolved environments, target, checks and allocations. Recovery recompiles all plans and checks coordinator status. It exports fresh copies into a new workflow and compares any completed original manifest. The original receipt stays intact. The new one links its path and SHA-256, records smoke spending, and stores the fresh sizing and gate results.
- **Cost.** The smaller of the original and current combined limits applies. The original smoke reservation stays charged against that limit, even when actual spending was lower. Recovery checks the recorded spend against the coordinator and rejects overspending. It checks current prices, runs verification and any reduced-smoke resource gate again, replans main and rechecks after paid consent.
- **Concurrency.** A lock excludes an active original workflow or simultaneous recovery in the same directory. The original and recovered pipelines use the same coordinator request ID for main, including if a submission reply was lost. After a successful submission, inspect `sendit status` or use `--verify-run` for a completed run. Never edit a receipt to retry.

If recovery refuses, inspect the new receipt and the coordinator history before deciding whether to start a fresh pipeline.
