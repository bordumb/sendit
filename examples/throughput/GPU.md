# Profile a small PyTorch study

[The example](gpu.py) is an optional, standalone, two-scale momentum SGD loop. It trains on synthetic 16- and 64-row batches and scores three masked choices per example. Use a Python environment with PyTorch already installed. No Sendit installation, dataset, provider or GPU is needed for the CPU comparison.

```bash
OMP_NUM_THREADS=1 python3 examples/throughput/gpu.py --device cpu --compare --steps 128 --seed 7
```

On an available CUDA device, use `--device cuda --compare` to include separate graph capture and combined rows. Omit `--compare` for eager execution alone. The Python function also accepts independent switches, for example `run(buffer=8, batched=True, capture=False)`.

## What to check

- The reference reads a trace row every step. Buffering drains at most 64 rows in order and always drains before a checkpoint or cancellation. A nonfinite row stops publication at that step. Computation can run ahead within a buffer. Use `buffer=1` when a callback or stopping decision must affect the very next update.
- Batched evaluation checks an explicit permutation, restores original order, preserves masks and chooses the first eligible answer in a tie. The verifier checks input digest, all losses and gradients, weights, momentum, raw scores and winners with exact equality.
- Each scale warms up separately. The CUDA path captures one graph per scale into stable buffers, with new inputs copied before replay. It resets weights and momentum after warm-up and capture. Randomness comes from a private seeded CPU generator before graph execution. CPU execution with `capture=True` records the eager fallback. A CUDA capture error aborts the comparison. Disable capture to return to eager execution.
- The timer covers input generation, warm-up, model work, evaluation and host reads. CUDA event durations cover each scale and phase, synchronized at boundaries. The model's wall time excludes interpreter startup and the separate parity check. Per-step medians exclude trace drains. Process RSS is a high-water mark across the invocation. CUDA memory reports peak tensor allocation. Recheck actual memory and safe packing with a representative smoke before changing a study.
- To include the warm-up, training and evaluation intervals in a job receipt, call `run(phase=ctx["phase"])`. A trusted hook can pass `sendit.timing.phase` instead. The callback receives labels and item counts only. Keep the trace and decisions in the study's own evidence.

## CPU observations

[Raw samples](gpu-cpu.json) were recorded on an Apple M1 Max with one PyTorch thread, Python 3.12.11 and PyTorch 2.10.0. The repository base was `86adcce`. The record pins the example source and input digests. The process ran directly on the host without a lock, image, agent, cache configuration or lease. Three trials alternated forward, reverse, forward in the same process. Each trial used the same seed and 128 steps. The first eager sample includes initial library work.

| Switch | Wall time samples (ms) | Median (ms) |
|---|---|---|
| Eager | 19.336, 13.596, 13.899 | 13.899 |
| Buffer eight steps | 13.067, 14.186, 11.156 | 13.067 |
| Batched evaluation | 14.152, 15.550, 11.613 | 14.152 |
| Both | 13.712, 12.489, 11.917 | 12.489 |

All twelve runs restored the same 14,080 bytes of tensor evidence by exact value and dtype. Failures and rental cost were zero. The time ranges overlap, and batched evaluation alone had a higher median. This small CPU fixture leaves GPU performance and end-to-end benefit open. CUDA capture was unavailable on this host. The [tests](../../tests/unit/test_throughput_gpu.py) exercise CPU parity and failure paths and run the CUDA comparison where supported.
