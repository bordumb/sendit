"""Opt-in PyTorch study fixture. Run with --compare to check each switch against eager."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import statistics
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

WIDTH = 4
SCALES = (16, 64)


@dataclass
class Result:
    """Evidence is retained locally, separate from the numeric benchmark summary."""

    inputs: str
    trace: torch.Tensor
    scores: torch.Tensor
    winners: torch.Tensor
    timing: dict[str, Any]


@contextmanager
def _time(timing, phase, cuda):
    if cuda:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    began = time.perf_counter()
    try:
        yield
    finally:
        if cuda:
            end.record()
            end.synchronize()
            timing[phase + "_device_s"] = start.elapsed_time(end) / 1000
        timing[phase + "_wall_s"] = time.perf_counter() - began


def _step(batch, weights, velocity):
    # Explicit gradient of mean squared error, then momentum SGD. No RNG in a graph.
    x, y = batch[:, :-1], batch[:, -1]
    error = (x * weights).sum(dim=1) - y
    gradient = 2 * (error[:, None] * x).mean(dim=0)
    velocity.mul_(0.9).add_(gradient)
    weights.add_(velocity, alpha=-0.01)
    return torch.cat((error.square().mean().reshape(1), gradient, weights, velocity))


def _capture(batch, weights, velocity):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        static = batch.clone()
        for _ in range(3):
            _step(static, weights, velocity)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            row = _step(static, weights, velocity)
    torch.cuda.current_stream().wait_stream(stream)

    def replay(inputs):
        static.copy_(inputs)
        graph.replay()
        return row

    return replay


def evaluate(weights, examples, mask, order, batched):
    """Restore original example order and ignore masked answers, with first-index ties."""
    if sorted(order.tolist()) != list(range(len(examples))):
        raise ValueError("evaluation order must cover each example exactly once")
    if mask.shape != examples.shape[:-1] or not mask.any(dim=-1).all().item():
        raise ValueError("each example must have at least one eligible answer")
    if batched:
        indices = order.to(weights.device)
        scores = (examples[indices] * weights).sum(dim=-1)[indices.argsort()]
    else:
        scores = torch.stack([(example * weights).sum(dim=-1) for example in examples])
    if not torch.isfinite(scores).all().item():
        raise ValueError("nonfinite evaluation")
    return scores, scores.masked_fill(~mask, -torch.inf).argmax(dim=-1)


def run(
    *,
    seed: int = 7,
    steps: int = 32,
    device: str = "cpu",
    buffer: int = 1,
    batched: bool = False,
    capture: bool = False,
    log: Callable[[int, float], None] | None = None,
    checkpoint: Callable[[int, torch.Tensor], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    phase: Callable | None = None,
) -> Result:
    """Execute a bounded two-scale fixture and return full evidence for parity testing."""
    if not 2 <= steps <= 4096 or not 1 <= buffer <= 64 or device not in ("cpu", "cuda"):
        raise ValueError("use 2..4096 steps, buffer 1..64 and device cpu or cuda")

    def interval(name, items):
        return phase(name, items=items) if phase else nullcontext()

    started = time.perf_counter()
    cuda = device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, use --device cpu")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    timing: dict[str, Any] = {
        "device": device,
        "buffer": buffer,
        "batched": batched,
        "capture_requested": capture,
        "captured": capture and cuda,
        "fallback": "CUDA required for graphs" if capture and not cuda else None,
    }
    # Generate all exogenous randomness on a private stream, before any warm-up.
    with interval("warmup", steps), _time(timing, "inputs", cuda):
        generator = torch.Generator().manual_seed(seed)
        digest = hashlib.sha256()

        def draw(*shape):
            values = torch.randn(*shape, generator=generator, dtype=torch.float64)
            digest.update(bytes(values.view(torch.uint8).flatten().tolist()))
            return values.to(device)

        batches = [draw(SCALES[i % 2], WIDTH + 1) for i in range(steps)]
        examples = draw(24, 3, WIDTH)
        mask = draw(24, 3) > 0
        mask[:, 0] = True
        order = torch.randperm(len(examples), generator=generator)
        digest.update(bytes(order.view(torch.uint8).tolist()))
        weights = torch.zeros(WIDTH, dtype=torch.float64, device=device)
        velocity = torch.zeros_like(weights)

    graphs = {}
    for index, scale in enumerate(SCALES):
        with interval("warmup", scale), _time(timing, f"warmup_{scale}", cuda):
            if capture and cuda:
                graphs[scale] = _capture(batches[index], weights, velocity)
            else:
                for _ in range(3):
                    _step(batches[index], weights, velocity)
            # Capture and dry updates must not affect a single training step.
            weights.zero_()
            velocity.zero_()

    trace = torch.empty((steps, 1 + WIDTH * 3), dtype=weights.dtype)
    pending = torch.empty_like(trace[:buffer], device=device)
    flushed = 0

    def flush(stop):
        nonlocal flushed
        trace[flushed:stop].copy_(pending[: stop - flushed])
        for i in range(flushed, stop):
            if not torch.isfinite(trace[i]).all().item():
                raise ValueError(f"nonfinite training step {i + 1}")
            if log:
                log(i + 1, trace[i, 0].item())
        flushed = stop

    scale_samples = {scale: [] for scale in SCALES}
    with interval("training", steps), _time(timing, "training", cuda):
        for step, batch in enumerate(batches, 1):
            if cancelled and cancelled():
                flush(step - 1)
                raise InterruptedError("cancelled before step " + str(step))
            scale = len(batch)
            if cuda:
                begin, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                begin.record()
            else:
                since = time.perf_counter()
            row = graphs[scale](batch) if graphs else _step(batch, weights, velocity)
            pending[step - flushed - 1].copy_(row)
            if cuda:
                end.record()
                scale_samples[scale].append((begin, end))
            else:
                scale_samples[scale].append(time.perf_counter() - since)
            due = checkpoint and step % 8 == 0
            if step - flushed == buffer or step == steps or due:
                flush(step)
            if due and checkpoint:
                checkpoint(step, trace[step - 1, 1 + WIDTH :].clone())
    # Read device events only after completing the full training interval.
    for scale, samples in scale_samples.items():
        if cuda:
            samples = [begin.elapsed_time(end) / 1000 for begin, end in samples]
        timing[f"scale_{scale}_step_median_s"] = statistics.median(samples)
    with interval("evaluation", len(examples)), _time(timing, "evaluation", cuda):
        scores, winners = evaluate(weights, examples, mask, order, batched)
        scores, winners = scores.cpu(), winners.cpu()
    timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if cuda else None
    timing["wall_s"] = time.perf_counter() - started
    timing["evidence_bytes"] = sum(t.nbytes for t in (trace, scores, winners))
    timing["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    return Result(digest.hexdigest(), trace, scores, winners, timing)


def verify(reference: Result, candidate: Result) -> None:
    """Require exact equivalence of inputs, per-step states, raw scores and decisions."""
    if candidate.inputs != reference.inputs:
        raise ValueError("input stream changed")
    for key in ("trace", "scores", "winners"):
        left, right = getattr(reference, key), getattr(candidate, key)
        if (
            not torch.isfinite(right).all()
            or left.dtype != right.dtype
            or not torch.equal(left, right)
        ):
            raise ValueError(f"invalid or unequal {key}")


def main():
    """Report all paired samples and include warm-up in the total."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    variants = {"eager": {}}
    if args.compare:
        variants.update(buffered={"buffer": 8}, batched={"batched": True})
        if args.device == "cuda":
            variants["captured"] = {"capture": True}
        variants["combined"] = {"buffer": 8, "batched": True, "capture": args.device == "cuda"}
    samples = {key: [] for key in variants}
    for trial in range(3):
        order = list(variants) if trial % 2 == 0 else list(reversed(variants))
        results = {
            key: run(seed=args.seed, steps=args.steps, device=args.device, **variants[key])
            for key in order
        }
        for key, result in results.items():
            verify(results["eager"], result)
            samples[key].append(result.timing)
    output = {}
    for key, rows in samples.items():
        times = [row["wall_s"] for row in rows]
        output[key] = dict(
            samples=rows, median=statistics.median(times), range=[min(times), max(times)]
        )
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                python=platform.python_version(),
                machine=platform.machine(),
                accelerator=torch.cuda.get_device_name() if args.device == "cuda" else None,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                provider="local",
                options=vars(args),
                inputs=results["eager"].inputs,
                threads=torch.get_num_threads(),
                results=output,
                failures=0,
                exact_parity=True,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
