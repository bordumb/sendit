"""Optional PyTorch study checks. Sendit itself has no torch dependency."""

import importlib
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
gpu = importlib.import_module("examples.throughput.gpu")


@pytest.mark.parametrize(
    "switches",
    [{"buffer": 7}, {"batched": True}, {"capture": True}, {"batched": True, "buffer": 7}],
)
def test_exact_cpu_parity_preserves_rng_logging_and_checkpoints(switches):
    before = torch.random.get_rng_state()
    reference = gpu.run(steps=17)
    logs, checkpoints = [], []
    candidate = gpu.run(
        steps=17,
        **switches,
        log=lambda step, value: logs.append((step, value)),
        checkpoint=lambda step, state: checkpoints.append((step, state)),
    )
    gpu.verify(reference, candidate)
    assert torch.equal(before, torch.random.get_rng_state())
    assert logs == list(enumerate(reference.trace[:, 0].tolist(), start=1))
    assert [step for step, _ in checkpoints] == [8, 16]
    for step, state in checkpoints:
        assert torch.equal(state, reference.trace[step - 1, 1 + gpu.WIDTH :])
    timing = candidate.timing
    assert timing["wall_s"] >= timing["training_wall_s"]
    assert timing["warmup_16_wall_s"] > 0 and timing["warmup_64_wall_s"] > 0
    assert not timing["captured"]
    if switches.get("capture"):
        assert "CUDA" in timing["fallback"]


def test_warmup_resets_model_and_optimizer_with_independent_autograd_gradient():
    result = gpu.run(steps=4, seed=19)
    source = torch.Generator().manual_seed(19)
    data = torch.randn(16, 5, generator=source, dtype=torch.float64)
    weights = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    loss = ((weights * data[:, :-1]).sum(dim=1) - data[:, -1]).square().mean()
    loss.backward()
    row = result.trace[0]
    assert row[0] == loss.item()
    assert torch.equal(weights.grad, row[1:5])
    assert torch.equal(row[1:5], row[9:13])
    assert torch.equal(-0.01 * weights.grad, row[5:9])


def test_evaluation_masks_ties_and_alignment():
    x = torch.ones(3, 3, 4)
    x[2, 1, 0] = 9
    mask = torch.tensor([[False, True, True], [True, True, True], [True, True, False]])
    order = torch.tensor([2, 0, 1])
    scores, winners = gpu.evaluate(torch.ones(4), x, mask, order, True)
    assert scores[2, 1] == 12 and winners.tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="exactly once"):
        gpu.evaluate(torch.ones(4), x, mask, torch.tensor([0, 1, 1]), True)
    mask[2] = False
    with pytest.raises(ValueError, match="eligible answer"):
        gpu.evaluate(torch.ones(4), x, mask, order, True)


def test_verifier_rejects_missing_corrupt_or_misaligned_evidence():
    reference = gpu.run()
    altered = reference.trace.clone()
    altered[1, 6] += 0.01
    for candidate in [
        gpu.run(seed=8),
        replace(reference, trace=altered),
        replace(reference, scores=reference.scores[:-1]),
        replace(reference, scores=reference.scores * float("nan")),
        replace(reference, winners=reference.winners + 1),
    ]:
        with pytest.raises(ValueError):
            gpu.verify(reference, candidate)


def test_buffer_stops_publication_before_invalid_step_or_cancellation(monkeypatch):
    logs = []
    calls = iter([False, False, True])

    def log(step, value):
        logs.append(step)

    with pytest.raises(InterruptedError, match="step 3"):
        gpu.run(buffer=8, log=log, cancelled=lambda: next(calls))
    assert logs == [1, 2]
    original = gpu._step
    calls = iter(range(-5, 40))

    def invalid(*args):
        row = original(*args)
        if next(calls) == 3:
            row[0] = float("inf")
        return row

    monkeypatch.setattr(gpu, "_step", invalid)
    logs.clear()
    with pytest.raises(ValueError, match="step 3"):
        gpu.run(buffer=8, log=log)
    assert logs == [1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_cuda_capture_is_exact_and_preserves_device_rng():
    state = torch.cuda.get_rng_state()
    reference = gpu.run(device="cuda")
    captured = gpu.run(device="cuda", capture=True, buffer=8, batched=True)
    gpu.verify(reference, captured)
    assert captured.timing["captured"] and captured.timing["training_device_s"] > 0
    assert torch.equal(torch.cuda.get_rng_state(), state)


def test_usable_as_instrumented_hook(tmp_path, monkeypatch):
    import json
    import time

    from sendit.timing import phase

    path = tmp_path / "timing.jsonl"
    monkeypatch.setenv("SENDIT_PHASE_FILE", str(path))
    monkeypatch.setenv("SENDIT_PHASE_ZERO", str(time.monotonic()))
    result = gpu.run(steps=8, phase=phase)
    gpu.verify(gpu.run(steps=8), result)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["name"] for row in records] == ["warmup"] * 3 + ["training", "evaluation"]
    assert [row["items"] for row in records] == [8, 16, 64, 8, 24]
    assert all(row["ok"] for row in records)
