"""Keep the original order and avoid publishing incomplete assemblies."""

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from parallel_assembly import assemble  # noqa: E402


def build(item):
    if item == 3:
        time.sleep(0.08)
    if item < 0:
        raise ValueError("part failed")
    return item**2, os.getpid()


def test_order_and_processes(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2, raising=False)
    serial = assemble([3, 1, 2, 1], build, list, workers=1)
    assert all(pid == os.getpid() for _, pid in serial)
    parallel = assemble([3, 1, 2, 1], build, list)
    assert [x for x, _ in parallel] == [x for x, _ in serial] == [9, 1, 4, 1]
    assert all(pid != os.getpid() for _, pid in parallel)


@pytest.mark.parametrize("workers", [1, 2])
def test_failure_prevents_join(workers):
    with pytest.raises(ValueError, match="part failed"):
        assemble([3, -1, 2], build, lambda _: pytest.fail("partial assembly"), workers=workers)


@pytest.mark.parametrize("workers", [True, 0, 9, 1.5])
def test_bad_limit(workers):
    with pytest.raises(ValueError, match="workers"):
        assemble([1], build, list, workers=workers)


def test_empty_input():
    with pytest.raises(ValueError, match="input"):
        assemble([], build, list)


def test_single_available_cpu(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 1, raising=False)
    assert assemble([1, 2], build, list) == [(1, os.getpid()), (4, os.getpid())]
