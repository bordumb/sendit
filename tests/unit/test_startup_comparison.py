"""Synthetic dispatch, worker and registry evidence. All tests run offline."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import create_autospec

import pytest

from scripts.compare_startup import compare
from sendit.application.orders import OrderBuilder
from sendit.application.profiling import profile_run
from sendit.application.state import NodeInfo, RunState
from sendit.application.submission import EnvironmentBuild
from sendit.domain.jobs import BlobRef, JobKind
from sendit.domain.ledger import Entry, EntryType
from sendit.domain.study import Environment
from sendit.domain.target import Target
from sendit.ports.secrets import SealedDataPort
from sendit.ports.storage import BlobStorePort

BASE = "runpod/pytorch@sha256:" + "a" * 64
IMAGE = "example/venv@sha256:" + "b" * 64
LOCK = "d" * 64


def test_runpod_shared_venv_key_requires_an_immutable_runtime():
    blobs = create_autospec(BlobStorePort, instance=True)
    blobs.download_link.return_value = None
    builder = OrderBuilder(blobs, create_autospec(SealedDataPort, instance=True))

    def setup(image=BASE, *, baked=None, version="3.12", key=LOCK, backend="runpod", local=False):
        run = SimpleNamespace(
            document=SimpleNamespace(
                environment=Environment(image=image, python=version, baked_image=baked)
            ),
            target=Target.parse({"backend": backend, "cache": {"volume_id": "vol"}}),
            submission=SimpleNamespace(
                environment=EnvironmentBuild(
                    key=key,
                    command=("uv",),
                    archive=BlobRef(sha256=LOCK, size=3),
                    python=".venv/bin/python",
                    lock_sha256=LOCK,
                )
            ),
        )
        return builder.setup(cast(RunState, run), local=local)

    original = setup()
    assert original.cache_dir and original.key == setup().key != LOCK
    assert original.key != setup(image=IMAGE).key
    assert original.key != setup(baked=IMAGE).key
    assert original.key != setup(version="3.13").key
    assert original.key != setup(key="f" * 64).key
    for unpinned in (None, "runpod/pytorch:latest", "runpod/pytorch@sha256:bad"):
        assert setup(unpinned).cache_dir is None
    assert setup(local=True).cache_dir is None
    assert setup(backend="other").key == LOCK and setup(backend="other").cache_dir


def test_startup_uses_first_dispatch_and_worker_offsets_without_summing_warmup():
    node = NodeInfo(
        "n",
        10,
        3.6,
        boot_seconds=2,
        prepare_seconds=4,
        released_at=40,
        runtime=dict(source="cached", lock_sha256=LOCK, python="3.12", setup_seconds=3),
    )
    run = SimpleNamespace(
        id="r",
        submitted_at=0,
        finished_at=40,
        outcome="done",
        nodes={"n": node},
        document=SimpleNamespace(
            environment=Environment(image=BASE), study=SimpleNamespace(name="s")
        ),
        submission=SimpleNamespace(environment=SimpleNamespace(lock_sha256=LOCK)),
        jobs={"j": SimpleNamespace(job=SimpleNamespace(kind=JobKind.EXPERIMENT, stage="train"))},
        target=Target.parse({"backend": "runpod", "cache": {"volume_id": "v"}}),
        spent=lambda _: 0,
    )
    spans = [
        dict(rank=0, id=1, name="warmup", start=1, end=4),
        dict(rank=1, id=1, name="warmup", start=2, end=6),
        dict(rank=0, id=2, name="training", start=5, end=9),
    ]
    usage = dict(seconds=10, telemetry=dict(version=1, spans=spans))
    events = [
        SimpleNamespace(
            type=EntryType.ATTEMPT_STARTED, time=18, data=dict(job_id="j", places=[{"node": "n"}])
        ),
        SimpleNamespace(type=EntryType.JOB_DONE, time=29, data=dict(job_id="j", usage=usage)),
    ]

    def startup(**kwargs):
        return profile_run(cast(RunState, run), cast(list[Entry], events), 40, **kwargs)["startup"][
            0
        ]

    row = startup()
    assert row["verified_hit"] and row["setup_seconds"] == 3 and row["seconds"] == 6
    assert row["request_to_dispatch_seconds"] == 8 and row["dispatch_to_training_seconds"] == 5
    assert row["warmup_seconds"] == 4 and row["first_training_seconds"] == 13
    assert row["clock_gap_seconds"] == 1
    assert "first_training_seconds" not in startup(hidden=True)
    node.runtime["python"] = "3.10"
    assert not startup()["verified_hit"]
    events[:0] = [
        SimpleNamespace(
            type=EntryType.ATTEMPT_STARTED, time=16, data=dict(job_id="j", places=[{"node": "n"}])
        ),
        SimpleNamespace(type=EntryType.ATTEMPT_FAILED, time=17, data=dict(job_id="j")),
    ]
    assert "first_training_seconds" not in startup()


def lease(run, seconds, source="installed", *, volume=False, baked=False):
    machine = dict(
        backend="runpod",
        base=BASE,
        platform="linux/amd64",
        gpu="A100",
        gpus=1,
        build_identity="build",
        python="3.12",
        lock=LOCK,
        volume=volume,
        baked=baked,
        source=source,
        runtime=dict(source=source, python="3.12", lock_sha256=LOCK),
        chosen_digest=IMAGE if baked else None,
        registry_verified=True if baked else None,
        verified_hit=source in ("cached", "baked"),
        seconds=seconds - 5,
        setup_seconds=1,
        dispatch_to_training_seconds=5,
        first_training_seconds=seconds,
    )
    return dict(run=run, study="example", startup=[machine])


def test_first_fill_is_one_lease_and_steady_mean_includes_misses():
    data = {
        "runs": [
            lease("fresh", 60),
            lease("fill", 110, volume=True),
            lease("hit", 10, "cached", volume=True),
            lease("miss", 70, volume=True),
            lease("image", 20, "baked", baked=True),
            lease("fallback", 80, baked=True),
        ]
    }
    volume, image = compare(data, 0, 10, 4, fill_runs=["fill"])["groups"]
    estimate = volume["through_first_training"]
    assert estimate["seconds"] == {"cold": [60], "fill": [110], "miss": [70], "hit": [10]}
    assert estimate["fresh_seconds"] == estimate["reuse_seconds"] == 240
    assert estimate["break_even_uses"] == 4 and volume["decision"] == "fresh"
    estimate = image["through_first_training"]
    assert estimate["reuse_seconds"] == 210 and estimate["percent_saved"] == 12.5
    assert image["decision"] == "reuse"
    assert compare(data, 0, 10, 5, fill_runs=["fill"])["groups"][0]["decision"] == "reuse"
    assert compare(data, 0, 10, 5)["groups"][0]["decision"] == "insufficient evidence"
    with pytest.raises(ValueError, match="fill run"):
        compare(data, 0, 10, 5, fill_runs=["hit"])
    with pytest.raises(ValueError, match="fill run"):
        compare(data, 0, 10, 5, fill_runs=["missing"])


def test_missing_training_or_incompatible_runtime_cannot_recommend_reuse():
    baseline = lease("fresh", 60)
    hit = lease("hit", 10, "cached", volume=True)
    profile = {"runs": [baseline, hit]}
    assert compare(profile, 0, 0, 2, warm_volume=True)["groups"][0]["decision"] == "reuse"
    hit["startup"][0].pop("first_training_seconds")
    assert (
        compare(profile, 0, 0, 2, warm_volume=True)["groups"][0]["decision"]
        == "insufficient evidence"
    )
    hit["startup"][0]["runtime"]["python"] = "3.13"
    image = lease("baked", 20, "baked", baked=True)
    image["startup"][0]["registry_verified"] = False
    profile["runs"].append(image)
    result = compare(profile, 0, 0, 2, warm_volume=True)
    assert result["unmatched"] == 2 and result["groups"][0]["decision"] == "insufficient evidence"


def test_volume_from_another_region_or_another_mount_cannot_repay_a_fill():
    fresh = lease("fresh", 60)
    fill = lease("fill", 120, volume=True)
    hit = lease("hit", 10, "cached", volume=True)
    data = {"runs": [fresh, fill, hit]}
    fill["startup"][0]["volume_key"] = "a"
    hit["startup"][0]["volume_key"] = "b"
    separate = compare(data, 0, 0, 10, fill_runs=["fill"])["groups"]
    assert len(separate) == 2 and all(g["decision"] == "insufficient evidence" for g in separate)
    hit["startup"][0].update(volume_key="a", region="other")
    assert len(compare(data, 0, 0, 10, fill_runs=["fill"])["groups"]) == 2


@pytest.mark.parametrize("path", ["volume", "baked"])
def test_fast_fallback_without_a_verified_hit_is_insufficient(path):
    baseline = lease("fresh", 60)
    fallback = lease("miss", 10, **{path: True})
    data = {"runs": [baseline, fallback]}
    group = compare(data, 0, 0, 10, warm_volume=True)["groups"][0]
    assert group["seconds"]["miss"] == [5]
    assert group["through_first_training"] is None
    assert group["decision"] == "insufficient evidence"
