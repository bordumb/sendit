"""Full coordinator, private store, replay, export and teardown for staged directories."""

import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest

from sendit.adapters.cli.evidence import Journal, export
from sendit.application.commits import CommitStore
from sendit.application.operations import _collect_files_for_states
from sendit.application.state import JobStatus

RUNNER = """
import time
from pathlib import Path

def run_stage(ctx):
    ids = [str(i) for i in range(4)]
    if ctx["task"] == "score":
        directory = Path(ctx["inputs"]["train"]["weights"])
        raw = b"".join((directory / name).read_bytes() for name in ids)
        assert raw == b"".join(bytes([i]) * SIZE for i in range(4))
        return {"decision": int(raw[-1] == 3)}
    folder = Path("weights.json")
    folder.mkdir()
    if STAGE:
        ctx["declare_output"]("weights", ids)
    for i in range(4):
        with ctx["phase"]("evaluation"):
            time.sleep(DELAY)
            dest = folder / ids[i]
            dest.write_bytes(bytes([i]) * SIZE)
        if STAGE:
            ctx["stage_output"]("weights", ids[i], dest)
    if FAIL:
        raise RuntimeError("producer failed")
    return {"count": 4}
"""


def configure(project, staged, delay=0, size=64, fail=False):
    constants = f"STAGE, DELAY, SIZE, FAIL = {staged}, {delay}, {size}, {fail}\n"
    project.runner.write_text(constants + RUNNER)


def exported(bench, run):
    entries = _collect_files_for_states(bench, list(run.jobs.values()))
    client: Any = SimpleNamespace(
        connection=SimpleNamespace(files=bench.blobs),
        call=lambda *_args, **_kwargs: {"run": run.id, "files": entries},
    )
    folder, hashes = export(client, Journal(bench.project.root), run.id)
    assert json.loads((folder / "seed-1-score/record.json").read_text())["decision"] == 1
    raw = b"".join((folder / f"seed-1-train/weights.json/{i}").read_bytes() for i in range(4))
    return hashes, hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("shared", [False, True])
def test_same_exports_and_replay_for_serial_and_staged(bench, project, shared):
    b = bench(shared=shared)
    checks = []
    for staged in (True, False):
        configure(project, staged)
        run = b.finish(b.submit(seeds=(1,)))
        assert run.outcome == "done", b.describe()
        assert len(b.attempts(run.id)) == 2
        checks.append(exported(b, run))
    assert checks[0] == checks[1]


@pytest.mark.parametrize("fault", ["producer", "commit", "digest", "cancel"])
def test_staged_failure_leaves_no_commit_no_replay_no_extra_attempt(
    bench, project, monkeypatch, fault
):
    configure(project, True, fail=fault == "producer")
    b = bench(shared=False)
    run_id = b.submit(seeds=(1,))
    train = b.job(run_id, "seed-1-train")
    put = b.blobs.put_record
    verify = b.blobs.verify

    def fail_commit(name, data, **kwargs):
        if "commits/" in name:
            raise OSError("no space left on device")
        return put(name, data, **kwargs)

    def check(digest):
        if digest == hashlib.sha256(bytes(64)).hexdigest():
            if fault == "digest":
                return False
            if fault == "cancel":
                b.run(run_id).cancelled = "cancel while verifying"
        return verify(digest)

    if fault == "commit":
        monkeypatch.setattr(b.blobs, "put_record", fail_commit)
    monkeypatch.setattr(b.blobs, "verify", check)
    run = b.finish(run_id)
    assert run.outcome != "done", b.describe()
    assert b.job(run_id, "seed-1-score").status is JobStatus.CANCELLED
    assert len(b.attempts(run_id)) == 1
    assert CommitStore(b.blobs).load(train.job.id) is None
    assert _collect_files_for_states(b, list(run.jobs.values())) == []


def test_private_direct_store_uses_verified_directory_and_reports_bytes(bench, project):
    from fakes.s3 import FakeS3
    from test_bucket import store

    configure(project, True)
    bucket = FakeS3()
    try:
        b = bench(shared=False, blobs=store(bucket))
        run = b.finish(b.submit(seeds=(1,)))
        assert run.outcome == "done", b.describe()
        assert exported(b, run)
        transfers = b.job(run.id, "seed-1-train").result["transfers"]
        parts = [t for t in transfers if t["mode"] == "direct" and t["bytes"] == 64]
        assert len(parts) == 4
        assert all(t["seconds"] >= 0 for t in parts)
    finally:
        bucket.close()


def test_reuse_requires_every_committed_file(bench, project):
    configure(project, True)
    b = bench()
    run = b.finish(b.submit(seeds=(1,)))
    job_id = b.job(run.id, "seed-1-train").job.id
    commits = CommitStore(b.blobs)
    assert commits.reusable(job_id)
    b.blobs.delete_blob(hashlib.sha256(bytes(64)).hexdigest())
    assert commits.reusable(job_id) is None


@pytest.mark.parametrize("direct", [False, True])
def test_fresh_smoke_counts_only_matching_transfers_from_this_attempt(bench, project, direct):
    import sys

    from fakes.s3 import FakeS3
    from rig import ME
    from test_bucket import store

    from sendit.adapters.cli.resources import _coverage
    from sendit.application.compiler import Selection
    from sendit.application.planning import build_submission
    from sendit.application.views import run_detail
    from sendit.domain.study import Mode
    from sendit.domain.target import Target

    configure(project, True)
    bucket = FakeS3() if direct else None
    try:
        b = bench(shared=False, blobs=store(bucket) if bucket else None)
        for request in ("fresh", "warm"):
            sub = build_submission(
                project.document(),
                project.root,
                Target(backend="local"),
                Selection(mode=Mode.PRACTICE, seeds=(1,)),
                blobs=b.blobs,
                python=(sys.executable,),
                actor=ME,
                request_id=request,
                purpose="smoke",
            )
            run = b.finish(b.coordinator.submit(sub))
            assert run.outcome == "done", b.describe()
            entries = _collect_files_for_states(b, list(run.jobs.values()))
            client: Any = SimpleNamespace(
                connection=SimpleNamespace(files=b.blobs),
                call=lambda *_args, data={"run": run.id, "files": entries}, **_kwargs: data,
            )
            folder, hashes = export(client, Journal(project.root), run.id)
            status = run_detail(run, 0.0)
            assert all(not j["reused"] for j in status["job_list"])
            coverage = _coverage(status, folder, hashes)
            assert coverage["train"]["export_bytes"] >= 256
            if request == "fresh":
                assert all(stage["unmatched_bytes"] == 0 for stage in coverage.values())
            else:
                assert coverage["train"]["unmatched_bytes"] >= 256
    finally:
        if bucket:
            bucket.close()
