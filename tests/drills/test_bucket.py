"""Whole studies whose files travel through an S3 bucket by link, never over SSH."""

import time

import pytest
from fakes.s3 import KEYS, FakeS3
from test_crashes import saved, slow, starts  # noqa: F401

from sendit.adapters.storage.s3 import S3BlobStore


@pytest.fixture
def bucket():
    fake = FakeS3()
    yield fake
    fake.close()


def store(bucket):
    return S3BlobStore("s3://runs/me", lambda: KEYS, endpoint=bucket.url, patience=0.01)


def test_a_study_runs_with_every_file_in_a_bucket(bucket, bench):
    def relay(*_):
        raise AssertionError("a file went through the coordinator")

    b = bench(blobs=store(bucket), shared=False, relay=(relay, relay))
    run = b.finish(b.submit())
    assert run.outcome == "done", b.describe()


def test_a_checkpoint_upload_survives_a_network_cut(bucket, bench, slow):  # noqa: F811
    b = bench(blobs=store(bucket), shared=False)
    run_id = b.submit()
    b.until(lambda: starts(slow, 1) and starts(slow, 2))
    bucket.offline = True
    time.sleep(2.5)
    assert not saved(b, run_id)
    bucket.offline = False
    b.until(lambda: saved(b, run_id))
    run = b.finish(run_id)
    assert run.outcome == "done" and starts(slow, 1) == ["0"]


def test_a_file_the_bucket_cannot_take_fails_with_advice(bucket, bench, monkeypatch):
    monkeypatch.setattr(S3BlobStore, "largest_file", 5)
    b = bench(blobs=store(bucket), shared=False)
    run = b.finish(b.submit())
    assert run.outcome == "failed"
    assert "in smaller pieces" in str(b.describe())
