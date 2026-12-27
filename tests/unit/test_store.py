"""Spec 0001 section 4.2: saving results survives crashes and never loses the source."""

import pytest

from sendit.adapters.storage.local import CorruptBlobError, LocalBlobStore
from sendit.application.commits import CommitOutcome, CommitStore, MissingBlobError
from sendit.domain.jobs import BlobRef, Commit

JOB = "a" * 64


def commit_for(store, payload=b"{}", **outputs):
    return Commit(
        job_id=JOB,
        job_key="seed-1-train",
        attempt=1,
        record=store.put_bytes(payload),
        outputs=outputs,
    )


@pytest.fixture
def blobs(tmp_path):
    return LocalBlobStore(tmp_path / "store")


def test_crash_between_files_and_commit_can_be_repeated(blobs, tmp_path):
    weights = tmp_path / "weights"
    weights.write_bytes(b"w")
    blobs.put_file(weights)  # The process died here last time.
    commits = CommitStore(blobs)
    assert commits.save(commit_for(blobs, weights=blobs.put_file(weights))) is CommitOutcome.SAVED
    assert commits.reusable(JOB) is not None


def test_first_commit_wins_and_a_different_one_is_flagged(blobs):
    commits = CommitStore(blobs)
    first = commit_for(blobs, b'{"x":1}')
    assert commits.save(first) is CommitOutcome.SAVED
    assert commits.save(first) is CommitOutcome.SAME
    assert commits.save(commit_for(blobs, b'{"x":2}')) is CommitOutcome.DIFFERENT
    assert commits.load(JOB) == first


def test_a_commit_needs_all_of_its_files(blobs):
    missing = BlobRef(sha256="b" * 64, size=1)
    with pytest.raises(MissingBlobError):
        CommitStore(blobs).save(commit_for(blobs, weights=missing))
    assert CommitStore(blobs).load(JOB) is None


def test_a_result_with_a_deleted_file_is_not_reused(blobs):
    commits = CommitStore(blobs)
    ref = blobs.put_bytes(b"weights")
    commits.save(commit_for(blobs, weights=ref))
    blobs.delete_blob(ref.sha256)
    assert commits.reusable(JOB) is None
    assert commits.load(JOB) is not None


def test_a_damaged_blob_is_noticed_and_repaired(blobs, tmp_path):
    ref = blobs.put_bytes(b"good")
    path = blobs.blob_path(ref.sha256)
    path.chmod(0o644)
    path.write_bytes(b"evil")
    assert not blobs.verify(ref.sha256)
    with pytest.raises(CorruptBlobError):
        blobs.read(ref.sha256)
    blobs.put_bytes(b"good")
    assert blobs.read(ref.sha256) == b"good"


def test_wrong_hash_is_never_published(blobs, tmp_path):
    source = tmp_path / "f"
    source.write_bytes(b"data")
    with pytest.raises(CorruptBlobError):
        blobs.put_file(source, expected="0" * 64)
    assert not blobs.has("0" * 64)
    assert source.read_bytes() == b"data"


def test_practice_results_live_apart(blobs):
    CommitStore(blobs, space="practice").save(commit_for(blobs))
    assert CommitStore(blobs).load(JOB) is None
