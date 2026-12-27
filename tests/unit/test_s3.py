"""Spec 0001 section 4.2 on an S3-compatible bucket, and AWS's published signing examples."""

import hashlib
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta

import pytest
from fakes.s3 import KEYS, FakeS3

from sendit.adapters.aws.signing import EMPTY, Keys, presign, sign
from sendit.adapters.storage.local import CorruptBlobError
from sendit.adapters.storage.s3 import S3BlobStore, StoreError
from sendit.application.commits import CommitOutcome, CommitStore
from sendit.domain.jobs import Commit

# From "Signature Calculations for the Authorization Header" in the Amazon S3 API reference.
EXAMPLE = Keys("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
WHEN = datetime(2013, 5, 24, tzinfo=UTC)
HOST = "https://examplebucket.s3.amazonaws.com"


def signature(method, url, headers, payload):
    signed = sign(
        method, url, headers, payload, EXAMPLE, region="us-east-1", service="s3", now=WHEN
    )
    return signed["authorization"].rpartition("=")[2]


def test_header_signatures_match_the_published_examples():
    get = signature("GET", f"{HOST}/test.txt", {"range": "bytes=0-9"}, EMPTY)
    assert get == "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    put = signature(
        "PUT",
        f"{HOST}/test%24file.text",
        {"date": "Fri, 24 May 2013 00:00:00 GMT", "x-amz-storage-class": "REDUCED_REDUNDANCY"},
        hashlib.sha256(b"Welcome to Amazon S3.").hexdigest(),
    )
    assert put == "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"
    listing = signature("GET", f"{HOST}/?max-keys=2&prefix=J", {}, EMPTY)
    assert listing == "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"


def test_a_link_signature_matches_the_published_example():
    link = presign("GET", f"{HOST}/test.txt", EXAMPLE, region="us-east-1", seconds=86400, now=WHEN)
    assert link.endswith("aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404")


@pytest.fixture
def bucket():
    fake = FakeS3()
    yield fake
    fake.close()


@pytest.fixture
def blobs(bucket):
    return connect(bucket)


def connect(bucket):
    return S3BlobStore("s3://runs/team a", lambda: KEYS, endpoint=bucket.url, patience=0.01)


def test_files_and_records_round_trip(blobs, bucket, tmp_path):
    source = tmp_path / "f"
    source.write_bytes(b"weights" * 1000)
    ref = blobs.put_file(source)
    assert blobs.has(ref.sha256) and connect(bucket).verify(ref.sha256)
    blobs.fetch(ref.sha256, tmp_path / "copy")
    assert (tmp_path / "copy").read_bytes() == source.read_bytes()
    names = [f"main/commits/{n}.json" for n in range(8)]
    for name in names:
        assert blobs.put_record(name, b"{}", only_if_absent=True)
    assert not blobs.put_record(names[0], b"other", only_if_absent=True)
    assert blobs.get_record(names[0]) == b"{}" and blobs.get_record("nothing") is None
    assert list(blobs.list_records("main/")) == names
    blobs.delete_blob(ref.sha256)
    assert not blobs.has(ref.sha256)


def test_busy_answers_are_tried_again(blobs, bucket):
    bucket.fail_next = [503, 500]
    assert blobs.has(blobs.put_bytes(b"x").sha256)
    bucket.offline = True
    with pytest.raises(StoreError, match="SlowDown"):
        blobs.get_record("a")


@pytest.mark.parametrize("keeps_checksums", [True, False])
def test_damage_is_noticed_even_without_stored_checksums(keeps_checksums, tmp_path):
    fake = FakeS3(checksums=keeps_checksums)
    blobs = connect(fake)
    ref = blobs.put_bytes(b"good")
    assert blobs.verify(ref.sha256)
    name = next(iter(fake.objects))
    fake.objects[name] = (b"evil", None)
    assert not blobs.verify(ref.sha256)
    with pytest.raises(CorruptBlobError):
        blobs.fetch(ref.sha256, tmp_path / "f")
    assert not (tmp_path / "f").exists()
    fake.close()


def test_the_first_commit_wins_in_a_bucket_too(blobs):
    def commit(data):
        return Commit(job_id="a" * 64, job_key="k", attempt=1, record=blobs.put_bytes(data))

    commits = CommitStore(blobs)
    assert commits.save(commit(b"1")) is CommitOutcome.SAVED
    assert commits.save(commit(b"1")) is CommitOutcome.SAME
    assert commits.save(commit(b"2")) is CommitOutcome.DIFFERENT


def send(link, data, checksum=None):
    headers = {"x-amz-checksum-sha256": checksum} if checksum else {}
    request = urllib.request.Request(link, data, headers, method="PUT")
    return urllib.request.urlopen(request).status


def test_an_upload_link_takes_only_the_promised_bytes_and_expires(blobs, bucket):
    import base64

    sha = hashlib.sha256(b"real")
    link = blobs.upload_link(sha.hexdigest(), 4)
    right = base64.b64encode(sha.digest()).decode()
    wrong = base64.b64encode(hashlib.sha256(b"fake").digest()).decode()
    for data, checksum in ((b"fake", right), (b"fake", wrong), (b"real", None)):
        with pytest.raises(urllib.error.HTTPError):
            send(link, data, checksum)
    assert not blobs.has(sha.hexdigest())
    assert send(link, b"real", right) == 200
    assert blobs.verify(sha.hexdigest())
    bucket.now = lambda: datetime.now(UTC) + timedelta(hours=7)
    with pytest.raises(urllib.error.HTTPError):
        send(link, b"real", right)


def test_errors_never_show_keys(bucket):
    wrong = Keys("AKIDEXAMPLE", "not-the-secret")
    blobs = S3BlobStore("s3://runs", lambda: wrong, endpoint=bucket.url, patience=0.01)
    with pytest.raises(StoreError) as caught:
        blobs.put_bytes(b"x")
    assert "Check store.credential" in str(caught.value)
    with pytest.raises(StoreError, match="SignatureDoesNotMatch"):
        blobs.get_record("x")
    assert "not-the-secret" not in str(caught.value) + repr(wrong)


def test_addresses_must_be_encrypted():
    with pytest.raises(ValueError, match="https"):
        S3BlobStore("s3://b", lambda: KEYS, endpoint="http://storage.example.com")
    with pytest.raises(ValueError, match="s3://"):
        S3BlobStore("gs://b", lambda: KEYS)
