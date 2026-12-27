"""Write-once records of finished jobs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from ..domain.jobs import BlobKind, BlobRef, Commit
from ..domain.primitives import tuples
from ..ports.storage import BlobStorePort


class CommitOutcome(StrEnum):
    """What happened when a job's result was saved."""

    SAVED = "saved"
    SAME = "same"
    DIFFERENT = "different"


class MissingBlobError(OSError):
    """A commit points at a file that is missing or damaged."""


class CorruptCommitError(OSError):
    """A stored commit record cannot be read or parsed."""


@dataclass(frozen=True)
class CommitStore:
    """Saves and reuses job results, one small record per job.

    `space` keeps practice results apart from real ones.
    """

    blobs: BlobStorePort
    space: str = "main"

    def _name(self, job_id: str) -> str:
        return f"{self.space}/commits/{job_id[:2]}/{job_id}.json"

    def load(self, job_id: str) -> Commit | None:
        """Return a saved result.

        Raises:
            CorruptCommitError: If the stored commit record is not valid commit JSON.
        """
        data = self.blobs.get_record(self._name(job_id))
        if data is None:
            return None
        try:
            return Commit.model_validate(tuples(json.loads(data)))
        except (ValueError, UnicodeDecodeError) as exc:
            raise CorruptCommitError(
                f"stored commit for job {job_id[:12]} is unreadable: {exc}"
            ) from exc

    def reusable(self, job_id: str) -> Commit | None:
        """Return a saved result only if every file behind it is still stored."""
        commit = self.load(job_id)
        if commit is None:
            return None
        refs = (commit.record, *commit.outputs.values())
        return commit if all(self.blobs.has(ref.sha256) for ref in refs) else None

    def save(self, commit: Commit) -> CommitOutcome:
        """Check every file, then publish the record. Safe to repeat after a crash.

        The first valid commit wins. A later, different result is reported and not saved.

        Raises:
            MissingBlobError: If a referenced file is missing or damaged.
        """
        for sha256 in self._files(commit):
            if not self.blobs.verify(sha256):
                raise MissingBlobError(f"{commit.job_key}: file {sha256} is missing or damaged")
        data = commit.model_dump_json(indent=2).encode()
        if self.blobs.put_record(self._name(commit.job_id), data, only_if_absent=True):
            return CommitOutcome.SAVED
        existing = self.load(commit.job_id)
        if existing is not None and existing.digest() == commit.digest():
            return CommitOutcome.SAME
        return CommitOutcome.DIFFERENT

    def _files(self, commit: Commit) -> Iterable[str]:
        for ref in (commit.record, *commit.outputs.values()):
            yield ref.sha256
            if ref.kind is BlobKind.TREE:
                yield from (item.sha256 for item in read_tree(self.blobs, ref).values())


def read_tree(blobs: BlobStorePort, ref: BlobRef) -> dict[str, BlobRef]:
    """Return the files inside a stored folder.

    Raises:
        MissingBlobError: If the folder manifest cannot be read or parsed.
    """
    try:
        raw = json.loads(blobs.read(ref.sha256))
        files = raw["files"]
        return {
            item["path"]: BlobRef(sha256=item["sha256"], size=item["size"]) for item in files
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MissingBlobError(f"folder manifest {ref.sha256[:12]} is unreadable: {exc}") from exc
