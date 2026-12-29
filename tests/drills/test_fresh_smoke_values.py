"""A fresh measurement and a reusable result can share the same job ID."""

import pytest
from rig import ME
from unit.test_non_finite import _complete_job, _make_job, _StubSession

from sendit.application.state import NodeInfo, rebuild
from sendit.application.submission import Submission
from sendit.application.views import run_detail
from sendit.domain.jobs import Commit, Plan
from sendit.domain.ledger import EntryType
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target


@pytest.fixture
def repeated_smoke(bench):
    b = bench()
    job = _make_job(None, 1)
    submission = Submission(
        request_id="first",
        purpose="smoke",
        mode=Mode.PRACTICE,
        actor=ME,
        document=StudyDocument.parse(
            {"study": {"name": "timing", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
        ),
        target=Target(backend="local"),
        plan=Plan(jobs=(job,)),
    )

    def smoke(request, raw):
        run_id = b.coordinator.submit(submission.model_copy(update={"request_id": request}))
        keeper = b.coordinator._keepers[run_id]
        assert not keeper.run.jobs[job.id].reused
        # Drive the coordinator with deterministic finish events, without starting agents.
        keeper.run.nodes["n1"] = NodeInfo(name="n1", requested_at=0, hourly_usd=0)
        keeper._sessions["n1"] = _StubSession("n1")
        _complete_job(keeper, b.blobs, job, raw)
        return run_id, Commit(
            job_id=job.id, job_key=job.key, attempt=1, record=b.blobs.put_bytes(raw)
        )

    first, original = smoke("first", b'{"elapsed_s":53.75,"loss":NaN}')
    second, fresh = smoke("second", b'{"elapsed_s":49.71,"loss":Infinity}')
    practice = b.coordinator.submit(
        submission.model_copy(update={"request_id": "practice", "purpose": "run"})
    )
    runs = rebuild(b.ledger.entries())
    [difference] = b.ledger.entries(run=second, types=[EntryType.NONDETERMINISM])
    assert difference.data == {
        "job_id": job.id,
        "kept": original.digest(),
        "other": fresh.digest(),
    }
    return runs[first], runs[second], runs[practice], original, fresh


def test_fresh_smoke_reports_its_own_measurement_after_replay(repeated_smoke):
    _, second, _, _, fresh = repeated_smoke
    [job] = run_detail(second, 20.0)["job_list"]
    result = second.jobs[fresh.job_id].result
    assert not job["reused"]
    assert result["record"] == fresh.record.model_dump(mode="json")
    assert (job["values"], job["non_finite"], result["commit"]) == (
        {"elapsed_s": 49.71},
        {"loss": "inf"},
        fresh.digest(),
    )


def test_practice_still_reuses_the_first_commit(repeated_smoke):
    first, _, practice, original, _ = repeated_smoke
    [job] = run_detail(practice, 20.0)["job_list"]
    assert job["reused"] and job["from_run"] == first.id
    assert job["values"] == {"elapsed_s": 53.75}
    assert job["non_finite"] == {"loss": "nan"}
    result = practice.jobs[original.job_id].result
    assert result["record"] == original.record.model_dump(mode="json")
    assert result["commit"] == original.digest()
