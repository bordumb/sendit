"""Regression tests for non-finite floats (NaN / Inf) and record/commit error handling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.secrets import MemoryVault, SealedFiles
from sendit.adapters.statistics import CustomStatistics, SignFlip
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.commits import (
    CommitOutcome,
    CommitStore,
    CorruptCommitError,
    MissingBlobError,
)
from sendit.application.coordinator import (
    Coordinator,
    RunKeeper,
    Settings,
    Tools,
    non_finite_numbers,
    numbers,
    sanitize_non_finite,
)
from sendit.application.evidence import judge
from sendit.application.report import build, verify
from sendit.application.searching import judge_trial
from sendit.application.state import JobState, JobStatus, NodeInfo, NodeStatus
from sendit.application.submission import Submission
from sendit.application.views import run_detail
from sendit.domain.evidence import Comparison, Estimate, Verdict
from sendit.domain.jobs import BlobKind, BlobRef, Commit, Job, Plan, Software
from sendit.domain.ledger import Actor, EntryType, verify_chain
from sendit.domain.placement import Assignment, NodeShape
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target
from sendit.domain.wire import AgentEvent
from sendit.ports.nodes import NodeReport, NodeState, Protections

ME = Actor(name="tester")


class _StubProvider:
    def protections(self, target):
        del target
        return Protections(paid=False, provider_timer=False, shared_store=True)

    def offers(self, target):
        del target
        return ()

    def request(self, request):
        del request

    def describe(self, names):
        return {name: NodeReport(name=name, state=NodeState.READY) for name in names}

    def release(self, names):
        del names

    def list_owned(self, prefix):
        del prefix
        return []


class _StubLinks:
    def open(self, node, *, epoch, since):
        raise AssertionError("links should not be opened in direct unit tests")


class _StubSession:
    def __init__(self, name: str) -> None:
        self.name = name
        self.orders: list[tuple[str, dict]] = []

    def do(self, op: str, args: dict | None = None, needs: tuple[str, ...] = ()) -> None:
        del needs
        self.orders.append((op, args or {}))

    def close(self) -> None:
        pass


def _noop_send(link, sha256, source):
    del link, sha256, source


def _noop_recv(link, sha256, destination):
    del link, destination
    return sha256


def _make_job(arm: str | None, seed: int, *, key: str | None = None) -> Job:
    axes = {"arm": arm} if arm is not None else {}
    return Job.create(
        key=key or (f"{arm}-{seed}" if arm else f"seed-{seed}-train"),
        stage="train",
        task="train",
        entrypoint="m:f",
        seed=seed,
        arm=arm,
        axes=axes,
        params={"lr": 0.1},
        software=Software(code="0" * 64, environment="0" * 64),
    )


def _make_keeper(
    tmp_path: Path,
    document: StudyDocument,
    jobs: list[Job],
    *,
    mode: Mode = Mode.EXPLORE,
    frozen: str | None = None,
) -> tuple[Coordinator, RunKeeper, LocalBlobStore, SqliteLedger]:
    blobs = LocalBlobStore(tmp_path / "store")
    ledger = SqliteLedger(tmp_path / "ledger.db")
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=_StubLinks(),
        relay=(_noop_send, _noop_recv),
        provider=lambda target: _StubProvider(),
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    coordinator = Coordinator(tools, Settings(owner="t"), epoch=1)
    submission = Submission(
        request_id=f"req-{len(coordinator.runs) + 1}",
        document=document,
        target=Target.parse({"backend": "local"}),
        mode=mode,
        plan=Plan(jobs=tuple(jobs)),
        actor=ME,
        frozen=frozen,
    )
    run_id = coordinator.submit(submission)
    keeper = coordinator._keepers[run_id]
    keeper.run.nodes["n1"] = NodeInfo(
        name="n1",
        requested_at=0.0,
        hourly_usd=0.0,
        status=NodeStatus.READY,
        shape=NodeShape(cpus=1),
    )
    keeper._sessions["n1"] = _StubSession("n1")  # type: ignore[assignment]
    return coordinator, keeper, blobs, ledger


def _complete_job(
    keeper: RunKeeper,
    blobs: LocalBlobStore,
    job: Job,
    raw_record: bytes,
    *,
    attempt: int = 1,
    usage: dict | None = None,
) -> dict:
    ref = blobs.put_bytes(raw_record)
    keeper.record(
        EntryType.ATTEMPT_STARTED,
        {
            "job_id": job.id,
            "attempt": attempt,
            "places": [Assignment(node="n1").model_dump(mode="json")],
            "resumed_from": None,
            "gpu_model": None,
        },
    )
    event = AgentEvent(
        seq=attempt,
        time=10.0,
        type="finished",
        job_id=job.id,
        attempt=attempt,
        data={
            "record": ref.model_dump(mode="json"),
            "outputs": {},
            "usage": usage or {"wall_seconds": 1.0},
        },
    )
    outcome = keeper._save(event)
    keeper._finished(keeper.run.jobs[job.id], keeper._sessions["n1"], event, outcome)
    return outcome


def test_numbers_filters_non_finite_and_records_labels():
    payload = {
        "loss": float("nan"),
        "grad_norm": float("inf"),
        "min_val": float("-inf"),
        "acc": 0.75,
        "flag": True,
        "nested": {"ok": 2, "bad": float("nan")},
    }
    assert numbers(payload) == {"acc": 0.75, "flag": 1.0, "nested.ok": 2}
    assert non_finite_numbers(payload) == {
        "loss": "nan",
        "grad_norm": "inf",
        "min_val": "-inf",
        "nested.bad": "nan",
    }
    sanitized = sanitize_non_finite(payload)
    encoded = json.dumps(sanitized, allow_nan=False)
    assert '"nan"' in encoded and '"inf"' in encoded and '"-inf"' in encoded


def test_coordinator_handles_non_finite_secondary_metric_end_to_end(tmp_path):
    doc = StudyDocument.parse(
        {"study": {"name": "ablation", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    job = _make_job(None, 1)
    _, keeper, blobs, ledger = _make_keeper(tmp_path, doc, [job])

    raw = b'{"loss": NaN, "grad_norm": Infinity, "acc": 0.5}'
    outcome = _complete_job(keeper, blobs, job, raw, usage={"gpu_util": float("nan"), "s": 1.0})

    assert outcome["values"] == {"acc": 0.5}
    assert outcome["non_finite"] == {"loss": "nan", "grad_norm": "inf"}
    state = keeper.run.jobs[job.id]
    assert state.status is JobStatus.DONE
    assert state.result["values"] == {"acc": 0.5}
    assert state.result["non_finite"] == {"loss": "nan", "grad_norm": "inf"}
    assert state.result["usage"]["gpu_util"] == "nan"

    entries = list(ledger.entries())
    verify_chain(entries)

    detail = run_detail(keeper.run, 20.0)
    assert detail["job_list"][0]["non_finite"] == {"loss": "nan", "grad_norm": "inf"}

    report = build(
        "ablation", entries, lambda _: SignFlip(), lambda sha: json.loads(blobs.read(sha))
    )
    assert report["summary"][0]["means"] == {"acc": 0.5}
    assert report["summary"][0]["non_finite"] == {"grad_norm": 1, "loss": 1}
    assert report["non_finite"] == [
        {"job": job.key, "metrics": {"grad_norm": "inf", "loss": "nan"}}
    ]
    checked = verify(
        report["id"], entries, lambda _: SignFlip(), lambda sha: json.loads(blobs.read(sha))
    )
    assert checked["ok"]


@pytest.mark.parametrize("failure_value", [None, 0.0])
def test_non_finite_primary_metric_in_confirm_report(tmp_path, failure_value):
    confirm_cfg: dict = {"seeds": 6}
    if failure_value is not None:
        confirm_cfg["failure_value"] = failure_value
    doc = StudyDocument.parse(
        {
            "study": {"name": "diverge", "entrypoint": "m:f"},
            "stages": [{"name": "train"}],
            "arms": [{"name": "ours"}, {"name": "base"}],
            "confirm": confirm_cfg,
            "claims": [
                {
                    "name": "c",
                    "question": "better?",
                    "metric": "acc",
                    "better": "higher",
                    "treatment": "ours",
                    "baselines": ["base"],
                    "min_effect": 0.05,
                }
            ],
        }
    )
    jobs = [_make_job(arm, seed) for seed in range(6) for arm in ("ours", "base")]
    _, keeper, blobs, ledger = _make_keeper(tmp_path, doc, jobs)

    for job in jobs:
        if job.arm == "base" and job.seed == 2:
            raw = b'{"acc": NaN, "loss": -Infinity}'
        else:
            score = 0.9 if job.arm == "ours" else 0.7
            raw = json.dumps({"acc": score, "loss": 0.2}).encode()
        _complete_job(keeper, blobs, job, raw)

    verify_chain(ledger.entries())
    result = judge(doc.claims[0], doc, keeper.run.jobs, SignFlip(), 0.05)
    comp = result.comparisons[0]
    assert comp.failed_pairs == 1
    if failure_value is None:
        assert result.answer == "Incomplete"
        assert comp.verdict is Verdict.INCOMPLETE
        assert comp.missing_pairs == 1
    else:
        assert result.answer == "Holds"
        assert comp.missing_pairs == 0
        assert comp.estimate is not None
        assert math.isfinite(comp.estimate.mean)
        assert math.isfinite(comp.estimate.p)


def test_per_item_non_finite_score_counts_as_failed():
    doc = StudyDocument.parse(
        {
            "study": {"name": "items", "entrypoint": "m:f"},
            "stages": [{"name": "train"}],
            "arms": [{"name": "ours"}, {"name": "base"}],
            "confirm": {"seeds": 2, "failure_value": 0.0},
            "claims": [
                {
                    "name": "c",
                    "question": "better?",
                    "metric": "acc",
                    "better": "higher",
                    "unit": "item",
                    "treatment": "ours",
                    "baselines": ["base"],
                    "min_effect": 0.05,
                }
            ],
        }
    )
    records = {}
    states = {}
    for arm in ("ours", "base"):
        for seed in range(2):
            job = _make_job(arm, seed)
            sha = f"{arm}{seed}"
            scores = [0.9] * 6 if arm == "ours" else [0.5] * 6
            if arm == "base" and seed == 1:
                scores[3] = float("nan")
            records[sha] = {"items": {"acc": scores}}
            states[job.id] = JobState(
                job,
                JobStatus.DONE,
                result={"values": {"acc": 0.5}, "record": {"sha256": sha}},
            )
    result = judge(doc.claims[0], doc, states, SignFlip(), 0.05, records.__getitem__)
    comp = result.comparisons[0]
    assert comp.failed_pairs == 1
    assert comp.estimate is not None and math.isfinite(comp.estimate.mean)


def test_metrics_events_with_non_finite_values_never_crash_ledger_or_search(tmp_path):
    doc = StudyDocument.parse(
        {
            "study": {"name": "search-nan", "entrypoint": "m:f"},
            "stages": [{"name": "train"}],
            "search": {
                "method": "random",
                "trials": 2,
                "metric": "acc",
                "better": "higher",
                "watch": "loss",
                "space": {"lr": [0.1, 0.2]},
            },
        }
    )
    job = _make_job(None, 1)
    _, keeper, _, ledger = _make_keeper(tmp_path, doc, [job])
    keeper.run.submission = keeper.run.submission.model_copy(update={"purpose": "search"})
    event = AgentEvent(
        seq=1,
        time=1.0,
        type="metrics",
        job_id=job.id,
        attempt=1,
        data={
            "points": [
                {"step": 1, "values": {"loss": 1.2}},
                {"step": 2, "values": {"loss": float("nan")}},
                {"step": 3, "values": {"loss": "inf"}},
                {"step": 4, "values": {"loss": 0.8}},
            ]
        },
    )
    keeper._handle(keeper._sessions["n1"], event, {})
    verify_chain(ledger.entries())
    assert keeper.run.curves[job.id] == [(1, 1.2), (4, 0.8)]

    # Primary metric diverged -> judge_trial marks the trial failed cleanly.
    keeper.run.jobs[job.id].status = JobStatus.DONE
    keeper.run.jobs[job.id].result = {"values": {}, "non_finite": {"acc": "nan"}}
    from sendit.application.searching import TrialGroup

    trial = judge_trial(doc, TrialGroup(None, {"lr": 0.1}, [keeper.run.jobs[job.id]]), keeper.run.curves)
    assert trial.status == "failed" and trial.value is None
    assert trial.curve == ((1, 1.2), (4, 0.8))


def test_reuse_handles_non_finite_and_corrupt_commits_gracefully(tmp_path):
    doc = StudyDocument.parse(
        {"study": {"name": "reuse-test", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    good_job = _make_job(None, 1)
    corrupt_job = _make_job(None, 2)
    blobs = LocalBlobStore(tmp_path / "store")
    commits = CommitStore(blobs)

    # Pre-seed good_job with a record containing NaN.
    ref = blobs.put_bytes(b'{"loss": NaN, "acc": 0.91}')
    assert (
        commits.save(
            Commit(job_id=good_job.id, job_key=good_job.key, attempt=1, record=ref, outputs={})
        )
        is CommitOutcome.SAVED
    )
    # Pre-seed corrupt_job with unreadable commit JSON.
    blobs.put_record(f"main/commits/{corrupt_job.id[:2]}/{corrupt_job.id}.json", b"{not-json")

    with pytest.raises(CorruptCommitError, match="unreadable"):
        commits.load(corrupt_job.id)

    ledger = SqliteLedger(tmp_path / "ledger.db")
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=_StubLinks(),
        relay=(_noop_send, _noop_recv),
        provider=lambda target: _StubProvider(),
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    coordinator = Coordinator(tools, Settings(owner="t"), epoch=1)
    run_id = coordinator.submit(
        Submission(
            request_id="req-reuse",
            document=doc,
            target=Target.parse({"backend": "local"}),
            mode=Mode.EXPLORE,
            plan=Plan(jobs=(good_job, corrupt_job)),
            actor=ME,
        )
    )
    run = coordinator.runs[run_id]
    assert run.jobs[good_job.id].status is JobStatus.DONE
    assert run.jobs[good_job.id].result["values"] == {"acc": 0.91}
    assert run.jobs[good_job.id].result["non_finite"] == {"loss": "nan"}
    # Corrupt commit did not crash submit(); the job remains WAITING so it reruns cleanly.
    assert run.jobs[corrupt_job.id].status is JobStatus.WAITING
    verify_chain(ledger.entries())


def test_save_surfaces_corrupt_json_as_invalid_output_and_missing_blob_as_transfer(tmp_path):
    doc = StudyDocument.parse(
        {"study": {"name": "errs", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    job1 = _make_job(None, 1)
    job2 = _make_job(None, 2)
    _, keeper, blobs, ledger = _make_keeper(tmp_path, doc, [job1, job2])

    # 1) Corrupt JSON record -> INVALID_OUTPUT, fails immediately without retry, releases scratch.
    outcome1 = _complete_job(keeper, blobs, job1, b"{broken json")
    assert outcome1["kind"] == "invalid_output"
    assert "not valid JSON" in outcome1["error"]
    assert keeper.run.jobs[job1.id].status is JobStatus.FAILED
    assert keeper.run.jobs[job1.id].failure["kind"] == "invalid_output"
    assert any(op == "release" for op, _ in keeper._sessions["n1"].orders)

    # 2) Missing output blob -> TRANSFER (retries instead of falsely blaming the experiment).
    keeper.record(
        EntryType.ATTEMPT_STARTED,
        {
            "job_id": job2.id,
            "attempt": 1,
            "places": [Assignment(node="n1").model_dump(mode="json")],
            "resumed_from": None,
            "gpu_model": None,
        },
    )
    record_ref = blobs.put_bytes(b'{"acc": 1.0}')
    missing_tree = BlobRef(sha256="b" * 64, size=10, kind=BlobKind.TREE)
    event2 = AgentEvent(
        seq=2,
        time=12.0,
        type="finished",
        job_id=job2.id,
        attempt=1,
        data={
            "record": record_ref.model_dump(mode="json"),
            "outputs": {"weights": missing_tree.model_dump(mode="json")},
            "usage": {},
        },
    )
    outcome2 = keeper._save(event2)
    assert outcome2["kind"] == "transfer"
    assert "missing or damaged" in outcome2["error"]
    keeper._finished(keeper.run.jobs[job2.id], keeper._sessions["n1"], event2, outcome2)
    assert keeper.run.jobs[job2.id].status is JobStatus.WAITING

    # 3) Corrupt tree manifest raises MissingBlobError cleanly.
    bad_tree_ref = blobs.put_bytes(b"not-json")
    bad_tree = BlobRef(sha256=bad_tree_ref.sha256, size=bad_tree_ref.size, kind=BlobKind.TREE)
    with pytest.raises(MissingBlobError, match="unreadable"):
        CommitStore(blobs).save(
            Commit(
                job_id="c" * 64,
                job_key="bad-tree",
                attempt=1,
                record=record_ref,
                outputs={"weights": bad_tree},
            )
        )
    verify_chain(ledger.entries())


def test_statistics_and_domain_models_reject_non_finite():
    sf = SignFlip()
    for bad in ([float("nan"), 1.0], [float("inf"), 1.0], [float("-inf"), 1.0]):
        with pytest.raises(ValueError, match="finite"):
            sf.estimate(bad, 0.05)

    custom = CustomStatistics("m:f", lambda d, lvl: (float("nan"), 0.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        custom.estimate([0.1, 0.2], 0.05)

    with pytest.raises(ValueError, match="finite"):
        Estimate(pairs=2, mean=float("nan"), p=0.5, level=0.05, low=None, high=None)
    with pytest.raises(ValueError, match="finite"):
        Comparison(baseline="b", verdict=Verdict.OPEN, treatment_mean=float("inf"))


def test_mid_run_non_finite_telemetry_surfaces_in_views_and_detail(tmp_path):
    from sendit.adapters.cli import show

    doc = StudyDocument.parse(
        {"study": {"name": "telemetry", "entrypoint": "m:f"}, "stages": [{"name": "train"}]}
    )
    job = _make_job(None, 1)
    _, keeper, _, ledger = _make_keeper(tmp_path, doc, [job])
    keeper.record(
        EntryType.ATTEMPT_STARTED,
        {
            "job_id": job.id,
            "attempt": 1,
            "places": [Assignment(node="n1").model_dump(mode="json")],
            "resumed_from": None,
            "gpu_model": None,
        },
    )
    event = AgentEvent(
        seq=1,
        time=1.0,
        type="metrics",
        job_id=job.id,
        attempt=1,
        data={
            "points": [
                {"step": 1, "values": {"loss": "nan", "grad_norm": "inf"}},
                {"step": 2, "values": {"loss": float("nan")}},
            ]
        },
    )
    keeper._handle(keeper._sessions["n1"], event, {})
    verify_chain(ledger.entries())

    detail = run_detail(keeper.run, 10.0)
    job_view = detail["job_list"][0]
    assert job_view["non_finite_logged"] == {"loss": 2, "grad_norm": 1}
    line = show._detail(job_view)
    assert "NaN/Inf logged:" in line and "loss×2" in line


def test_stage_max_non_finite_aborts_diverging_job_early_and_cancels_downstream(tmp_path):
    doc = StudyDocument.parse(
        {
            "study": {"name": "early-abort", "entrypoint": "m:f"},
            "stages": [
                {"name": "train", "max_non_finite": 2},
                {"name": "verify", "needs": ["train"]},
            ],
        }
    )
    train_job = _make_job(None, 1, key="seed-1-train")
    from sendit.domain.jobs import ParentRef

    verify_job = Job.create(
        key="seed-1-verify",
        stage="verify",
        task="verify",
        entrypoint="m:f",
        seed=1,
        parents=(ParentRef(job_id=train_job.id, key=train_job.key, task="train"),),
        software=Software(code="0" * 64, environment="0" * 64),
    )
    _, keeper, _, ledger = _make_keeper(tmp_path, doc, [train_job, verify_job])
    keeper.record(
        EntryType.ATTEMPT_STARTED,
        {
            "job_id": train_job.id,
            "attempt": 1,
            "places": [Assignment(node="n1").model_dump(mode="json")],
            "resumed_from": None,
            "gpu_model": None,
        },
    )
    # 1st non-finite point: below limit (2), job keeps running.
    keeper._handle(
        keeper._sessions["n1"],
        AgentEvent(
            seq=1,
            time=1.0,
            type="metrics",
            job_id=train_job.id,
            attempt=1,
            data={"points": [{"step": 1, "values": {"loss": "nan", "grad": "inf"}}]},
        ),
        {},
    )
    assert keeper.run.jobs[train_job.id].status is JobStatus.RUNNING
    assert keeper.run.jobs[train_job.id].non_finite_points == 1

    # 2nd non-finite point: hits max_non_finite = 2 -> stops job, marks INVALID_OUTPUT (no retry).
    keeper._handle(
        keeper._sessions["n1"],
        AgentEvent(
            seq=2,
            time=2.0,
            type="metrics",
            job_id=train_job.id,
            attempt=1,
            data={"points": [{"step": 2, "values": {"loss": float("nan")}}]},
        ),
        {},
    )
    keeper._cancel_blocked()
    state = keeper.run.jobs[train_job.id]
    assert state.status is JobStatus.FAILED
    assert state.failure["kind"] == "invalid_output"
    assert "max_non_finite = 2" in state.failure["message"]
    assert keeper.run.nodes["n1"].strikes == 0  # Machine is NOT blamed.
    assert any(op == "stop" for op, _ in keeper._sessions["n1"].orders)
    assert keeper.run.jobs[verify_job.id].status is JobStatus.CANCELLED
    verify_chain(ledger.entries())

