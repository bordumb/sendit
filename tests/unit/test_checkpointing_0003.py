"""Unit tests for Spec 0003 checkpointing config, fingerprint invariance, retention, and parity judging."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from sendit.adapters.client import Report
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.checks import checkpoint_check_jobs, judge_checkpoint_check
from sendit.application.compiler import Selection, gather_facts
from sendit.application.coordinator import CompiledPrograms, RunKeeper, Settings, Tools
from sendit.application.forecast import Forecast
from sendit.application.planning import build_submission
from sendit.application.state import RunState
from sendit.application.versions import fingerprint_run
from sendit.domain.ledger import Actor, Entry, EntryType
from sendit.domain.study import CheckpointConfig, Mode, StudyDocument
from sendit.domain.target import Target
from sendit.domain.wire import AgentEvent
from sendit.ports.nodes import Protections


def _make_doc(stage_extra: dict[str, Any] | None = None) -> StudyDocument:
    stage: dict[str, Any] = {"name": "train", "resources": {"cpus": 1}, "timeout": "10m"}
    if stage_extra:
        stage.update(stage_extra)
    return StudyDocument.parse(
        {
            "study": {"name": "ckpt-unit", "entrypoint": "pkg.run:run"},
            "code": {"root": "src", "include": ["pkg"]},
            "params": {"steps": 10},
            "practice": {"seeds": [1], "params": {"steps": 6}},
            "matrix": {"seeds": [1]},
            "stages": [stage, {"name": "verify", "needs": ["train"], "timeout": "5m"}],
        }
    )


def test_checkpoint_config_validation_backcompat_and_fingerprint_invariance(tmp_path: Path):
    """`[stages.checkpoint]` validates cleanly, stays backwards-compatible, and never changes fingerprints."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'loss': 0.1}\n")

    # Conflicting checkpoint_every and checkpoint.every is rejected.
    with pytest.raises(ValueError, match="not both"):
        _make_doc({"checkpoint_every": "5m", "checkpoint": {"every": "10m"}})

    # Shorthand `checkpoint_every` resolves cleanly via effective_checkpoint.
    d_old = _make_doc({"checkpoint_every": "5m"})
    assert d_old.stages[0].effective_checkpoint == CheckpointConfig(every=300)

    # Full `[stages.checkpoint]` config with step + wall-clock cadence + retention.
    d_new = _make_doc(
        {"checkpoint": {"every_steps": 500, "every": "10m", "keep_last": 2, "on_preempt": True}}
    )
    eff = d_new.stages[0].effective_checkpoint
    assert eff is not None and eff.every_steps == 500 and eff.every == 600 and eff.keep_last == 2

    # Plan display shows exact cadence & retention cleanly.
    blobs = LocalBlobStore(tmp_path / "store")
    actor = Actor(name="tester")
    target = Target.parse({"backend": "local"})
    sub_old = build_submission(
        d_old, tmp_path, target, Selection(mode=Mode.EXPLORE), blobs=blobs, python=(sys.executable,),
        actor=actor, request_id="r-old",
    )
    sub_new = build_submission(
        d_new, tmp_path, target, Selection(mode=Mode.EXPLORE), blobs=blobs, python=(sys.executable,),
        actor=actor, request_id="r-new",
    )
    rep = Report(sub_new, [], Forecast(60.0, 1, 0, 1, 0), {"protections": {"paid": False}, "offers": []})
    lines = dict(rep.lines())
    assert "train every 500 steps or 10m (keep 2)" in lines["Checkpoints"]
    assert "verify restarts from zero" in lines["Checkpoints"]

    # Job IDs AND version fingerprints are 100% invariant to checkpoint policy changes!
    assert [j.id for j in sub_old.plan.jobs] == [j.id for j in sub_new.plan.jobs]

    def fake_state(sub):
        entry = Entry(
            seq=1, time=1.0, type=EntryType.RUN_SUBMITTED, study=sub.document.study.name,
            run="r1", actor=actor, data={"submission": sub.model_dump(mode="json")},
            prev="0" * 64, hash="1" * 64,
        )
        return RunState.begin(entry)

    assert fingerprint_run(fake_state(sub_old)) == fingerprint_run(fake_state(sub_new))


def test_coordinator_verifies_checkpoint_blobs_and_prunes_beyond_keep_last(tmp_path: Path):
    """Incomplete checkpoint blobs are refused; old checkpoints beyond `keep_last` are pruned safely."""
    from sendit.adapters.ledger.sqlite import SqliteLedger
    from sendit.adapters.secrets import MemoryVault, SealedFiles

    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'loss': 0.1}\n")
    doc = _make_doc({"checkpoint": {"every_steps": 1, "keep_last": 2}})
    blobs = LocalBlobStore(tmp_path / "store")
    ledger = SqliteLedger(tmp_path / "ledger.db")
    actor = Actor(name="tester")
    target = Target.parse({"backend": "local"})
    sub = build_submission(
        doc, tmp_path, target, Selection(mode=Mode.EXPLORE), blobs=blobs, python=(sys.executable,),
        actor=actor, request_id="r-ret",
    )
    entry = ledger.append(
        EntryType.RUN_SUBMITTED,
        {"submission": sub.model_dump(mode="json")},
        study=doc.study.name,
        run="r1",
        actor=actor,
    )

    class _StubProvider:
        def protections(self, _t: Target) -> Protections:
            return Protections(paid=False, provider_timer=False, shared_store=True)

    tools = Tools(
        ledger=ledger, blobs=blobs, links=None, relay=None,  # type: ignore[arg-type]
        provider=lambda _t: _StubProvider(),  # type: ignore[arg-type]
        vault=MemoryVault(), sealed=SealedFiles(tmp_path / "keys.json"),
    )
    keeper = RunKeeper(
        RunState.begin(entry), tools, Settings(owner="test"), epoch=1, programs=CompiledPrograms(blobs, 60.0)
    )
    try:
        train_state = next(s for s in keeper.run.jobs.values() if s.job.stage == "train")
        keeper.record(
            EntryType.ATTEMPT_STARTED,
            {"job_id": train_state.job.id, "attempt": 1, "places": [{"node": "n1", "gpus": [], "shared": False}]},
        )
        # 1) Save 3 verified checkpoints -> keep_last=2 prunes checkpoint #1's blob, keeps #2 and #3!
        refs = [blobs.put_bytes(f"ckpt-{i}".encode()) for i in (1, 2, 3)]
        for i, ref in enumerate(refs, start=1):
            ev = AgentEvent(
                seq=i, time=float(i), type="checkpoint", job_id=train_state.job.id, attempt=1,
                data={"step": i * 10, "phase": f"t{i}", "blob": ref.model_dump(mode="json")},
            )
            keeper._record_checkpoint(train_state, ev)
        assert not blobs.has(refs[0].sha256)
        assert blobs.has(refs[1].sha256) and blobs.has(refs[2].sha256)
        assert train_state.checkpoint is not None and train_state.checkpoint["step"] == 30
        assert train_state.checkpoint_phase == "t3"

        # 2) An incomplete/missing blob (simulating mid-upload crash) is NOT promoted; step 30 stays active!
        missing_ev = AgentEvent(
            seq=4, time=4.0, type="checkpoint", job_id=train_state.job.id, attempt=1,
            data={"step": 40, "phase": "t4", "blob": {"sha256": "f" * 64, "size": 99, "kind": "file"}},
        )
        keeper._record_checkpoint(train_state, missing_ev)
        assert train_state.checkpoint["step"] == 30
        assert train_state.checkpoint_phase == "t3"
    finally:
        keeper._pool.shutdown(wait=False)


def test_judge_checkpoint_check_reports_parity_and_exact_diverging_keys(tmp_path: Path):
    """`judge_checkpoint_check` passes exact matches and pinpoints diverging keys."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'loss': 0.1}\n")
    doc = _make_doc({"checkpoint": {"every_steps": 3}})
    facts = gather_facts(doc, tmp_path)
    jobs = checkpoint_check_jobs(doc, facts)
    assert len(jobs) == 2
    assert jobs[0].key.endswith("-uninterrupted")
    assert jobs[1].key.endswith("-resumed") and jobs[1].params["__checkpoint_stop_at"] == 3

    ok = judge_checkpoint_check(
        {
            "machines": [{"gpus": 0}],
            "job_list": [
                {"key": "seed-1-train-uninterrupted", "status": "done", "values": {"loss": 0.1234}},
                {"key": "seed-1-train-resumed", "status": "done", "resumed_from": 3, "values": {"loss": 0.1234}},
            ],
        }
    )
    assert ok.ok is True and "resumed from step 3" in ok.detail

    bad = judge_checkpoint_check(
        {
            "machines": [{"gpus": 0}],
            "job_list": [
                {"key": "seed-1-train-uninterrupted", "status": "done", "values": {"loss": 0.1234}},
                {"key": "seed-1-train-resumed", "status": "done", "resumed_from": 3, "values": {"loss": 0.2654}},
            ],
        }
    )
    assert bad.ok is False and "loss differed by 0.142" in bad.detail
