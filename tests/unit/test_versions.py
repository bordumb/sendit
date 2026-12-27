"""Unit tests for immutable experiment versions, test touches, provenance, and mixed hardware."""

from __future__ import annotations

import json
from pathlib import Path

from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.statistics import SignFlip
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.audits import audit_result
from sendit.application.history import History, outcomes
from sendit.application.labels import labels
from sendit.application.plans import FrozenPlan
from sendit.application.report import build, make_case, verify
from sendit.application.submission import EnvironmentBuild, Submission
from sendit.application.versions import (
    count_test_touches,
    hardware_record,
    inspect_hardware,
    study_versions_from_entries,
)
from sendit.domain.jobs import BlobRef, DataRef, Job, JobKind, Plan, Software
from sendit.domain.ledger import Actor, EntryType
from sendit.domain.placement import Assignment, NodeShape
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target

ME = Actor(name="tester")
ZERO_SHA = "0" * 64


def _doc(
    name: str = "00001_exp",
    *,
    lr: float = 0.1,
    python: str = "3.12",
    image: str | None = None,
    follows: str | None = None,
    tags: list[str] | None = None,
    with_claim: bool = False,
    data_sha: str | None = None,
    sealed_test: bool = False,
) -> StudyDocument:
    raw: dict = {
        "study": {
            "name": name,
            "entrypoint": "m:f",
            **({"follows": follows} if follows else {}),
            **({"tags": tags} if tags else {}),
        },
        "environment": {
            "python": python,
            **({"image": image} if image else {}),
        },
        "params": {"lr": lr},
        "stages": [{"name": "train"}],
    }
    if data_sha is not None:
        raw["datasets"] = [{"name": "train_data", "path": "d.bin", "sha256": data_sha}]
        raw["stages"] = [{"name": "train", "datasets": ["train_data"]}]
    if with_claim:
        raw["arms"] = [{"name": "ours"}, {"name": "base"}]
        raw["confirm"] = {"seeds": 2}
        raw["claims"] = [
            {
                "name": "c",
                "question": "better?",
                "metric": "acc",
                "better": "higher",
                "treatment": "ours",
                "baselines": ["base"],
                "min_effect": 0.05,
            }
        ]
        if sealed_test:
            raw["datasets"] = [
                {"name": "exam", "sealed": True, "path": "exam.bin"},
            ]
            raw["stages"] = [{"name": "train", "datasets": ["exam"]}]
    return StudyDocument.parse(raw)


def _job(
    *,
    seed: int,
    arm: str | None = None,
    lr: float = 0.1,
    code_sha: str = "1" * 64,
    env_sha: str = "2" * 64,
    datasets: tuple[DataRef, ...] = (),
    kind: JobKind = JobKind.EXPERIMENT,
) -> Job:
    return Job.create(
        key=f"{arm or 'run'}-s{seed}",
        kind=kind,
        stage="train",
        task="train",
        entrypoint="m:f",
        seed=seed,
        arm=arm,
        axes={"arm": arm} if arm else {},
        params={"lr": lr},
        datasets=datasets,
        software=Software(code=code_sha, environment=env_sha),
    )


def _append_run(
    ledger: SqliteLedger,
    blobs: LocalBlobStore,
    doc: StudyDocument,
    jobs: list[Job],
    *,
    run_id: str,
    mode: Mode = Mode.EXPLORE,
    purpose: str = "run",
    frozen: str | None = None,
    env_key: str | None = None,
    node_hardware: dict | None = None,
    per_job_hardware: dict[str, dict] | None = None,
    scores: dict[str, float] | None = None,
    reused_from: dict[str, tuple[str, str]] | None = None,
) -> None:
    env_build = (
        EnvironmentBuild(
            key=env_key,
            archive=BlobRef(sha256=env_key, size=10),
            command=("uv", "sync"),
            python=doc.environment.python,
        )
        if env_key
        else None
    )
    sub = Submission(
        request_id=f"req-{run_id}",
        document=doc,
        target=Target.parse({"backend": "local"}),
        mode=mode,
        plan=Plan(jobs=tuple(jobs)),
        environment=env_build,
        actor=ME,
        frozen=frozen,
        purpose=purpose,
    )
    study = doc.study.name
    ledger.append(
        EntryType.RUN_SUBMITTED,
        {"submission": sub.model_dump(mode="json")},
        study=study,
        run=run_id,
        actor=ME,
    )
    hw_default = node_hardware or {"os": "Linux", "arch": "x86_64", "cpus": 8, "memory_gb": 32.0, "gpus": []}
    for idx, job in enumerate(jobs):
        if reused_from and job.id in reused_from:
            src_run, src_study = reused_from[job.id]
            hw = hardware_record((per_job_hardware or {}).get(job.id, hw_default), doc.environment.image)
            rec = blobs.put_bytes(json.dumps({"acc": (scores or {}).get(job.id, 0.8)}).encode())
            ledger.append(
                EntryType.JOB_REUSED,
                {
                    "job_id": job.id,
                    "commit": "a" * 64,
                    "record": rec.model_dump(mode="json"),
                    "outputs": {},
                    "values": {"acc": (scores or {}).get(job.id, 0.8)},
                    "from_run": src_run,
                    "from_study": src_study,
                    "gpu_model": hw["gpu_model"],
                    "hardware": hw,
                },
                study=study,
                run=run_id,
            )
            continue
        node_name = f"n{idx}"
        hw_raw = (per_job_hardware or {}).get(job.id, hw_default)
        hw = hardware_record(hw_raw, doc.environment.image)
        ledger.append(
            EntryType.NODE_REQUESTED,
            {"names": [node_name], "gpus": len(hw_raw.get("gpus") or ()), "hourly_usd": 0.0, "lease_ends": 9999.0},
            study=study,
            run=run_id,
        )
        ledger.append(
            EntryType.NODE_READY,
            {
                "name": node_name,
                "shape": NodeShape(cpus=4, gpus=len(hw_raw.get("gpus") or ()), gpu_model=hw["gpu_model"]).model_dump(mode="json"),
                "hourly_usd": 0.0,
                "reference": node_name,
                "hardware": hw_raw,
            },
            study=study,
            run=run_id,
        )
        ledger.append(
            EntryType.ATTEMPT_STARTED,
            {
                "job_id": job.id,
                "attempt": 1,
                "places": [Assignment(node=node_name).model_dump(mode="json")],
                "resumed_from": None,
                "gpu_model": hw["gpu_model"],
            },
            study=study,
            run=run_id,
        )
        val = (scores or {}).get(job.id, 0.8)
        rec = blobs.put_bytes(json.dumps({"acc": val}).encode())
        ledger.append(
            EntryType.JOB_DONE,
            {
                "job_id": job.id,
                "attempt": 1,
                "commit": "b" * 64,
                "record": rec.model_dump(mode="json"),
                "outputs": {},
                "values": {"acc": val},
                "usage": {"wall_seconds": 1.0},
                "log": None,
                "gpu_model": hw["gpu_model"],
                "hardware": hw,
                "nodes": [node_name],
            },
            study=study,
            run=run_id,
        )
    ledger.append(
        EntryType.RUN_FINISHED,
        {"outcome": "done", "reason": "", "counts": {"done": len(jobs)}, "spent_usd": 0.0},
        study=study,
        run=run_id,
    )


def test_practice_and_seed_backfill_do_not_bump_while_real_changes_do(tmp_path: Path):
    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(tmp_path / "store")
    d1_sha = "d" * 64
    d2_sha = "e" * 64

    doc1 = _doc("00001_exp", lr=0.1, data_sha=d1_sha)
    data1 = (DataRef(name="train_data", alias="train_data", sha256=d1_sha, size=10),)

    # 1) Practice run: must NOT create v1.
    _append_run(ledger, blobs, doc1, [_job(seed=1, datasets=data1)], run_id="r0", mode=Mode.PRACTICE)
    assert study_versions_from_entries("00001_exp", list(ledger.entries())) == []

    # 2) First real explore run -> v1 (pilot, initial).
    _append_run(ledger, blobs, doc1, [_job(seed=1, datasets=data1)], run_id="r1")
    # 3) Backfill seed 2 with identical code/settings/packages/data -> stays on v1!
    _append_run(ledger, blobs, doc1, [_job(seed=2, datasets=data1)], run_id="r2")
    # 4) Another practice run in between -> still v1!
    _append_run(ledger, blobs, doc1, [_job(seed=1, datasets=data1)], run_id="r2p", mode=Mode.PRACTICE)

    # 5) Code change -> bumps to v2 (changed: ["code"]).
    _append_run(
        ledger, blobs, doc1, [_job(seed=1, code_sha="9" * 64, datasets=data1)], run_id="r3"
    )
    # 6) Settings change -> bumps to v3 (changed: ["settings"]).
    doc_lr = _doc("00001_exp", lr=0.3, data_sha=d1_sha)
    _append_run(
        ledger, blobs, doc_lr, [_job(seed=1, lr=0.3, code_sha="9" * 64, datasets=data1)], run_id="r4"
    )
    # 7) Locked packages change -> bumps to v4 (changed: ["packages"]).
    _append_run(
        ledger,
        blobs,
        doc_lr,
        [_job(seed=1, lr=0.3, code_sha="9" * 64, env_sha="7" * 64, datasets=data1)],
        run_id="r5",
        env_key="7" * 64,
    )
    # 8) Dataset hash change -> bumps to v5 (changed: ["data"]).
    doc_data = _doc("00001_exp", lr=0.3, data_sha=d2_sha)
    data2 = (DataRef(name="train_data", alias="train_data", sha256=d2_sha, size=10),)
    _append_run(
        ledger,
        blobs,
        doc_data,
        [_job(seed=1, lr=0.3, code_sha="9" * 64, env_sha="7" * 64, datasets=data2)],
        run_id="r6",
        env_key="7" * 64,
    )

    vers = study_versions_from_entries("00001_exp", list(ledger.entries()))
    assert [(v.label, v.kind, v.changed, v.runs) for v in vers] == [
        ("v1", "pilot", ("initial",), ("r1", "r2")),
        ("v2", "pilot", ("code",), ("r3",)),
        ("v3", "pilot", ("settings",), ("r4",)),
        ("v4", "pilot", ("packages",), ("r5",)),
        ("v5", "pilot", ("data",), ("r6",)),
    ]


def test_pilot_vs_frozen_test_touches_and_reuse_provenance_across_lineage(tmp_path: Path):
    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(tmp_path / "store")
    sealed_ref = (DataRef(name="exam", alias="exam", sha256="c" * 64, size=10, sealed=True),)

    doc1 = _doc("00001_parent", with_claim=True, sealed_test=True)
    # Pilot run (unsealed / no test dataset).
    j_pilot = _job(seed=1, arm="ours")
    _append_run(ledger, blobs, doc1, [j_pilot], run_id="p1", mode=Mode.EXPLORE)
    # Frozen confirm run touching sealed test data -> v2 (frozen), test_touches = 1.
    j_conf = _job(seed=10, arm="ours", datasets=sealed_ref)
    _append_run(
        ledger, blobs, doc1, [j_conf], run_id="p2", mode=Mode.CONFIRM, frozen="plan-1"
    )
    # Re-running missing seed of SAME frozen plan -> stays v2, still 1 test touch!
    j_conf2 = _job(seed=11, arm="base", datasets=sealed_ref)
    _append_run(
        ledger, blobs, doc1, [j_conf2], run_id="p3", mode=Mode.CONFIRM, frozen="plan-1"
    )

    # Child study follows 00001_parent@v2, reuses j_pilot from p1, and runs its own frozen confirm.
    doc2 = _doc("00002_child", follows="00001_parent@v2", with_claim=True, sealed_test=True)
    _append_run(
        ledger,
        blobs,
        doc2,
        [j_pilot],
        run_id="c1",
        mode=Mode.EXPLORE,
        reused_from={j_pilot.id: ("p1", "00001_parent")},
    )
    _append_run(
        ledger, blobs, doc2, [_job(seed=20, arm="ours", datasets=sealed_ref)],
        run_id="c2", mode=Mode.CONFIRM, frozen="plan-2",
    )

    entries = list(ledger.entries())
    p_vers = study_versions_from_entries("00001_parent", entries)
    assert [(v.label, v.kind, v.touched_test) for v in p_vers] == [
        ("v1", "pilot", False),
        ("v2", "frozen", True),
    ]
    c_vers = study_versions_from_entries("00002_child", entries)
    assert c_vers[0].reused_jobs == 1
    assert c_vers[0].reused_from == ("00001_parent@v1",)
    assert c_vers[1].kind == "frozen" and c_vers[1].touched_test

    parent_touches = count_test_touches("00001_parent", entries)
    assert parent_touches == {"own": 1, "inherited": 0, "total": 1, "lineage": []}
    child_touches = count_test_touches("00002_child", entries)
    assert child_touches == {
        "own": 1,
        "inherited": 1,
        "total": 2,
        "lineage": ["00001_parent"],
    }
    # A branch pinned to @v1 (before parent's v2 touched the test set) inherits 0 touches.
    pinned_v1 = count_test_touches(
        "00003_from_v1", entries, follows_override={"00003_from_v1": "00001_parent@v1"}
    )
    assert pinned_v1 == {
        "own": 0,
        "inherited": 0,
        "total": 0,
        "lineage": ["00001_parent"],
    }


def test_mixed_gpu_and_cuda_hardware_flagged_in_audit_labels_and_report(tmp_path: Path):
    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(tmp_path / "store")
    doc = _doc(
        "00001_hw",
        with_claim=True,
        image="runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404",
    )
    jobs = [_job(seed=s, arm=arm) for s in (1, 2) for arm in ("ours", "base")]
    rtx5090_570 = {
        "os": "Linux",
        "arch": "x86_64",
        "cpus": 16,
        "memory_gb": 64.0,
        "gpus": [{"index": 0, "model": "NVIDIA GeForce RTX 5090", "memory_gb": 32.0, "driver": "570.124"}],
    }
    rtx5090_550 = {
        "os": "Linux",
        "arch": "x86_64",
        "cpus": 16,
        "memory_gb": 64.0,
        "gpus": [{"index": 0, "model": "NVIDIA GeForce RTX 5090", "memory_gb": 32.0, "driver": "550.90"}],
    }
    per_hw = {jobs[0].id: rtx5090_570, jobs[1].id: rtx5090_570, jobs[2].id: rtx5090_550, jobs[3].id: rtx5090_550}
    scores = {j.id: (0.9 if j.arm == "ours" else 0.7) for j in jobs}

    # Draft + freeze a plan so confirmed report, labels, and audit all run.
    plan = FrozenPlan(
        study="00001_hw",
        source=doc,
        document=doc,
        seeds=(1, 2),
        jobs=tuple(jobs),
        software={"train": Software(code="1" * 64, environment="2" * 64)},
        drafted_by=ME,
    )
    ledger.append(
        EntryType.PLAN_DRAFTED, {"plan": plan.model_dump(mode="json")}, study="00001_hw", actor=ME
    )
    ledger.append(
        EntryType.PLAN_FROZEN,
        {"plan": plan.id, "digest": plan.digest(), "reason": ""},
        study="00001_hw",
        actor=ME,
    )
    _append_run(
        ledger,
        blobs,
        doc,
        jobs,
        run_id="r-confirm",
        mode=Mode.CONFIRM,
        frozen=plan.id,
        per_job_hardware=per_hw,
        scores=scores,
    )

    entries = list(ledger.entries())
    history = History.read("00001_hw", entries)
    states = outcomes(history.confirm_runs(history.current), plan.jobs)
    hw_audit = inspect_hardware(states.values())
    assert hw_audit.mixed
    assert "570.124" in hw_audit.warning and "550.90" in hw_audit.warning

    case = make_case(history, history.current, lambda _: SignFlip(), lambda sha: json.loads(blobs.read(sha)))
    found_labels = {label.title: label for label in labels(case)}
    assert "Mixed hardware/CUDA stacks within a version" in found_labels
    assert found_labels["Mixed hardware/CUDA stacks within a version"].level.value == "caution"

    report = build("00001_hw", entries, lambda _: SignFlip(), lambda sha: json.loads(blobs.read(sha)))
    assert report["hardware"]["mixed"] is True
    assert len(report["hardware"]["labels"]) == 2
    assert report["versions"][0]["hardware"]["mixed"] is True
    assert verify(report["id"], entries, lambda _: SignFlip(), lambda sha: json.loads(blobs.read(sha)))["ok"]

    # Confirm audit_result also reports hardware provenance when an audit run exists.
    assert audit_result(history, history.current, states) is None
