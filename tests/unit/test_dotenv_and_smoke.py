"""Unit tests for `.env` discovery/parsing, `[smoke]` overrides, budget-shrunk leases, and CPU practice."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from sendit.adapters.cli.smoke import plan_smoke
from sendit.adapters.client import Client, Study
from sendit.adapters.dotenv import (
    env_fingerprint,
    find_dotenv_files,
    load_dotenv,
    parse_dotenv,
    read_dotenv,
    relevant_env,
)
from sendit.adapters.providers.runpod import find_key
from sendit.adapters.secrets import CredentialError, Credentials
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.compiler import Selection
from sendit.application.planning import build_submission
from sendit.application.versions import fingerprint_run
from sendit.domain.ledger import Actor
from sendit.domain.settings import SenditSettings
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target


def test_parse_dotenv_handles_quotes_exports_and_comments():
    raw = """
    # top comment
    PLAIN=abc123
    export EXPORTED=hello_world  # trailing comment
    DOUBLE="quoted \\"val\\"\\nline2" # ignored comment
    SINGLE='literal # not a comment'
    BAD KEY=ignored
    EMPTY=
    """
    parsed = parse_dotenv(raw)
    assert parsed == {
        "PLAIN": "abc123",
        "EXPORTED": "hello_world",
        "DOUBLE": 'quoted "val"\nline2',
        "SINGLE": "literal # not a comment",
        "EMPTY": "",
    }


def test_dotenv_walks_past_experiments_sendit_toml_to_git_root_and_never_overrides_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    outside = tmp_path / ".env"
    outside.write_text("OUTSIDE_SECRET=should_not_load\n")

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".env").write_text("RUNPOD_API_KEY=from-root\nSHARED=root\n")

    exp_ws = repo / "experiments"
    exp_ws.mkdir()
    (exp_ws / "sendit.toml").write_text('owner = "me"\n')
    (exp_ws / ".env").write_text("SHARED=workspace\n")

    exp_dir = exp_ws / "00001_demo"
    exp_dir.mkdir()

    found = find_dotenv_files(exp_dir)
    assert found == [exp_ws / ".env", repo / ".env"]
    merged = read_dotenv(exp_dir)
    assert merged["RUNPOD_API_KEY"] == "from-root"
    assert merged["SHARED"] == "workspace"
    assert "OUTSIDE_SECRET" not in merged

    # Process env always wins over `.env`.
    env = {"RUNPOD_API_KEY": "from-shell"}
    loaded = load_dotenv(exp_dir, environ=env)
    assert env["RUNPOD_API_KEY"] == "from-shell"
    assert env["SHARED"] == "workspace"
    assert loaded == ["SHARED"]

    # Double-hashed fingerprint never contains plaintext secrets.
    settings = SenditSettings.parse({"providers": {"runpod": {"credential": "env:RUNPOD_API_KEY"}}})
    fp = env_fingerprint(settings, start=exp_dir, environ=env)
    assert "from-shell" not in fp and "from-root" not in fp
    assert relevant_env(settings, start=exp_dir, environ={}) == {"RUNPOD_API_KEY": "from-root"}

    # Credentials & Runpod find_key fall back to `.env` and give actionable errors when missing.
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    creds = Credentials(env_root=exp_dir)
    assert creds.resolve("env:RUNPOD_API_KEY") == "from-root"
    assert find_key(start=exp_dir) == "from-root"

    with pytest.raises(CredentialError, match=r"\.env"):
        creds.resolve("env:NON_EXISTENT_PROVIDER_KEY")


def test_local_cpu_practice_relaxes_gpus_while_smoke_and_cloud_keep_gpus(tmp_path: Path):
    pkg = tmp_path / "src/demo"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "run.py").write_text("def run(ctx):\n    return {'ok': 1}\n")

    doc = StudyDocument.parse(
        {
            "study": {"name": "gpu-study", "entrypoint": "demo.run:run"},
            "code": {"root": "src", "include": ["demo"]},
            "params": {"d_model": 256, "steps": 1000},
            "practice": {"seeds": [1], "params": {"d_model": 32, "steps": 2}},
            "smoke": {"seeds": [1], "params": {"d_model": 256, "steps": 5}},
            "stages": [
                {
                    "name": "train",
                    "resources": {"gpus": 1, "vram_gb": 20.0, "max_jobs_per_gpu": 2, "cpus": 4},
                    "timeout": "1h",
                },
                {
                    "name": "verify",
                    "needs": ["train"],
                    "resources": {"gpus": 1, "cpus": 2},
                    "timeout": "30m",
                },
            ],
            "arms": [{"name": "slot", "params": {"x": 1}}, {"name": "lfu", "params": {"x": 2}}],
        }
    )
    blobs = LocalBlobStore(tmp_path / "store")
    actor = Actor(name="tester")

    # 1) Local CPU --practice relaxes GPUs to 0 so laptop verification works without CUDA.
    local_practice = build_submission(
        doc,
        tmp_path,
        Target.parse({"backend": "local"}),
        Selection(mode=Mode.PRACTICE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=actor,
        request_id="r-local-practice",
    )
    assert all(job.resources.gpus == 0 and job.resources.vram_gb is None for job in local_practice.plan.jobs)

    # 2) Cloud target (and smoke) keeps strict GPU requirements.
    runpod_target = Target.parse(
        {
            "backend": "runpod",
            "nodes": 2,
            "node": {"gpu": "A100", "gpus": 1},
            "lease": {"length": "2h", "max_budget_usd": 20.0, "max_hourly_usd_per_node": 2.0},
        }
    )
    cloud_smoke = build_submission(
        doc,
        tmp_path,
        runpod_target,
        Selection(mode=Mode.PRACTICE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=actor,
        request_id="r-cloud-smoke",
        purpose="smoke",
    )
    assert all(job.resources.gpus == 1 for job in cloud_smoke.plan.jobs)

    # 3) plan_smoke uses `[smoke]` overrides, picks arms[:1], shrinks lease & stage timeouts cleanly.
    captured: dict[str, Any] = {}

    class _FakeClient(Client):
        def __init__(self) -> None:
            pass

        def plan(self, study, target, selection, *, max_usd=None, request_id=None, **more):
            captured["study"] = study
            captured["target"] = target
            captured["selection"] = selection
            captured["max_usd"] = max_usd
            captured["more"] = more
            return  # type: ignore[return-value]

    study_obj = Study(tmp_path / "study.toml", tmp_path, doc)
    plan_smoke(_FakeClient(), study_obj, runpod_target, max_usd=1.0)
    assert captured["selection"].arms == ("slot",)
    assert captured["study"].document.practice.params == {"d_model": 256, "steps": 5}
    # $1 at $2/h = 1800s lease; 2 stages -> timeout capped cleanly inside the shrunk lease.
    shrunk_lease = captured["target"].lease
    assert shrunk_lease.length == 1800 and shrunk_lease.max_budget_usd == 1.0
    total_timeouts = sum(stage.timeout for stage in captured["study"].document.stages)
    assert total_timeouts <= shrunk_lease.length

    # Budget too small for even 1 minute raises a clear error.
    with pytest.raises(ValueError, match="cannot afford 1 minute"):
        plan_smoke(_FakeClient(), study_obj, runpod_target, max_usd=0.01)

    # Changing `[smoke]` does NOT change the scientific version fingerprint of real runs.
    doc_other_smoke = doc.model_copy(
        update={"smoke": doc.smoke.model_copy(update={"params": {"d_model": 256, "steps": 12}})}
    )
    from sendit.application.state import RunState
    from sendit.domain.ledger import Entry, EntryType

    def fake_run(d: StudyDocument) -> RunState:
        sub = build_submission(
            d,
            tmp_path,
            Target.parse({"backend": "local"}),
            Selection(mode=Mode.EXPLORE, seeds=(1,)),
            blobs=blobs,
            python=(sys.executable,),
            actor=actor,
            request_id="r-fp",
        )
        entry = Entry(
            seq=1,
            time=1.0,
            type=EntryType.RUN_SUBMITTED,
            study=d.study.name,
            run="r1",
            actor=actor,
            data={"submission": sub.model_dump(mode="json")},
            prev="0" * 64,
            hash="1" * 64,
        )
        return RunState.begin(entry)

    assert fingerprint_run(fake_run(doc)) == fingerprint_run(fake_run(doc_other_smoke))


def test_coordinator_lease_shrinks_length_to_fit_max_usd_cap(tmp_path: Path):
    """RunKeeper._lease() caps both max_budget_usd and lease.length when max_usd is tighter."""
    from sendit.adapters.ledger.sqlite import SqliteLedger
    from sendit.adapters.secrets import MemoryVault, SealedFiles
    from sendit.adapters.storage.local import LocalBlobStore
    from sendit.application.coordinator import CompiledPrograms, RunKeeper, Settings, Tools
    from sendit.application.state import RunState
    from sendit.domain.ledger import Entry, EntryType

    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'loss': 0.1}\n")
    doc = StudyDocument.parse(
        {
            "study": {"name": "cap-test", "entrypoint": "pkg.run:run"},
            "code": {"root": "src", "include": ["pkg"]},
            "matrix": {"seeds": [1]},
            "stages": [{"name": "train", "resources": {"gpus": 1}, "timeout": "10m"}],
        }
    )
    target = Target.parse(
        {
            "backend": "runpod",
            "nodes": 1,
            "node": {"gpu": "A100", "gpus": 1},
            "lease": {"length": "2h", "max_budget_usd": 20.0, "max_hourly_usd_per_node": 2.0},
        }
    )
    actor = Actor(kind="user", name="tester")
    blobs = LocalBlobStore(tmp_path / "store")
    sub = build_submission(
        doc,
        tmp_path,
        target,
        Selection(mode=Mode.PRACTICE, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=actor,
        request_id="r-cap",
        max_usd=1.0,
    )
    entry = Entry(
        seq=1,
        time=1.0,
        type=EntryType.RUN_SUBMITTED,
        study="cap-test",
        run="r1",
        actor=actor,
        data={"submission": sub.model_dump(mode="json")},
        prev="0" * 64,
        hash="1" * 64,
    )
    class _StubProvider:
        def protections(self, _target: Target) -> Any:
            from sendit.ports.nodes import Protections

            return Protections(paid=True, provider_timer=False, shared_store=False)

    ledger = SqliteLedger(tmp_path / "ledger.db")
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=None,  # type: ignore[arg-type]
        relay=None,  # type: ignore[arg-type]
        provider=lambda _t: _StubProvider(),  # type: ignore[arg-type]
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    keeper = RunKeeper(
        RunState.begin(entry),
        tools,
        Settings(owner="test"),
        epoch=1,
        programs=CompiledPrograms(blobs, 60.0),
    )
    try:
        shrunk = keeper._lease()
        assert shrunk is not None
        assert shrunk.max_budget_usd == 1.0
        assert shrunk.length == 1800  # $1.00 / ($2.00/h) = 30 min = 1800s
    finally:
        keeper._pool.shutdown(wait=False)


def test_stage_params_deduplicates_shared_upstream_stage_across_arms(tmp_path: Path):
    """A stage with explicit `params = [...]` shares one cached job across arms with identical values."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'ok': 1.0}\n")

    raw_doc: dict[str, Any] = {
        "study": {"name": "shared-p1", "entrypoint": "pkg.run:run"},
        "code": {"root": "src", "include": ["pkg"]},
        "params": {"es_gens": 100, "tf_lr": 0.003},
        "matrix": {"seeds": [1, 2]},
        "stages": [
            {
                "name": "phase1",
                "params": ["phase1_kind", "es_gens"],
                "outputs": [{"name": "theta", "path": "theta.npz"}],
                "resources": {"gpus": 1},
            },
            {
                "name": "train",
                "inputs": ["phase1.theta"],
                "resources": {"gpus": 1},
            },
        ],
        "arms": [
            {"name": "slot_diff", "params": {"arm": "slot_diff", "phase1_kind": "slot_stable"}},
            {"name": "slot_stepdiff", "params": {"arm": "slot_stepdiff", "phase1_kind": "slot_stable"}},
            {"name": "slot_sg", "params": {"arm": "slot_sg", "phase1_kind": "slot_stable"}},
            {"name": "slot_chaotic", "params": {"arm": "slot_chaotic", "phase1_kind": "slot_chaotic"}},
        ],
    }
    doc = StudyDocument.parse(raw_doc)
    blobs = LocalBlobStore(tmp_path / "store")
    target = Target.parse({"backend": "local"})
    actor = Actor(kind="user", name="tester")

    sub1 = build_submission(
        doc,
        tmp_path,
        target,
        Selection(mode=Mode.EXPLORE),
        blobs=blobs,
        python=(sys.executable,),
        actor=actor,
        request_id="r-shared-1",
    )
    p1_jobs = [j for j in sub1.plan.jobs if j.stage == "phase1"]
    tr_jobs = [j for j in sub1.plan.jobs if j.stage == "train"]
    # 2 seeds x 2 unique phase1_kinds (slot_stable + slot_chaotic) = 4 phase1 jobs (NOT 8!)
    assert len(p1_jobs) == 4
    assert len(tr_jobs) == 8
    # All 3 slot_stable arms on seed 1 point to the EXACT SAME phase1 parent job ID!
    seed1_stable_parents = {
        j.parents[0].job_id
        for j in tr_jobs
        if j.seed == 1 and j.arm in ("slot_diff", "slot_stepdiff", "slot_sg")
    }
    assert len(seed1_stable_parents) == 1
    seed1_chaotic_parent = next(
        j.parents[0].job_id for j in tr_jobs if j.seed == 1 and j.arm == "slot_chaotic"
    )
    assert seed1_chaotic_parent not in seed1_stable_parents

    # Changing a downstream Phase-2 param (`tf_lr`) leaves every `phase1` job ID 100% identical (cache hit!).
    doc2 = StudyDocument.parse({**raw_doc, "params": {"es_gens": 100, "tf_lr": 0.001}})
    sub2 = build_submission(
        doc2,
        tmp_path,
        target,
        Selection(mode=Mode.EXPLORE),
        blobs=blobs,
        python=(sys.executable,),
        actor=actor,
        request_id="r-shared-2",
    )
    assert {j.id for j in sub2.plan.jobs if j.stage == "phase1"} == {j.id for j in p1_jobs}
    assert {j.id for j in sub2.plan.jobs if j.stage == "train"} != {j.id for j in tr_jobs}
