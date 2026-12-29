"""Regression tests for workflow optimizations, with no network or paid resources."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sendit.adapters import images
from sendit.adapters.base_images import RUNPOD
from sendit.adapters.cli import catalog
from sendit.adapters.cli.app import run
from sendit.adapters.cli.evidence import Checks, Journal, check, export
from sendit.adapters.cli.pipeline import allocations, finished, resize
from sendit.adapters.cli.profile import summarize
from sendit.adapters.client import NotReadyError, Study
from sendit.adapters.environments import inspect_environment
from sendit.application import versions
from sendit.application.bundling import environment_digest, file_sha256
from sendit.application.history import History
from sendit.application.profiling import profile_run, split_time
from sendit.application.state import NodeInfo
from sendit.application.views import node_view
from sendit.domain.jobs import JobKind
from sendit.domain.ledger import EntryType
from sendit.domain.study import Environment
from sendit.domain.target import Target

BASE = "runpod/pytorch@sha256:" + "1" * 64
BAKED = "registry.example/test@sha256:" + "2" * 64
GPU = Target.parse(
    {
        "backend": "runpod",
        "node": {"gpu": "A100", "gpus": 1},
        "lease": {"length": 4500, "max_hourly_usd_per_node": 2.5, "max_budget_usd": 3.25},
    }
)


def test_one_snapshot_per_list_even_when_filtered(tmp_path, monkeypatch, capsys):
    for i, tag, parent in [(1, "X", 2), (2, "Y", 1)]:
        folder = tmp_path / f"{i:05}_study"
        folder.mkdir()
        (folder / "study.toml").write_text(
            f'[study]\nname = "{folder.name}"\ntags = ["{tag}"]\nfollows = "{parent:05}_study@v1"'
        )
    snapshot = Mock(return_value=[])
    read = Mock(wraps=History.read)
    summaries = Mock(wraps=versions.study_versions)
    monkeypatch.setattr(catalog, "_ledger_entries", snapshot)
    monkeypatch.setattr(History, "read", read)
    monkeypatch.setattr(versions, "study_versions", summaries)
    assert run(["list", "--json", "--in", str(tmp_path), "--tag", " x "]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["number"] for r in rows] == ["00001"]
    assert rows[0]["test_touches"]["lineage"] == ["00002_study"]
    assert "00002_study" in (tmp_path / "INDEX.md").read_text()
    assert (snapshot.call_count, read.call_count, summaries.call_count) == (1, 2, 4)
    (tmp_path / "00003_new").mkdir()
    assert len(catalog.collect_catalog(tmp_path)) == 3
    assert (snapshot.call_count, read.call_count) == (2, 5)


def _locked(project):
    project.write('[environment]\nlock = "requirements.lock"\n')
    path = project.root / "requirements.lock"
    path.write_text("example==1.0\n")
    return path


def test_automatic_reuse_is_exact_and_optional(project, monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("SENDIT_HOME", str(home))
    lock = _locked(project)
    doc = project.document()
    sibling = tmp_path / "00002_repeat"
    sibling.mkdir()
    (sibling / "study.toml").write_bytes(project.study.read_bytes())
    (sibling / lock.name).write_bytes(lock.read_bytes())

    def inspect(**kw):
        return inspect_environment(project.root, tmp_path, doc, GPU, **kw)

    lookup = Mock(side_effect=lambda image: BASE if image == RUNPOD else BAKED)
    monkeypatch.setattr(images, "find_digest", lookup)
    info = inspect()
    assert info["matching_locks"] == 1 and info["base_image"] == RUNPOD
    assert info["candidate_count"] == 0
    cold_env = doc.environment.model_copy(update={"image": BASE})
    cold = inspect_environment(
        project.root, tmp_path, doc.model_copy(update={"environment": cold_env}), GPU
    )
    assert cold["base_digest"] == BASE and cold["env_hash"]
    lookup.assert_not_called()
    baked = doc.model_copy(
        update={"environment": doc.environment.model_copy(update={"image": RUNPOD})}
    )
    images.bake_image(project.root, baked, "registry.example/test", home_root=home)
    hit = inspect()
    assert hit["selected"] == BAKED and hit["candidate_count"] == 1
    assert hit["env_hash"] == cold["env_hash"]
    assert inspect(automatic=False)["selected"] is None
    assert not doc.environment.baked_image
    env = doc.environment.model_copy(update={"baked_image": BAKED})
    assert environment_digest(env, project.root) != environment_digest(
        doc.environment, project.root
    )
    assert (
        inspect_environment(
            project.root, tmp_path, doc.model_copy(update={"environment": env}), GPU
        )["selected"]
        is None
    )
    lookup.side_effect = lambda image: BASE if image == RUNPOD else None
    assert "registry digest" in inspect()["reason"]
    lookup.side_effect = lambda image: BASE.replace("1", "3") if image == RUNPOD else BAKED
    assert "base" in inspect()["reason"]
    lookup.side_effect = lambda image: BASE if image == RUNPOD else BAKED
    record = images.load_baked_images(home)[0]
    for change in (
        {"platform": "linux/arm64"},
        {"published": False},
        {"python": "3.11"},
        {"baked_image": "repo:tag"},
    ):
        images.record_baked_image(home, record | change)
        assert not inspect()["selected"]
    images.record_baked_image(home, record)
    lock.write_text("example==2\n")
    assert "lock changed" in inspect()["reason"]


def test_target_bake_dry_run_resolves_default(project, tmp_path, monkeypatch, capsys):
    _locked(project)
    monkeypatch.chdir(project.root)
    monkeypatch.setenv("SENDIT_HOME", str(tmp_path / "isolated"))
    (project.root / "target.toml").write_text('backend="runpod"')
    monkeypatch.setattr(images, "find_digest", lambda x: BASE if x == RUNPOD else None)
    assert (
        run(
            [
                "image",
                "bake",
                "--target",
                "target.toml",
                "--dry-run",
                "--no-push",
                "--registry",
                "test/repo",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["base_image"] == BASE
    assert "COPY requirements.lock ./" in result["dockerfile"]
    assert not images.load_baked_images(tmp_path / "isolated")


def test_uv_key_depends_on_both_inputs_and_platform(tmp_path):
    lock = tmp_path / "uv.lock"
    lock.write_text("locked")
    metadata = tmp_path / "pyproject.toml"
    metadata.write_text("one")
    original = images.bake_key(BASE, "3.12", lock, "linux/amd64")
    assert images.bake_key(BASE, "3.12", lock, "linux/arm64") != original
    metadata.write_text("two")
    assert images.bake_key(BASE, "3.12", lock, "linux/amd64") != original


def test_machine_progress_and_budget():
    node = NodeInfo("worker", 10, 2.5)
    assert node_view(node, 15)["startup_phase"] == "provisioning"
    node.connected_at = 16
    view = node_view(node, 30)
    assert (view["startup_phase"], view["phase_seconds"]) == ("preparing", 14)
    assert allocations(GPU, 5, 1.65) == (1.65, 3.25)
    assert allocations(GPU, 5, None) == (1.875, 3.125)
    for limit in (None, 0, -1, 3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            allocations(GPU, limit, None)
    with pytest.raises(NotReadyError):
        allocations(GPU, 5, 2.01)


def test_measured_sizing_preserves_stricter_values(project):
    project.edit(
        'name = "train"', 'name = "train"\nresources = {gpus=1, vram_gb=16, max_jobs_per_gpu=2}'
    )
    study = Study.load(project.study)
    updated = resize(study, {"stages": {"train": {"vram_gb": 20, "max_jobs_per_gpu": 3}}})
    assert updated.document.stages[0].resources.vram_gb == 20
    assert updated.document.stages[0].resources.max_jobs_per_gpu == 2
    assert updated.document.stages[1] == study.document.stages[1]
    assert Study.load(project.study) == study


@pytest.mark.parametrize(
    "change",
    [
        {"active": True},
        {"outcome": "failed"},
        {"machines": [{"status": "retired"}]},
        {"scores_hidden": True},
        {"mode": "confirm"},
    ],
)
def test_release_and_confirmation_guards(tmp_path, change):
    journal = Journal(tmp_path)
    status = dict(
        run="r1",
        active=False,
        outcome="done",
        machines=[{"status": "released"}],
        scores_hidden=False,
        mode="explore",
        spent_usd=1,
    )
    with pytest.raises(NotReadyError):
        finished(journal, status | change)


def test_verifier_rejects_modified_inputs_and_timeout(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    data = folder / "output"
    data.write_text("old")
    digest = {"output": file_sha256(data)}
    for script in ["import time; time.sleep(5)", f"open({str(data)!r},'w').write('new')"]:
        receipt = Journal(tmp_path)
        timeout = 0.1 if "sleep" in script else 5
        checks = Checks(timeout=timeout, verify=[sys.executable, "-c", script])
        with pytest.raises(ValueError):
            check("verify", checks, receipt, "r1", folder, digest)
        assert json.loads(receipt.path.read_text())["phases"][-1]["status"] == "failed"


@pytest.mark.parametrize("path", ["../outside", "/absolute", "corrupt"])
def test_reject_bad_artifacts(tmp_path, path):
    client = Mock()
    client.call.return_value = {
        "run": "r1",
        "files": [dict(stored=True, job="train", path=path, sha256="a" * 64)],
    }
    client.connection.files.fetch.side_effect = lambda _, dest: dest.write_text("bad")
    with pytest.raises(ValueError):
        export(client, Journal(tmp_path), "r1")
    assert not (tmp_path / "outside").exists()


def test_machine_overlap_retries_and_coverage():
    assert split_time(0, 10, [(1, 6, "training"), (4, 9, "evaluation")]) == {
        "training": 4,
        "evaluation": 4,
        "unclassified": 2,
    }
    node = NodeInfo("cpu", 0, 36, boot_seconds=2, prepare_seconds=3, released_at=20)
    job = SimpleNamespace(job=SimpleNamespace(kind=JobKind.EXPERIMENT, stage="train"))
    run_state = SimpleNamespace(
        id="r",
        jobs={"j": job},
        submitted_at=0,
        finished_at=20,
        outcome="done",
        document=SimpleNamespace(environment=Environment(), study=SimpleNamespace(name="toy")),
        nodes={"cpu": node},
        target=GPU,
        spent=lambda _: 0.2,
        submission=SimpleNamespace(environment=None),
    )

    def entry(t, kind, transfer=0):
        return SimpleNamespace(
            time=t,
            type=kind,
            data={
                "job_id": "j",
                "places": [{"node": "cpu"}],
                "usage": {"artifact_seconds": transfer},
            },
        )

    events = [
        entry(5, EntryType.ATTEMPT_STARTED),
        entry(7, EntryType.ATTEMPT_FAILED),
        entry(9, EntryType.ATTEMPT_STARTED),
        entry(19, EntryType.JOB_DONE, 1),
    ]
    report = summarize([profile_run(run_state, events, 22)])
    phases = report["phases"]
    assert phases["training"]["seconds"] == 11
    assert phases["unclassified"]["seconds"] == 3
    assert phases["artifact_transfer"]["usd"] == pytest.approx(0.01)
    assert sum(p["usd"] for p in phases.values()) == pytest.approx(report["spent_usd"])
    assert phases["verification"]["samples"] == 0


@pytest.mark.parametrize("scenario", ["success", "no_approval", "overrun", "drift", "no_release"])
def test_paid_pipeline_reservations_and_guards(project, monkeypatch, scenario):
    """Use the production planner and local blob store with a scripted coordinator."""
    from sendit.adapters.cli import doctor
    from sendit.adapters.cli.pipeline import pipeline
    from sendit.adapters.client import Client
    from sendit.adapters.storage.local import LocalBlobStore

    monkeypatch.chdir(project.root)
    monkeypatch.setattr(doctor, "examine", lambda *a, **kw: [{"name": "target", "ok": True}])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    study = Study.load(project.study)
    client = Client()
    connection = SimpleNamespace(
        close=Mock(),
        files=LocalBlobStore(project.root / "store"),
        local=False,
        hello={
            "you": {"name": "test"},
            "warnings": [],
            "targets": {"gpu": GPU.model_dump(mode="json")},
        },
    )
    monkeypatch.setattr("sendit.adapters.client.connect", lambda settings: connection)
    statuses = {}
    submitted = []

    def respond(operation, **kwargs):
        if operation == "reusable":
            return []
        if operation == "offers":
            return {
                "offers": [],
                "problem": "",
                "protections": {
                    "paid": kwargs["target"]["backend"] == "runpod",
                    "provider_timer": True,
                },
            }
        if operation == "submit":
            job = kwargs["submission"]
            submitted.append(job)
            run_id = f"r{len(submitted)}"
            smoke = job["purpose"] == "smoke"
            statuses[run_id] = dict(
                study="tiny",
                run=run_id,
                active=False,
                outcome="done",
                mode=job["mode"],
                purpose=job["purpose"],
                machines=[
                    {"status": "ready" if smoke and scenario == "no_release" else "released"}
                ],
                jobs={"total": 1, "done": 1},
                job_list=[],
                budget_usd=None,
                note="",
                scores_hidden=False,
                spent_usd=2.1 if smoke and scenario == "overrun" else 0,
            )
            return {"run": run_id}
        if operation == "status":
            return statuses[kwargs["run"]]
        if operation == "files":
            if scenario == "drift":
                project.edit("bonus = 1\n", "bonus = 2\n")
            record = client.connection.files.put_bytes(b"{}")
            return {
                "run": kwargs["run"],
                "files": [dict(stored=True, job="train", path="record.json", sha256=record.sha256)],
            }
        raise AssertionError(operation)

    monkeypatch.setattr(client, "call", respond)
    monkeypatch.setattr(client, "follow", lambda run: iter([statuses[run]]))
    receipt = Journal(project.root)
    consent = Mock()

    def invoke():
        pipeline(
            client,
            study,
            "gpu",
            Checks(smoke_usd=1.65),
            receipt,
            limit=5,
            approve_smoke=scenario != "no_approval",
            verify_run=None,
            no_cache=False,
            consent=consent,
        )

    if scenario == "success":
        invoke()
        assert [s["max_usd"] for s in submitted] == [None, 1.65, 3.25]
        assert sum(s["max_usd"] or 0 for s in submitted) <= 5
        assert consent.call_count == 2
        assert receipt.data["decision"] == "unassessed"
    else:
        with pytest.raises(NotReadyError):
            invoke()
        assert len(submitted) == (1 if scenario == "no_approval" else 2)
        assert all(s["mode"] == "practice" for s in submitted)


def test_baker_refuses_credential_urls_before_registry_requests(project):
    lock = _locked(project)
    lock.write_text("--index-url https://name:example.invalid@registry.example/simple")
    doc = project.document()
    doc = doc.model_copy(update={"environment": doc.environment.model_copy(update={"image": BASE})})
    lookup = Mock()
    with pytest.raises(ValueError, match="credentials"):
        images.bake_image(project.root, doc, "registry.example/test", lookup=lookup)
    lookup.assert_not_called()


def test_fresh_install_and_configured_reuse_are_distinct():
    node = NodeInfo("gpu", 0, 3.6, boot_seconds=3, prepare_seconds=5, released_at=20)
    state = SimpleNamespace(
        id="r",
        jobs={},
        submitted_at=0,
        finished_at=20,
        outcome="done",
        document=SimpleNamespace(environment=Environment(), study=SimpleNamespace(name="toy")),
        nodes={"gpu": node},
        target=GPU,
        spent=lambda _: 0.02,
        submission=SimpleNamespace(environment=SimpleNamespace(lock_sha256="c" * 64)),
    )
    first = profile_run(state, [], 20)
    state.document.environment = Environment(baked_image=BAKED)
    node.prepare_seconds = 1
    second = profile_run(state, [], 20)
    groups = summarize([first, second])["startup_groups"]
    assert [(g["baked"], g["mean_seconds"]) for g in groups] == [(False, 8), (True, 4)]


def test_standalone_work_is_counted_once(project):
    import time

    from sendit.adapters.cli.profile import add_local, record_time
    from sendit.application.profiling import empty_phases

    record_time(project.root, "r1", "export", time.monotonic() - 5)
    paths = list(project.root.glob("exports/workflows/timings/*.json"))
    row = {"run": "r1", "phases": empty_phases()}
    assert add_local([row], paths + paths) == 0
    assert row["phases"]["artifact_transfer"]["seconds"] == pytest.approx(5, abs=0.5)
