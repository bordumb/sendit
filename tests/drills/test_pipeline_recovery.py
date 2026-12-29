"""Resume only freshly evidenced smoke jobs. Never rent a machine in this drill."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
from test_resource_report import GATE, TARGET, DryClient
from test_versions_cli import ask
from test_versions_cli import repo as repo

from sendit.adapters.cli import pipeline, recovery
from sendit.adapters.cli.evidence import Checks, Journal
from sendit.adapters.client import NotReadyError, Study
from sendit.domain.primitives import canonical_digest


def test_fix_failed_verifier_and_resume_exactly_once(repo, capsys, monkeypatch):
    code, made = ask(capsys, "new", "recover")
    assert code == 0
    monkeypatch.chdir(made["folder"])
    script = Path("verify.py")
    script.write_text("assert 2 + 2 == 5")
    Path("pipeline.toml").write_text(f'verify = ["{sys.executable}", "verify.py", "{{artifacts}}"]')
    command = ("pipeline", "--config", "pipeline.toml", "--approve-smoke")
    code, result = ask(capsys, *command)
    assert code == 3 and "verify exited" in result["error"]["message"], result
    [receipt] = Path("exports/workflows").glob("*/receipt.json")
    old = receipt.read_bytes()
    data = json.loads(old)
    run = data["runs"]["smoke"]
    resume = (*command, "--resume-smoke", str(receipt))
    script.write_text(
        "from pathlib import Path\nimport sys\nassert len(list(Path(sys.argv[1]).rglob('record.json'))) == 2"
    )
    code, result = ask(capsys, *resume)
    assert code == 3 and "--allow-verifier-change" in result["error"]["message"], result

    # The old export is never the source for the new check.
    record = next((receipt.parent / run).rglob("record.json"))
    record.chmod(0o600)
    record.write_text("broken")
    code, result = ask(capsys, *resume, "--allow-verifier-change")
    assert code == 0, result
    assert result["recovery"]["sha256"] == hashlib.sha256(old).hexdigest()
    assert result["recovery"]["verifier_changed"]
    assert result["runs"] == dict(data["runs"], main=result["runs"]["main"])
    assert result["runs"]["main"].startswith("r3-")
    assert receipt.read_bytes() == old
    assert (
        Path(result["receipt"]).parent / record.relative_to(receipt.parent)
    ).read_text() != "broken"
    assert [p["status"] for p in result["phases"] if p["name"] == "verify"] == ["passed"]
    code, result = ask(capsys, *resume, "--allow-verifier-change")
    assert code == 3 and "superseded" in result["error"]["message"], result


class Scripted(DryClient):
    """A coordinator with mutable status and a mock price, no provider."""

    def __init__(self, root):
        super().__init__(root)
        self.history = {}
        self.price = 6.0
        self.busy = False
        self.cached = False
        self.corrupt = False

    def call(self, operation, **args):
        if operation == "runs":
            if args.get("status"):
                return [{"active": True}] if self.busy else []
            return list(reversed(self.history.values()))[: args["limit"]]
        if operation == "reusable" and self.cached:
            return args["ids"]
        result = super().call(operation, **args)
        if operation == "offers":
            result["protections"]["provider_timer"] = True
            result["offers"] = [dict(stock="high", hourly_usd=self.price, gpus=1, shape=None)]
        if operation == "files" and self.corrupt:
            result["files"][0]["sha256"] = self.dry.files.put_bytes(b"tampered").sha256
        return result

    def submit(self, submission, secrets=None):
        sub = submission
        run = "r" + str(len(self.submitted) + 1)
        self.submitted[run] = sub
        self.history[run] = dict(
            run=run,
            study=sub.document.study.name,
            request_id=sub.request_id,
            active=False,
            outcome="done",
            mode=sub.mode.value,
            purpose=sub.purpose,
            machines=[
                self.machine
                | dict(
                    released_at=30,
                    runtime=dict(
                        source="installed", lock_sha256=sub.environment.lock_sha256, python="3.12"
                    ),
                )
            ],
            jobs={"total": len(sub.plan.jobs)},
            budget_usd=sub.max_usd,
            note="",
            scores_hidden=False,
            spent_usd=0.35 if sub.target.lease else 0,
            finished_at=30,
            reused=0,
            target=sub.target.model_dump(mode="json", exclude_defaults=True),
            job_list=[
                dict(
                    key=j.key,
                    id=j.id,
                    status="done",
                    reused=False,
                    stage=j.stage,
                    attempt=1,
                    resumed_from=None,
                    resources=j.resources.model_dump(),
                    transfers=self.transfers,
                    usage=dict(peak_gpu_gb=1, seconds=10, artifact_seconds=1, gpu_percent=50),
                )
                for j in sub.plan.jobs
            ],
        )
        return run

    def follow(self, run, **kwargs):
        return iter([self.status(run)])

    def status(self, run=""):
        return self.history[run]


@pytest.fixture
def failed(project, monkeypatch):
    monkeypatch.chdir(project.root)
    monkeypatch.setattr(pipeline.doctor, "examine", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline.catalog, "refresh_index", lambda _: None)
    project.study.write_text(
        project.study.read_text().split("[[stages]]")[0]
        + """
[environment]
lock = "requirements.lock"
[[stages]]
name = "train"
timeout = 60
resources = { gpus = 1 }
"""
    )
    Path("requirements.lock").write_text("# pinned")
    Path("target.toml").write_text(TARGET)
    Path("gate.py").write_text(
        GATE + "\n(work / 'resource-report.json').write_text(json.dumps(report))"
    )
    Path("verify.py").write_text("from pathlib import Path\nassert Path('ready').is_file()")
    checks = Checks(
        version="fixture-1",
        auto_size=True,
        smoke_usd=1,
        reduced_smoke=True,
        verify=[sys.executable, "verify.py"],
        smoke_gate=[sys.executable, "gate.py", "{work}", "{run}"],
    )
    client = Scripted(project.root)
    consent = []

    def invoke(journal, resume, limit=3.0, **kw):
        pipeline.pipeline(
            client,
            Study.load(project.study),
            "target.toml",
            checks,
            journal,
            limit=limit,
            approve_smoke=True,
            verify_run=None,
            no_cache=False,
            consent=lambda r: consent.append(r.submission.max_usd),
            resume_smoke=resume,
            **kw,
        )
        return journal.data

    original = Journal(project.root)
    with pytest.raises(NotReadyError, match="verify exited"):
        invoke(original, None)
    assert consent == [1.0]
    Path("ready").touch()

    def resume(**kw):
        return invoke(Journal(project.root), original.path, **kw)

    return original, client, consent, resume


@pytest.mark.parametrize(("limit", "expected"), [(100, 2), (2.5, 1.5)])
def test_resume_recomputes_reduced_evidence_and_renews_consent(failed, limit, expected):
    receipt, client, consent, resume = failed
    data = resume(limit=limit)
    assert consent == [1, expected]
    assert data["budget"] == dict(limit=min(3, limit), smoke=1, main=expected, spent_usd=0.35)
    assert data["resource_request"]["run"] == "r2"
    assert data["resource_report"]["coverage"] == "passed"
    assert data["resource_request"]["workflow"] != receipt.folder.name
    assert client.submitted["r3"].request_id == canonical_digest(
        ["pipeline-main", client.submitted["r2"].request_id]
    )
    assert len(client.submitted) == 3


@pytest.mark.parametrize(
    "case",
    [
        "attempt",
        "resumed",
        "reused",
        "wrong_id",
        "failed",
        "wrong_request",
        "hidden",
        "unreleased",
        "missing_machines",
        "runtime",
        "price",
        "no_price",
        "superseded",
        "active",
        "cached",
        "tampered",
        "target",
        "main_inputs",
        "source",
        "lock",
        "gate",
        "overrun",
        "lost_release",
        "prior_main",
        "budget",
        "wrong_study",
        "no_cache",
    ],
)
def test_invalid_recovery_stops_before_main(failed, case, project):
    original, client, consent, resume = failed
    status = client.history["r2"]
    job = status["job_list"][0]
    machine = status["machines"][0]
    match case:
        case "attempt":
            job["attempt"] = 2
        case "resumed":
            job["resumed_from"] = 0
        case "reused":
            job["reused"] = True
        case "wrong_id":
            job["id"] = "x"
        case "failed":
            status["outcome"] = "failed"
        case "wrong_request":
            status["request_id"] = "other"
        case "hidden":
            status["scores_hidden"] = True
        case "wrong_study":
            status["study"] = "another"
        case "unreleased":
            machine["released_at"] = None
        case "missing_machines":
            status["machines"] = []
        case "runtime":
            machine["runtime"]["python"] = "3.13"
        case "price":
            client.price = 7
        case "no_price":
            client.price = None
        case "superseded":
            client.history["r3"] = {"run": "r3"}
        case "active":
            client.busy = True
        case "cached":
            client.cached = True
        case "tampered":
            client.corrupt = True
        case "target":
            Path("target.toml").write_text(TARGET.replace("T4", "A100"))
        case "main_inputs":
            project.edit("seeds = [1, 2]", "seeds = [1, 3]")
        case "source":
            project.runner.write_text(project.runner.read_text() + "\n# changed")
        case "lock":
            Path("requirements.lock").write_text("# other")
        case "gate":
            Path("gate.py").write_text("raise SystemExit(0)")
        case "overrun":
            status["spent_usd"] = 1.01
        case "lost_release":
            original.data["phases"][7]["status"] = "failed"
        case "prior_main":
            original.data["phases"].append(dict(name="main", status="running"))
        case "budget":
            original.data["budget"]["limit"] = 100
        case "no_cache":
            original.data["smoke_binding"]["no_cache"] = True
    original.save()
    with pytest.raises(NotReadyError):
        resume(allow_verifier_change=True)
    assert len(client.submitted) == 2
    assert consent == [1]


def test_limit_and_concurrent_recovery(failed):
    original, client, consent, resume = failed
    with pytest.raises(NotReadyError, match="reserve"):
        resume(limit=1.5)
    with recovery.exclusive(original, None), pytest.raises(NotReadyError, match="still running"):
        resume()
    assert consent == [1] and len(client.submitted) == 2


def test_resume_after_release_before_export_ignores_transient_counters(failed):
    original, client, _, resume = failed
    original.data["phases"] = original.data["phases"][:8]
    original.save()
    client.history["r2"]["machines"][0]["live"] = {"gpu_percent": 10}
    data = resume()
    assert data["runs"] == {"practice": "r1", "smoke": "r2", "main": "r3"}
    assert data["recovery"]["verifier_changed"] is False


def test_untrusted_receipt_cannot_supply_hooks_or_change_the_plan(failed):
    original, client, consent, resume = failed
    original.data["verify"] = [sys.executable, "-c", "open('executed','w')"]
    original.data["smoke_binding"]["budget"]["limit"] = 4
    original.data["phases"][5]["request_id"] = canonical_digest(original.data["smoke_binding"])
    original.save()
    with pytest.raises(NotReadyError):
        resume(allow_verifier_change=True)
    assert not Path("executed").exists()
    assert consent == [1] and len(client.submitted) == 2


def test_recovery_cli_requires_explicit_config(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    code, result = ask(capsys, "pipeline", "--resume-smoke", "receipt.json")
    assert code == 2 and "--config" in result["error"]["message"]


def test_intervening_submission_during_verify(failed, monkeypatch):
    _, client, consent, resume = failed
    check = pipeline.check

    def submit_elsewhere(name, *args):
        result = check(name, *args)
        if name == "verify":
            client.history["r3"] = {"run": "r3"}
        return result

    monkeypatch.setattr(pipeline, "check", submit_elsewhere)
    with pytest.raises(NotReadyError, match="superseded"):
        resume()
    assert consent == [1] and len(client.submitted) == 2


def test_reprice_after_spending_prompt(failed, monkeypatch):
    _, client, consent, resume = failed
    execute = pipeline.execute

    def prompt(client, report, label, journal, consent):
        def after_wait(report):
            client.price = 7
            consent(report)

        return execute(client, report, label, journal, after_wait)

    monkeypatch.setattr(pipeline, "execute", prompt)
    with pytest.raises(NotReadyError, match="live in-budget"):
        resume()
    assert consent == [1, 2] and len(client.submitted) == 2
