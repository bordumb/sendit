"""Reduced smoke with the real compiler, packing, export, hook and replan. No rentals."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_versions_cli import ask
from test_versions_cli import repo as repo

from sendit.adapters.cli import pipeline, resources
from sendit.adapters.cli.evidence import Checks, Journal
from sendit.adapters.client import Client, NotReadyError, Study
from sendit.adapters.storage.local import LocalBlobStore
from sendit.domain.placement import NodeLoad, NodeShape
from sendit.domain.study import Resources

TARGET = """
backend = "synthetic"
[node]
gpu = "T4"
gpus = 1
cpus = 8
memory_gb = 2
disk_gb = 4
[lease]
length = 600
max_budget_usd = 2
max_hourly_usd_per_node = 6.0
"""

GATE = """
import json, sys
from pathlib import Path

work = Path(sys.argv[1])
req = json.loads((work / "resource-request.json").read_text())
assert req["run"] == sys.argv[2]
assert req["verifier_version"] == "fixture-1"
assert req["observed"]["train"]["output_bytes"] == 8
assert req["packing"]["at_once"] == 2
observed = dict(cpus=1, host_gib=0.1, vram_gib=1, scratch_bytes=12,
                output_bytes=2**27, seconds=10, transfer_seconds=1)
projected = dict(observed, output_bytes=2**28)
report = dict(version="1", binding=req["binding"], coverage="passed",
              basis="analytical", assumptions="Bound each encoded row by its full width",
              missing=[], stages={"train": dict(observed=observed, projected=projected)},
              startup_seconds=12, teardown_seconds=4, lease_usd=1)
"""


class DryClient(Client):
    def __init__(self, root):
        super().__init__(root)
        self.transfers = [
            dict(
                mode="pipelined",
                direction="get",
                ok=True,
                bytes=8.0,
                sha256=hashlib.sha256(b"12345678").hexdigest(),
                seconds=0.5,
            )
        ]
        self.machine = dict(
            cpus=8,
            memory_gb=2,
            gpus=1,
            vram_gb=16,
            boot_seconds=8,
            prepare_seconds=2,
            ready_at=10,
            local=False,
            hourly_usd=6,
            status="released",
        )
        self.dry = SimpleNamespace(
            files=LocalBlobStore(root / "store"),
            local=False,
            hello={"you": {"name": "test"}, "warnings": []},
        )
        self.submitted = {}

    @property
    def connection(self):
        return self.dry

    def call(self, operation, **args):
        if operation == "reusable":
            return []
        if operation == "offers":
            return dict(
                offers=[], problem=None, protections={"paid": args["target"]["backend"] != "local"}
            )
        assert operation == "files"
        record = self.dry.files.put_bytes(b"12345678")
        return dict(
            run=args["run"],
            files=[
                dict(path="record.json", job=j.key, stored=True, sha256=record.sha256)
                for j in self.submitted[args["run"]].plan.jobs
            ],
        )

    def execute(self, report, label, journal, consent):
        sub = report.submission
        self.submitted[label] = sub
        journal.data["runs"][label] = label
        if sub.environment and "runtime" not in self.machine:
            self.machine["runtime"] = dict(
                source="installed", lock_sha256=sub.environment.lock_sha256, python="3.12"
            )
        return dict(
            run=label,
            request_id=sub.request_id,
            purpose=sub.purpose,
            spent_usd=0.05,
            outcome="done",
            target=sub.target.model_dump(mode="json", exclude_defaults=True),
            machines=[self.machine],
            job_list=[
                dict(
                    key=j.key,
                    id=j.id,
                    status="done",
                    reused=False,
                    stage=j.stage,
                    resources=j.resources.model_dump(),
                    transfers=self.transfers,
                    usage=dict(peak_gpu_gb=1, seconds=10, artifact_seconds=1, gpu_percent=50),
                )
                for j in sub.plan.jobs
            ],
        )


@pytest.fixture
def dry(project, monkeypatch):
    monkeypatch.chdir(project.root)
    project.write()
    prefix = project.study.read_text().split("[[stages]]")[0]
    project.study.write_text(
        prefix
        + """
[environment]
lock = "requirements.lock"

[[stages]]
name = "train"
timeout = 60
resources = { gpus = 1 }
"""
    )
    Path("requirements.lock").write_text("# pinned\n")
    Path("target.toml").write_text(TARGET)
    client = DryClient(project.root)
    monkeypatch.setattr(pipeline, "execute", DryClient.execute)
    monkeypatch.setattr(pipeline.doctor, "examine", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline.catalog, "refresh_index", lambda _: None)
    journal = Journal(project.root)
    config = Checks(
        version="fixture-1",
        reduced_smoke=True,
        auto_size=True,
        smoke_usd=1,
        verify=[sys.executable, "-c", "print('verified')"],
        smoke_gate=[sys.executable, "gate.py", "{work}", "{run}"],
        max_output_bytes=3 * 2**30,
    )

    def launch(mutation=""):
        Path("gate.py").write_text(
            GATE + mutation + "\n(work / 'resource-report.json').write_text(json.dumps(report))"
        )
        pipeline.pipeline(
            client,
            Study.load(project.study),
            "target.toml",
            config,
            journal,
            limit=2,
            approve_smoke=True,
            verify_run=None,
            no_cache=False,
            consent=lambda _: pytest.fail("real spending"),
        )

    return client, journal, launch


def test_passing_candidate_uses_smoke_and_preserves_manifest(dry, project):
    client, journal, launch = dry
    before = project.study.read_bytes()
    launch()
    assert project.study.read_bytes() == before
    resources = client.submitted["main"].plan.jobs[0].resources
    assert resources.max_jobs_per_gpu == 2 and resources.vram_gb == 1.5
    receipt = json.loads(journal.path.read_text())
    assert receipt["resource_report"]["binding"] == receipt["resource_request"]["binding"]
    assert receipt["resource_report"]["coverage"] == "passed"
    assert receipt["resource_request"]["observed"]["train"]["vram_gib"] == 1


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ('projected["output_bytes"] *= 4', "packing exceeds host RAM"),  # 8x smoke, same VRAM
        ('projected["output_bytes"] = 2**31', "max_output_bytes"),
        ('projected["scratch_bytes"] = 3 * 10**9', "worker disk"),
        ('projected["cpus"] = 2', "CPU reservation"),
        ('projected["vram_gib"] = 2', "VRAM reservation"),
        ('projected["seconds"] = 60', "stage timeout"),
        ('projected["seconds"] = 9', "below its smoke maximum"),
        ('observed["output_bytes"] = 7', "understates measured output_bytes"),
        ('projected["host_gib"] = float("inf")', "invalid resource-report"),
        ('projected["host_gib"] = float("nan")', "invalid resource-report"),
        ('projected["scratch_bytes"] = -1', "invalid resource-report"),
        ('projected["output_bytes"] = True', "invalid resource-report"),
        ('projected["host_mb"] = 128', "invalid resource-report"),
        ('report["version"] = "2"', "invalid resource-report"),
        ('report["missing"] = ["ram"]', "missing measurements"),
        ('report["basis"] = "unsupported"', "unsupported scaling"),
        ('report["coverage"] = "failed"', "incomplete coverage"),
        ('report["stages"] = {}', "every smoke and main stage"),
        ('report["startup_seconds"] = 5', "shorter than smoke"),
        ('report["teardown_seconds"] = 600', "lease length"),
        ('report["lease_usd"] = 0.001', "does not cover"),
        ('report["lease_usd"] = 1.1', "main ceiling"),
        ('report["binding"] = "0" * 64', "stale resource report"),
        ("sys.exit(0)", "must write resource-report"),
        (
            'Path("target.toml").write_text(Path("target.toml").read_text().replace("T4","L4"))',
            "target changed",
        ),
        ('Path("requirements.lock").write_text("# changed")', "job inputs changed"),
    ],
)
def test_invalid_evidence_stops_even_with_explicit_approval(dry, mutation, expected):
    client, journal, launch = dry
    with pytest.raises(NotReadyError, match=expected):
        launch(mutation)
    assert set(client.submitted) == {"practice", "smoke"}
    failure = json.loads(journal.path.read_text())["phases"][-1]
    assert failure["status"] == "failed" and expected in failure["reason"]


def test_mixed_cpu_and_vram_reservations_bound_admitted_sharing():
    # C2 requires each projection to fit the corresponding reservation. Even if
    # the configured seat count alone would overcommit, placement must not.
    empty = NodeLoad(NodeShape(gpus=1, cpus=8, vram_gb=16))
    train = Resources(gpus=1, cpus=3, vram_gb=6, max_jobs_per_gpu=4)
    evaluate = Resources(gpus=1, cpus=2, vram_gb=5, max_jobs_per_gpu=4)
    first = empty.try_place(train)
    assert first is not None
    second = first[1].try_place(evaluate)
    assert second is not None
    used = second[1]
    assert used.gpu_share[0] == 11 / 16 and used.cpus_used == 5
    assert used.try_place(train) is None  # enough CPU, only 5 GiB remaining
    assert used.try_place(Resources(cpus=4)) is None  # independent CPU stage
    assert used.try_place(evaluate) is not None
    exclusive = empty.try_place(Resources(gpus=1))
    assert exclusive is not None and exclusive[1].try_place(train) is None
    with pytest.raises(ValueError, match="needs vram_gb"):
        Resources(gpus=1, max_jobs_per_gpu=2)


def test_storage_limit_rejects_oversized_output(dry):
    client, journal, launch = dry
    client.dry.hello["largest_file"] = 2**27
    with pytest.raises(NotReadyError, match="store file limit"):
        launch()
    assert "main" not in client.submitted


def test_different_observed_runtime_stops_before_gate(dry):
    client, journal, launch = dry
    client.machine["runtime"] = dict(source="installed", lock_sha256="a" * 64, python="3.12")
    with pytest.raises(NotReadyError, match="planned lock"):
        launch()
    assert "main" not in client.submitted
    assert not (journal.folder / "smoke_gate.log").exists()


def test_combined_cap_rechecked_after_gate(dry, monkeypatch):
    client, journal, launch = dry
    plan = client.plan

    def over_budget(*args, **kwargs):
        report = plan(*args, **kwargs)
        if (journal.folder / "resource-report.json").exists():
            lease = report.submission.target.lease.model_copy(update={"renew": True})
            target = report.submission.target.model_copy(update={"lease": lease})
            report.submission = report.submission.model_copy(
                update={"target": target, "max_usd": 1.5}
            )
        return report

    monkeypatch.setattr(client, "plan", over_budget)
    with pytest.raises(NotReadyError, match="replanned run exceeds reserved budget"):
        launch()
    assert "main" not in client.submitted


def test_reduced_smoke_requires_both_hooks_and_strict_json(tmp_path):
    with pytest.raises(ValueError, match="requires verify and smoke_gate"):
        Checks(reduced_smoke=True, smoke_gate=["true"])
    path = tmp_path / "resource-report.json"
    path.write_text('{"duplicate":1,"duplicate":2}')
    with pytest.raises(NotReadyError, match="invalid resource-report"):
        resources._read(path)


def test_local_cpu_pipeline_with_multiple_stages(repo, capsys, monkeypatch):
    code, made = ask(capsys, "new", "reduced")
    assert code == 0
    monkeypatch.chdir(made["folder"])
    before = Path("study.toml").read_bytes()
    Path("checks.toml").write_text("""
reduced_smoke = true
verify = ["python3", "-c", "import sys; from pathlib import Path; assert len(list(Path(sys.argv[1]).rglob('record.json'))) == 2", "{artifacts}"]
smoke_gate = ["python3", "coverage.py", "{work}"]
""")
    Path("coverage.py").write_text("""
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
request = json.loads((work / "resource-request.json").read_text())
assert request["stages"].keys() == {"train", "evaluate"}
stages = {}
for stage, obs in request["observed"].items():
    observed = dict(obs, cpus=1, host_gib=0.05, scratch_bytes=1024)
    projected = dict(observed, output_bytes=2**20, seconds=120, transfer_seconds=1)
    stages[stage] = dict(observed=observed, projected=projected)
report = dict(version="1", binding=request["binding"], coverage="passed",
              basis="analytical", assumptions="Tiny scalar fixture, two stages",
              missing=[], stages=stages, startup_seconds=60, teardown_seconds=2, lease_usd=0)
(work / "resource-report.json").write_text(json.dumps(report))
""")
    code, result = ask(capsys, "pipeline", "--config", "checks.toml")
    assert code == 0, result
    assert result["runs"].keys() == {"practice", "smoke", "main"}
    assert result["resource_report"]["coverage"] == "passed"
    assert Path("study.toml").read_bytes() == before


@pytest.mark.parametrize(
    "mode,direction", [("direct", "put"), ("serial", "get"), ("pipelined", "get")]
)
def test_reduced_smoke_matches_only_fresh_output_transfers(dry, mode, direction):
    client, journal, launch = dry
    client.transfers[0].update(mode=mode, direction=direction)
    launch()
    assert journal.data["resource_request"]["transfer_coverage"]["train"] == {
        "export_bytes": 8,
        "unmatched_bytes": 0,
    }


@pytest.mark.parametrize(
    "patch",
    [
        None,
        dict(direction="put"),
        dict(mode="direct"),
        dict(ok=False),
        dict(bytes=7),
        dict(sha256="0" * 64),
        dict(sha256=None),
    ],
)
def test_cached_or_unproven_bytes_cannot_justify_reduced_smoke(dry, patch):
    client, journal, launch = dry
    client.transfers = [] if patch is None else [client.transfers[0] | patch]
    with pytest.raises(NotReadyError, match="cold transfer evidence"):
        launch()
    assert journal.data["resource_request"]["transfer_coverage"]["train"]["unmatched_bytes"] == 8
    assert "main" not in client.submitted


def test_cold_transfer_bound_can_cover_deduplication(dry):
    client, _, launch = dry
    client.transfers = []
    launch('report["stages"]["train"]["cold_transfer_seconds"] = 1')
    assert "main" in client.submitted


def test_independent_transfer_bound_is_enforced(dry):
    client, _, launch = dry
    client.transfers = []
    with pytest.raises(NotReadyError, match="cold transfer bound"):
        launch('report["stages"]["train"]["cold_transfer_seconds"] = 1.01')
    assert "main" not in client.submitted
