"""Check elapsed and billed intervals against hand calculations."""

import json
import sys
from types import SimpleNamespace

import pytest

from sendit.adapters.cli.evidence import Checks, Journal, check
from sendit.adapters.cli.profile import add_local
from sendit.application.profiling import empty_phases, profile_run
from sendit.application.state import NodeInfo
from sendit.application.timing import details, sanitize_spans, transfer
from sendit.domain.jobs import JobKind
from sendit.domain.ledger import EntryType
from sendit.domain.study import Environment


def span(i, label, start, end, parent=None):
    return {"id": i, "parent": parent, "start": start, "end": end, "name": label, "ok": True}


def usage():
    return dict(
        telemetry=dict(
            version=1, spans=[span(1, "evaluation", 0, 10), span(2, "encoding", 1, 2, 1)]
        ),
        agent_zero=371.0,
        seconds=12,
        staging=[{"start": 377.0, "end": 383.0, "bytes": 30, "ok": True}],
    )


def test_job_cost_clock_and_overlap():
    job = SimpleNamespace(job=SimpleNamespace(kind=JobKind.EXPERIMENT, stage="experiment"))
    state = SimpleNamespace(
        id="r",
        submitted_at=0,
        finished_at=18,
        jobs={"j": job},
        outcome="done",
        nodes={"n": NodeInfo("n", 2, 36, boot_seconds=1, prepare_seconds=1, released_at=18)},
        document=SimpleNamespace(environment=Environment(), study=SimpleNamespace(name="demo")),
        submission=SimpleNamespace(environment=None),
        target=SimpleNamespace(cache=None),
        spent=lambda _: 0.16,
    )
    events = [
        SimpleNamespace(
            type=EntryType.ATTEMPT_STARTED, time=4, data={"job_id": "j", "places": [{"node": "n"}]}
        ),
        SimpleNamespace(
            type=EntryType.ATTEMPT_FAILED,
            time=16,
            data={
                "job_id": "j",
                "usage": usage(),
                "attempt": 1,
                "transfers": [
                    {
                        "node": "n",
                        "mode": "pipelined",
                        "bytes": 30,
                        "encoded_bytes": 21,
                        "binary_chunks": 2,
                        "compressed_chunks": 1,
                        "seconds": 6,
                        "ok": True,
                        "token": "secret",
                    }
                ],
            },
        ),
    ]
    report = profile_run(state, events, 18)
    assert report["wall_seconds"] == 18 and report["machine_seconds"] == 16
    assert report["queue_seconds"] == 2
    assert "secret" not in json.dumps(report)
    transfer_row = report["attempts"][0]["transfers"][0]
    assert transfer_row["bytes_per_second"] == 5
    assert transfer_row["encoded_bytes"] == 21
    assert transfer_row["binary_chunks"] == 2
    assert transfer_row["compressed_chunks"] == 1
    assert report["attempts"][0]["covered_seconds"] == 12
    assert report["attempts"][0]["work_seconds"] == {
        "evaluation": 10,
        "encoding": 1,
        "artifact_transfer": 6,
    }
    private = profile_run(state, events, 18, hidden=True)
    assert private["counters_hidden"] and "intervals" not in private["attempts"][0]
    phases = report["phases"]
    assert [
        phases[k]["seconds"]
        for k in ("evaluation", "encoding", "overlap", "artifact_transfer", "unclassified")
    ] == [5, 1, 4, 2, 2]
    assert sum(v["usd"] for v in phases.values()) == pytest.approx(0.16)


def test_missing_and_invalid_telemetry():
    assert details({}, 1) == ([], {"timing_version": None})
    bad = [span(1, "secret", 0, 1), span(2, "training", 0, float("inf")), span(3, "warmup", -1, 0)]
    assert sanitize_spans(bad, 1) == ([], True)
    assert sanitize_spans([span(1, "training", 0, 1), span(2, "wait", 0, 2, 1)], 2) == ([], True)
    assert transfer({"mode": "serial", "seconds": -1}) is None
    assert transfer({"mode": "direct", "seconds": 0})["bytes_per_second"] is None
    assert sanitize_spans([span(i, "training", 0, 1) for i in range(1025)], 1)[1]


def test_local_hook_times_do_not_double_count(tmp_path):
    journal = Journal(tmp_path)
    folder = tmp_path / "r"
    folder.mkdir()
    script = tmp_path / "hook.py"
    script.write_text(
        "from sendit.timing import phase\nwith phase('verification'):\n    with phase('wait', items=4):\n        pass\n"
    )
    check("replay", Checks(replay=[sys.executable, str(script)]), journal, "r", folder, {})
    row = {"run": "r", "phases": empty_phases()}
    assert add_local([row], [journal.path]) == 0
    wall = row["phases"]["verification"]["seconds"]
    item = row["hooks"][0]
    assert item["intervals"][0]["items"] == 4
    assert item["covered_seconds"] <= wall
    assert item["seconds"] == wall and row["phases"]["wait"]["samples"] == 0
    assert journal.data["wall_seconds"] >= wall


def test_startup_bakes_include_misses_and_amortization():
    from scripts.compare_startup import compare

    row = dict(
        base="base@sha256:" + "a" * 64,
        platform="linux/amd64",
        build_identity="build-v1",
        backend="fake",
        gpu="T",
        gpus=1,
        lock="b" * 64,
        python="3.12",
        verified_hit=False,
        seconds=60,
    )
    report = {
        "runs": [
            {
                "startup": [
                    row,
                    dict(row, baked=True, verified_hit=True, seconds=10),
                    dict(row, baked=True, seconds=70),
                    dict(row, platform=None),
                    dict(row, build_identity=None),
                    dict(row, base="example@sha256:malformed"),
                    dict(row, backend="other"),
                ]
            }
        ]
    }
    result = compare(report, 35, 5, 4)
    assert result["unmatched"] == 3
    first, second = result["groups"]
    assert (
        first["seconds_saved"] == 20
        and first["amortized_seconds_saved"] == 10
        and first["break_even_uses"] == 2
    )
    assert second["seconds_saved"] is None


def test_effective_lock_mismatch_stops_fleet():
    from sendit.application.coordinator import RunKeeper
    from sendit.application.state import NodeStatus
    from sendit.domain.wire import AgentEvent

    stopped = []
    retired = []
    keeper = SimpleNamespace(
        _checking={"worker"},
        _retire=lambda kind, name, text, **kw: retired.append((name, text, kw)),
        record=lambda kind, data: stopped.append(kind),
        run=SimpleNamespace(
            preflight_failed={"worker"},
            preflight_passed=False,
            nodes={
                "worker": SimpleNamespace(status=NodeStatus.REQUESTED, local=False, no_stock=False)
            },
            submission=SimpleNamespace(environment=SimpleNamespace(lock_sha256="expected")),
        ),
    )
    event = AgentEvent(
        seq=1, time=1, type="prepared", data={"ok": True, "runtime": {"lock_sha256": "mismatch"}}
    )
    RunKeeper._prepared(keeper, SimpleNamespace(name="worker", hello=True), event)
    assert retired == [("worker", "effective environment mismatch", {"preflight": True})]
    assert stopped == [EntryType.CANCEL_REQUESTED]


def test_publication_interval_precedes_worker_cleanup():
    sample = dict(usage(), staging=[], artifact_seconds=1, artifact_start=10, artifact_ok=False)
    _, detail = details(sample, 13)
    assert detail["unclassified_seconds"] == 1
    final = detail["intervals"][-1]
    assert (final["start"], final["end"], final["ok"]) == (10, 11, False)
    _, corrupt = details(dict(sample, artifact_start=15), 13)
    assert corrupt["incomplete"] and corrupt["covered_seconds"] == 10
