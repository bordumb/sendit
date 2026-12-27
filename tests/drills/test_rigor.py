"""Spec 0002, section 12.3: what must stay true however hard anyone tries."""

import json
import sqlite3
import time

import pytest
from lab import LOCAL, Lab, titles

from sendit.adapters.api.client import CoordinatorError
from sendit.adapters.client import PlanChangedError
from sendit.adapters.daemon import Daemon, Pace
from sendit.adapters.home import Home
from sendit.application.compiler import SealedDataError, Selection
from sendit.domain.jobs import Job
from sendit.domain.ledger import EntryType
from sendit.domain.study import Mode


@pytest.fixture
def lab(tmp_path):
    found = Lab(tmp_path / "lab")
    yield found
    found.close()


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One study taken the whole way, for tests that only look."""
    found = Lab(tmp_path_factory.mktemp("finished") / "lab")
    found.tune()
    found.go(found.client.plan_checks(found.study, LOCAL))
    found.seal()
    found.plan = found.freeze()
    found.status = found.confirm()
    found.audited = found.audit()
    yield found
    found.close()


@pytest.fixture(scope="module")
def audit_lab(tmp_path_factory):
    """One small confirmed study whose audit module can be amended without re-running confirm."""
    found = Lab(tmp_path_factory.mktemp("audit") / "lab")
    found.edit('include = ["lab"]', 'include = ["lab/__init__.py", "lab/method.py", "lab/score.py"]')
    found.edit(
        'entrypoint = "lab.audit:audit"',
        'entrypoint = "lab.audit:audit"\ninclude = ["lab/__init__.py", "lab/audit.py"]',
    )
    found.edit("seeds = 6\nrepeat_jobs = 1", "seeds = 2\nrepeat_jobs = 0")
    found.edit('[[arms]]\nname = "lfu"\nparams = { rule = "lfu" }\n\n', "")
    found.edit('baselines = ["lfu", "h2o"]', 'baselines = ["h2o"]')
    found.seal()
    found.freeze()
    found.confirm()
    yield found
    found.close()


def _name_primary(lab: Lab) -> None:
    """Fix the primary rival so tests that do not exercise tuning can freeze directly."""
    lab.edit('baselines = ["lfu", "h2o"]', 'baselines = ["lfu", "h2o"]\nprimary = "h2o"')


def _shrink_tuning(lab: Lab) -> None:
    """Use 1 trial x 1 seed when a test does not depend on full tuning curves."""
    lab.edit("trials_per_arm = 3", "trials_per_arm = 1")
    lab.edit("seeds = [1, 2, 3]", "seeds = [1]")


def _shrink_confirm(lab: Lab) -> None:
    """Use 2 confirm seeds without repeats when a test does not depend on 6-seed power."""
    lab.edit("seeds = 6\nrepeat_jobs = 1", "seeds = 2\nrepeat_jobs = 0")


def refused(work):
    with pytest.raises(CoordinatorError) as caught:
        work()
    return caught.value


# The normal path


def test_a_study_goes_from_tuning_to_an_audited_report(finished):
    checks = finished.client.call("check_results", study="memory")
    assert [item["ok"] for item in checks] == [True, True, None, True], checks
    assert finished.status["outcome"] == "done"
    assert finished.audited["passed"] and finished.audited["covered"] == 18
    report = finished.report()
    claim = report["claims"][0]
    assert claim["answer"] == "Holds" and claim["pairs"] == 6
    # The strongest rival while exploring was chosen before the confirm run.
    assert claim["decided_against"] == "h2o"
    decides = {item["baseline"]: item["decides"] for item in claim["comparisons"]}
    assert decides == {"lfu": False, "h2o": True}
    assert report["runs"]["confirm"]["planned"] == 6 * 3 * 2 + 2
    assert titles(report) == {"No outside timestamp"}
    assert "loss" in report["tried"]["other_metrics"]


def test_settings_are_picked_by_the_rule_and_seeds_are_new(finished):
    plan = finished.client.frozen(finished.study.document)
    assert {arm: item.params for arm, item in plan.picks.items()} == {
        "slot": {"lr": 0.2},
        "lfu": {"lr": 0.2},
        "h2o": {"lr": 0.2},
    }
    assert not set(plan.seeds) & {0, 1, 2, 3} and len(set(plan.seeds)) == 6
    outlook = plan.outlook[0]
    assert outlook.level == 0.05 and outlook.odds > 0.5 and outlook.noise_pairs == 3


def test_a_metric_the_experiment_reports_about_itself_never_counts(finished):
    # Every training job claims accuracy 1.0. Only the scorer's numbers may be used.
    scores = finished.report()["scores"]["accuracy"]
    assert len(scores) == 18 and all(item["value"] < 1.0 for item in scores)


def test_the_same_ledger_gives_the_same_report(finished):
    first, again = finished.report(), finished.report()
    assert first == again
    finished.client.call("verify", id=first["id"])
    found = finished.client.call("verify", id=first["id"])
    assert found["ok"] and found["report"] == first
    assert not finished.client.call("verify", id="00000000-" + first["id"].split("-")[1])["ok"]


def test_exports_carry_the_counts_and_the_id(finished):
    from sendit.adapters.cli.rigor import as_csv, as_latex

    report = finished.report()
    for text in (as_csv(report), as_latex(report)):
        assert report["id"] in text and "38" in text and "Better, by enough to matter" in text


def test_every_opening_is_recorded_once_per_job(finished):
    history = finished.client.call("data_history", study="memory")[0]
    keys = [item["job"] for item in history["openings"]]
    # 19 trainings, 19 scorings and 18 audits.
    assert len(keys) == len(set(keys)) == 56
    assert {item["by"] for item in history["openings"]} == {"me"}


# Sealed data


def test_an_explore_job_cannot_list_sealed_data(lab):
    lab.seal()
    lab.edit('validate_on = "dev"', 'validate_on = "exam"')
    with pytest.raises(SealedDataError):
        lab.client.plan(lab.study, LOCAL, Selection())
    # A client that skips its own check is stopped by the coordinator.
    lab.edit('validate_on = "exam"', 'validate_on = "dev"')
    report = lab.client.plan(lab.study, LOCAL, Selection())
    raw = report.submission.model_dump(mode="json")
    piece = lab.client.sealed(lab.study.document)["exam"]
    for job in raw["plan"]["jobs"]:
        for data in job["datasets"]:
            data.update(name="exam", sealed=True, sha256=piece.inputs[0])
    jobs = raw["plan"]["jobs"]
    renamed = {}
    for job in jobs:
        for parent in job["parents"]:
            parent["job_id"] = renamed[parent["job_id"]]
        old = job["id"]
        job["id"] = Job.model_validate(_tuples(job)).identity()
        renamed[old] = job["id"]
    error = refused(lambda: lab.client.call("submit", submission=raw, secrets={}))
    assert "sealed" in str(error)
    assert lab.client.call("runs") == []
    assert [e.data["what"] for e in lab.entries(EntryType.REFUSED)] == ["open sealed data"]


def _tuples(value):
    from sendit.domain.primitives import tuples

    return tuples(value)


def test_nobody_can_ask_for_the_key_and_the_file_never_leaves_in_the_clear(lab):
    lab.seal()
    error = refused(lambda: lab.client.call("sealed_key", study="memory", name="exam"))
    assert error.kind == "forbidden"
    assert lab.entries(EntryType.REFUSED)[-1].actor.name == "me"
    secret = (lab.root / "data/exam_inputs.txt").read_bytes()
    for path in (lab.root / "server/home").rglob("*"):
        assert not path.is_file() or secret not in path.read_bytes()


def test_overlap_with_other_data_is_counted_and_never_shown(lab):
    dev = (lab.root / "data/dev_inputs.txt").read_text().splitlines()
    exam = (lab.root / "data/exam_inputs.txt").read_text().splitlines()
    (lab.root / "data/dev_inputs.txt").write_text("\n".join([*exam[:7], *dev[7:]]))
    found = lab.seal()
    assert found["overlap"] == [{"with": "dev", "rows": 150, "shared": 7}]
    assert exam[0] not in json.dumps([e.data for e in lab.entries()])


def test_unsealing_is_for_good(lab):
    lab.seal()
    path = lab.root / "data/exam_inputs.txt"
    before = path.read_bytes()
    path.unlink()
    lab.client.unseal(lab.study, "exam", "we need it for a demo")
    assert path.read_bytes() == before
    assert "never count as sealed" in str(refused(lab.seal))


# The frozen plan


def test_editing_the_copy_in_the_repository_changes_nothing(lab):
    _name_primary(lab)
    lab.seal()
    plan = lab.freeze()
    copy = lab.root / "study.frozen.json"
    copy.write_text(copy.read_text().replace('"min_effect": 0.05', '"min_effect": 0.0001'))
    report = lab.client.plan_confirm(lab.study, LOCAL)
    assert report.submission.frozen == plan["id"]
    assert report.submission.document.claims[0].min_effect == 0.05


def test_a_changed_setting_stops_the_confirm_run_and_is_shown(lab):
    _name_primary(lab)
    lab.seal()
    lab.freeze()
    lab.edit("min_effect = 0.05", "min_effect = 0.01")
    lab.edit("right) / len(right)", "right) / len(right) + 0.0", "src/lab/score.py")
    with pytest.raises(PlanChangedError) as caught:
        lab.client.plan_confirm(lab.study, LOCAL)
    text = "\n".join(caught.value.changed)
    assert "min_effect: 0.05 → 0.01" in text and "code of score" in text
    assert "sendit amend" in str(caught.value)


def test_other_jobs_cannot_be_sent_as_a_confirm_run(lab):
    _name_primary(lab)
    lab.seal()
    lab.freeze()
    submission = lab.client.plan_confirm(lab.study, LOCAL).submission
    fewer = submission.model_copy(
        update={"plan": submission.plan.model_copy(update={"jobs": submission.plan.jobs[:9]})}
    )
    assert refused(lambda: lab.client.submit(fewer)).kind == "forbidden"
    unfrozen = submission.model_copy(update={"frozen": None})
    assert refused(lambda: lab.client.submit(unfrozen)).kind == "forbidden"


def test_an_amendment_after_results_is_a_serious_label_beside_the_old_result(lab):
    _shrink_confirm(lab)
    lab.edit('[[arms]]\nname = "lfu"\nparams = { rule = "lfu" }\n\n', "")
    lab.edit('baselines = ["lfu", "h2o"]', 'baselines = ["h2o"]')
    lab.seal()
    first = lab.freeze()
    # Before any result, an amendment keeps the claim's full standing.
    lab.edit("min_effect = 0.05", "min_effect = 0.04")
    second = lab.freeze("a smaller effect also matters")
    assert second["seeds"] == first["seeds"]
    lab.confirm()
    report = lab.report()
    assert "Plan changed after results" not in titles(report)
    assert report["changes"][0]["reason"] == "a smaller effect also matters"
    lab.edit("min_effect = 0.04", "min_effect = 0.001")
    lab.freeze("we liked this better")
    report = lab.report()
    assert "Plan changed after results" in titles(report, "serious")
    assert report["changes"][-1]["earlier_result"][0]["min_effect"] == 0.04


# Reports that cannot hide anything


def test_failed_jobs_stay_in_the_report_and_in_the_statistics(lab):
    lab.seal()
    lab.edit(
        "repeat_jobs = 1", "repeat_jobs = 0\nfailure_value = 0.0\nseed_list = [11,12,13,14,15,16]"
    )
    lab.edit('params = { rule = "h2o" }', 'params = { rule = "h2o", crash_on = 13 }')
    lab.edit('varies = ["rule"]', 'varies = ["rule", "crash_on"]')
    lab.edit('baselines = ["lfu", "h2o"]', 'baselines = ["lfu", "h2o"]\nprimary = "lfu"')
    lab.freeze()
    status = lab.confirm()
    assert status["outcome"] != "done"
    report = lab.report()
    runs = report["runs"]["confirm"]
    assert (runs["planned"], runs["finished"], runs["failed"], runs["cancelled"]) == (36, 34, 1, 1)
    assert runs["planned"] == sum(
        runs[name] for name in ("finished", "failed", "cancelled", "missing")
    )
    assert any("the loss exploded" in item["why"] for item in report["failures"])
    comparison = next(c for c in report["claims"][0]["comparisons"] if c["baseline"] == "h2o")
    assert comparison["failed_pairs"] == 1 and comparison["estimate"]["pairs"] == 6
    score = next(s for s in report["scores"]["accuracy"] if (s["arm"], s["seed"]) == ("h2o", 13))
    assert score["status"] == "failed"
    assert "Seeds chosen by hand" in titles(report)
    # Running the same plan again cannot replace the failure.
    lab.confirm()
    assert lab.report()["runs"]["confirm"]["failed"] == 1
    # Deleting files keeps every count and says so.
    lab.client.call("delete_files", run=status["run"], reason="disk full")
    after = lab.report()
    assert after["runs"]["confirm"]["failed"] == 1 and status["run"] in after["files_deleted"]
    assert after["claims"] == report["claims"]


def test_without_a_failure_value_a_failed_pair_leaves_the_claim_incomplete(lab):
    lab.seal()
    lab.edit("seeds = 6\nrepeat_jobs = 1", "seeds = 2\nrepeat_jobs = 0\nseed_list = [12, 13]")
    lab.edit('[[arms]]\nname = "lfu"\nparams = { rule = "lfu" }\n\n', "")
    lab.edit('params = { rule = "h2o" }', 'params = { rule = "h2o", crash_on = 13 }')
    lab.edit('baselines = ["lfu", "h2o"]', 'baselines = ["h2o"]')
    lab.freeze()
    lab.confirm()
    assert lab.report()["claims"][0]["answer"] == "Incomplete"


def test_an_edited_ledger_fails_verification(lab):
    lab.go(lab.client.plan(lab.study, LOCAL, Selection()))
    report = lab.report()
    assert report["kind"] == "exploratory"
    assert lab.client.call("verify", id=report["id"])["ok"]
    path = lab.daemon.home.ledger
    lab.daemon.stop()
    with sqlite3.connect(path) as raw:
        table = raw.execute(
            "select name from sqlite_master where type='table' and sql like '%prev%'"
        ).fetchone()[0]
        for (trigger,) in raw.execute("select name from sqlite_master where type='trigger'"):
            raw.execute(f"drop trigger {trigger}")
        done = raw.execute(
            f"update {table} set data = replace(data, '\"loss\"', '\"gain\"') "
            "where type = 'job_done'"
        )
        assert done.rowcount
    lab.daemon = Daemon(
        Home(path.parent), lab.daemon.settings, "boss", pace=Pace(poll=0.05, reap=3600)
    )
    lab.daemon.start()
    client = lab.connect("checker")
    found = client.call("verify", id=report["id"])
    assert not found["ok"] and "edited" in found["detail"]


# Looking early


def test_scores_stay_hidden_until_the_end_unless_someone_peeks(lab):
    _name_primary(lab)
    _shrink_confirm(lab)
    lab.seal()
    gate = lab.root / "release.flag"
    lab.edit("params, rng =", 'print("accuracy is great")\n    params, rng =', "src/lab/method.py")
    lab.edit("import json, random", "import json, os, random, time", "src/lab/method.py")
    lab.edit(
        'with open("predictions.json"',
        'if ctx["mode"] == "confirm" and ctx["arm"] == "h2o":\n'
        '        end = time.monotonic() + 30\n'
        f'        while not os.path.exists({str(gate)!r}) and time.monotonic() < end:\n'
        '            time.sleep(0.02)\n'
        '    with open("predictions.json"',
        "src/lab/method.py",
    )
    lab.freeze()
    run = lab.client.submit(lab.client.plan_confirm(lab.study, LOCAL).submission)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = lab.client.status(run)
            if any(j["stage"] == "score" and j["status"] == "done" for j in status["job_list"]):
                break
            time.sleep(0.02)
        assert status["active"] and status["scores_hidden"]
        assert all("accuracy" not in job["values"] for job in status["job_list"])
        told = json.dumps(lab.client.call("entries", run=run))
        assert '"accuracy":' not in told.replace('"accuracy": "', "")
        assert "accuracy is great" not in json.dumps(lab.client.call("logs", run=run))
        assert "still going" in str(refused(lab.report))
        lab.client.call("peek", run=run)
        assert any("accuracy" in job["values"] for job in lab.client.status(run)["job_list"])
    finally:
        gate.write_text("go")
    lab.client.wait(run, timeout=90)
    assert "Looked early" in titles(lab.report(), "caution")


# Fair effort


def test_tuning_one_arm_by_hand_is_noticed(lab):
    lab.edit("seeds = [1, 2, 3]", "seeds = [1]")
    lab.tune()
    for lr in (0.12, 0.14, 0.16):
        lab.edit("lr = 0.1\n", f"lr = {lr}\n")
        lab.go(lab.client.plan(lab.study, LOCAL, Selection(arms=("slot",))))
        lab.edit(f"lr = {lr}\n", "lr = 0.1\n")
    lab.seal()
    plan = lab.client.draft(lab.study)
    label = next(i for i in plan["labels"] if i["title"] == "Unequal tuning")
    assert label["level"] == "serious" and "slot 6 · lfu 3 · h2o 3" in label["detail"]
    assert "--arm lfu,h2o --trials 3" in label["fix"]


def test_more_trials_continue_where_tuning_stopped(lab):
    lab.edit("trials_per_arm = 3", "trials_per_arm = 1")
    assert lab.tune()["jobs"]["total"] == 1 * 3 * 3 * 2
    more = lab.client.plan_tuning(lab.study, LOCAL, arms=("lfu",), trials=2)
    assert {job.params["lr"] for job in more.submission.plan.jobs if job.params} == {0.2, 0.3}


def test_undeclared_differences_are_listed(lab):
    lab.edit('params = { rule = "lfu" }', 'params = { rule = "lfu", steps = 10 }')
    lab.edit('baselines = ["lfu", "h2o"]', 'baselines = ["lfu", "h2o"]\nprimary = "h2o"')
    lab.seal()
    label = next(i for i in lab.client.draft(lab.study)["labels"] if "not declared" in i["title"])
    assert "steps" in label["detail"] and "rule" not in label["detail"]
    lab.study_file.write_text(
        lab.study_file.read_text() + '\n[fairness.explanations]\nsteps = "lfu needs a warm-up"\n'
    )
    found = {i["title"]: i for i in lab.client.draft(lab.study)["labels"]}
    assert "lfu needs a warm-up" in found["Arms differ, with a reason"]["detail"]


# Code checks and the audit


def test_a_scorer_that_ignores_shuffled_labels_fails_the_check(lab):
    lab.edit('ctx["params"].get("shuffle_labels")', "False", "src/lab/score.py")
    lab.go(lab.client.plan_checks(lab.study, LOCAL))
    found = {i["name"]: i for i in lab.client.call("check_results", study="memory")}
    assert found["labels shuffled"]["ok"] is False


def test_an_arm_that_looks_at_its_own_name_fails_the_check(lab):
    lab.edit(
        "    with open(ctx",
        '    skill -= 0.3 * ctx["arm"].endswith("-copy")\n    with open(ctx',
        "src/lab/method.py",
    )
    lab.go(lab.client.plan_checks(lab.study, LOCAL))
    found = {i["name"]: i for i in lab.client.call("check_results", study="memory")}
    assert found["same arm entered twice"]["ok"] is False
    _name_primary(lab)
    lab.seal()
    plan = lab.client.draft(lab.study)
    assert any(i["title"] == "Code check failed" for i in plan["labels"])


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("None", "did not return"),
        ('{"passed": True, "checked": 0, "largest_difference": 0.0}', "checked nothing"),
        ('{"passed": True, "checked": 9, "largest_difference": 0.5}', "differs by 0.5"),
        ('{"passed": False, "checked": 9, "largest_difference": 0.0}', "does not match"),
        ("1 / 0", "ZeroDivisionError"),
        ('__import__("json") and {"passed": "yes"}', "did not return"),
    ],
)
def test_an_audit_that_proves_nothing_fails(audit_lab, answer, reason):
    (audit_lab.root / "src/lab/audit.py").write_text(f"def audit(ctx):\n    return {answer}\n")
    audit_lab.freeze(f"audit case: {answer}")
    found = audit_lab.audit()
    assert not found["passed"] and found["covered"] == 0
    assert all(reason in text for text in found["failures"]) and found["failures"]
    assert "Audit failed" in titles(audit_lab.report(), "serious")


def test_an_audit_with_a_banned_module_installed_fails(audit_lab):
    original_study = audit_lab.study_file.read_text()
    try:
        (audit_lab.root / "src/lab/audit.py").write_text(
            'def audit(ctx):\n    return {"passed": True, "checked": 1, "largest_difference": 0.0}\n'
        )
        # A standard module stands in for a framework that somebody left installed.
        audit_lab.edit('audit:audit"', 'audit:audit"\nforbidden_modules = ["colorsys"]')
        audit_lab.freeze("audit banned module")
        found = audit_lab.audit()
        assert not found["passed"] and "colorsys installed" in found["failures"][0]
    finally:
        audit_lab.study_file.write_text(original_study)


# Agents


def test_an_agent_can_do_a_whole_study_except_approve(lab):
    _shrink_tuning(lab)
    _shrink_confirm(lab)
    agent = lab.connect("robot", kind="agent")
    study = lab.study
    lab.go(agent.plan_tuning(study, LOCAL), agent)
    assert refused(lambda: agent.seal(study, "exam")).kind == "forbidden"
    lab.seal()
    plan = agent.draft(study)
    assert refused(lambda: agent.approve(study, plan["id"])).kind == "forbidden"
    assert agent.call("plan", study="memory") is None
    lab.client.approve(study, plan["id"])
    lab.go(agent.plan_confirm(study, LOCAL), agent)
    error = refused(lambda: agent.unseal(study, "exam", "curious"))
    assert error.kind == "forbidden"
    change = agent.draft(study, "I would like to win")
    assert refused(lambda: agent.approve(study, change["id"])).kind == "forbidden"
    started = agent.audit(study, LOCAL)
    agent.wait(started["run"], timeout=90)
    report = agent.call("report", study="memory")
    assert report["audit"]["passed"] and report["plan"]["id"] == plan["id"]
    assert len(report["refused"]) == 4
    assert {item["by"]["kind"] for item in report["refused"]} == {"agent"}


def test_an_agent_with_extra_rights_is_named_in_the_report(lab):
    _name_primary(lab)
    agent = lab.connect("robot", kind="agent", extra=("approve", "seal"))
    agent.seal(lab.study, "exam")
    agent.approve(lab.study, agent.draft(lab.study)["id"])
    assert "An AI agent approved the plan" in titles(lab.report(), "note")


def test_replies_sit_beside_labels(lab):
    _name_primary(lab)
    lab.seal()
    lab.freeze()
    lab.client.call("reply", study="memory", label="not-audited", text="coming on Friday")
    label = next(i for i in lab.report()["labels"] if i["id"] == "not-audited")
    assert label["title"] == "Not audited" and label["replies"][0]["text"] == "coming on Friday"
    assert "no label" in str(
        refused(lambda: lab.client.call("reply", study="memory", label="x", text="y"))
    )


def test_confirm_mode_alone_opens_nothing(lab):
    lab.seal()
    report = lab.client.plan(lab.study, LOCAL, Selection(mode=Mode.CONFIRM, seeds=(1,)))
    assert refused(lambda: lab.client.submit(report.submission)).kind == "forbidden"
    assert not lab.entries(EntryType.DATA_READ)
