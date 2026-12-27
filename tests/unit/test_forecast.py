"""Spec 0001 section 8.1: the plan's numbers."""

from sendit.application.compiler import Compiler, Facts, Selection
from sendit.application.forecast import forecast
from sendit.domain.jobs import Software
from sendit.domain.study import StudyDocument
from sendit.domain.target import Target

STUDY = {
    "study": {"name": "natural-prose", "entrypoint": "a:b"},
    "matrix": {"seeds": [1, 2, 3, 4, 5, 6]},
    "stages": [
        {
            "name": "phase1",
            "tasks": [f"p{n}" for n in range(5)],
            "resources": {"gpus": 1, "vram_gb": 10.0, "max_jobs_per_gpu": 3},
            "timeout": "40m",
        },
        {
            "name": "phase2",
            "tasks": ["t1", "t2", "t3"],
            "needs": ["phase1"],
            "resources": {"gpus": 1, "vram_gb": 10.0, "max_jobs_per_gpu": 3},
            "timeout": "75m",
        },
        {"name": "merge", "needs": ["phase2"], "timeout": "5m"},
    ],
}


def jobs(document):
    stages = {
        stage.name: Software(code="0" * 64, environment="0" * 64) for stage in document.stages
    }
    return Compiler(document, Facts(software=stages)).plan(Selection()).jobs


def target(**changes):
    node = {"gpu": "RTX5090", "gpus": 1}
    return Target.parse({"backend": "runpod", "nodes": 6, "node": node, **changes})


def test_the_example_in_the_spec_takes_two_hours_forty():
    plan = jobs(StudyDocument.parse(STUDY))
    cast = forecast(plan, target())
    assert len(plan) == 54
    assert (cast.at_once, cast.per_gpu) == (18, 3)
    assert cast.seconds == 160 * 60


def test_the_job_limit_matters_even_when_memory_would_fit_more():
    plan = jobs(StudyDocument.parse(STUDY))
    big = target(node={"gpu": "A100", "gpus": 1})
    assert forecast(plan, big).per_gpu == 3


def test_finished_jobs_take_no_time_and_impossible_jobs_are_named():
    plan = jobs(StudyDocument.parse(STUDY))
    assert forecast(plan, target(), done={job.id for job in plan}).seconds == 0
    small = target(node={"gpu": "RTX5090", "gpus": 1, "vram_gb": 8.0})
    assert "seed-1-p0" in forecast(plan, small).impossible


def test_one_big_machine_and_six_small_ones_take_the_same_time():
    plan = jobs(StudyDocument.parse(STUDY))
    lease = {"length": "3h", "max_budget_usd": 90.0, "max_hourly_usd_per_gpu": 1.0}
    flexible = {"backend": "runpod", "total_gpus": 6, "node": {"gpu": "RTX5090"}, "lease": lease}
    one = forecast(plan, Target.parse(flexible), gpus=6)
    six = forecast(plan, Target.parse(flexible), gpus=1)
    assert (one.machines, six.machines) == (1, 6)
    assert one.seconds == six.seconds == 160 * 60
