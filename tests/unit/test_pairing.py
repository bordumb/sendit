"""Arms of one seed belong on the same GPU model, whenever such a machine exists."""

from types import SimpleNamespace

from sendit.application.coordinator import RunKeeper
from sendit.application.state import NodeInfo
from sendit.domain.placement import NodeShape


def node(name, model):
    shape = NodeShape(gpus=1, vram_gb=80, gpu_model=model)
    return NodeInfo(name=name, requested_at=0, hourly_usd=0, shape=shape)


def state(arm, seed, places=(), result=None, gpus=1, stage="train"):
    job = SimpleNamespace(arm=arm, seed=seed, stage=stage, resources=SimpleNamespace(gpus=gpus))
    return SimpleNamespace(
        job=job, places=[SimpleNamespace(node=name) for name in places], result=result
    )


def allowed(job, others, live, known=None):
    known = known or live
    run = SimpleNamespace(jobs=dict(enumerate(others)), nodes={n.name: n for n in known})
    return RunKeeper._pair_models(SimpleNamespace(run=run), job, {n.name: n for n in live})


A, B = node("a", "A100"), node("b", "H100")


def test_the_second_arm_follows_the_first():
    lfu = state("lfu", 1).job
    assert allowed(lfu, [state("slot", 1, ["a"])], [A, B]) == {"A100"}
    assert allowed(lfu, [state("slot", 1, result={"gpu_model": "H100"})], [A, B]) == {"H100"}


def test_other_seeds_and_stages_do_not_matter():
    others = [state("slot", 2, ["a"]), state("slot", 1, ["a"], stage="score")]
    assert allowed(state("lfu", 1).job, others, [A, B]) is None


def test_work_goes_on_when_that_model_is_gone():
    # The report then carries the label "Mixed GPU models within a pair".
    assert allowed(state("lfu", 1).job, [state("slot", 1, ["a"])], [B], [A, B]) is None


def test_jobs_without_arms_or_gpus_go_anywhere():
    others = [state("slot", 1, ["a"])]
    assert allowed(state(None, 1).job, others, [A, B]) is None
    assert allowed(state("lfu", 1, gpus=0).job, others, [A, B]) is None
