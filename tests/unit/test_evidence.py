"""Verdicts from raw scores."""

import random

import pytest

from sendit.adapters.statistics import SignFlip
from sendit.application.evidence import judge
from sendit.application.state import JobState, JobStatus
from sendit.domain.evidence import Verdict
from sendit.domain.jobs import Job, Software
from sendit.domain.study import StudyDocument

RIVALS = ("delta", "lfu", "titans", "h2o")


def document(**claim):
    return StudyDocument.parse(
        {
            "study": {"name": "s", "entrypoint": "m:f"},
            "stages": [{"name": "train"}],
            "arms": [{"name": name} for name in ("slot", *RIVALS)],
            "confirm": {"seeds": 14},
            "claims": [
                {
                    "name": "c",
                    "question": "?",
                    "metric": "score",
                    "better": "higher",
                    "treatment": "slot",
                    "baselines": list(RIVALS),
                    "min_effect": 0.02,
                    **claim,
                }
            ],
        }
    )


def run(arm, seed, value, status=JobStatus.DONE, **result):
    job = Job.create(
        key=f"{arm}-{seed}",
        stage="train",
        task="train",
        entrypoint="m:f",
        seed=seed,
        arm=arm,
        axes={"arm": arm},
        params={"x": 1},
        software=Software(code="0" * 64, environment="0" * 64),
    )
    values = {} if value is None else {"score": value}
    failure = {"kind": "user_error"} if status is JobStatus.FAILED else None
    return JobState(job, status, result={"values": values, **result}, failure=failure)


def states(table):
    made = [run(arm, seed, value) for arm, row in table.items() for seed, value in enumerate(row)]
    return {state.job.id: state for state in made}


def decide(doc, found, records=None):
    return judge(doc.claims[0], doc, found, SignFlip(), 0.05, records)


@pytest.fixture(scope="module")
def example():
    """Raw scores for the report in section 10 of the spec. They are made up."""
    draw = random.Random(3)
    means = {"slot": 0.86, "lfu": 0.786, "h2o": 0.846, "delta": 0.70, "titans": 0.835}
    shared = [draw.gauss(0, 0.012) for _ in range(14)]
    return {
        arm: [round(mean + common + draw.gauss(0, 0.008), 3) for common in shared]
        for arm, mean in means.items()
    }


def test_the_example_report_comes_out_of_raw_scores(example):
    result = decide(document(correction="bonferroni"), states(example))
    kinds = {item.baseline: item.verdict for item in result.comparisons}
    assert kinds["delta"] is kinds["lfu"] is Verdict.ENOUGH
    assert kinds["titans"] is kinds["h2o"] is Verdict.UNCERTAIN
    assert all(item.estimate.level == 0.0125 for item in result.comparisons)
    assert result.pairs == 14 and result.answer == "Holds"


def test_one_named_rival_decides_and_the_others_support(example):
    six = {arm: row[:6] for arm, row in example.items()}
    named = decide(document(primary="lfu"), states(six))
    assert [item.baseline for item in named.deciding] == ["lfu"]
    assert named.answer == "Holds"
    # The same six seeds can never settle four corrected comparisons.
    for correction in ("bonferroni", "holm"):
        result = decide(document(correction=correction), states(six))
        assert result.answer == "Not shown"
        assert {item.verdict for item in result.comparisons} == {Verdict.OPEN}


def test_holm_finds_what_a_flat_split_misses():
    draw = random.Random(1)
    noise = [draw.gauss(0, 0.01) for _ in range(8)]
    weak = [0.012, 0.011, 0.013, 0.010, 0.012, -0.0005, 0.011, 0.012]
    table = {"slot": [0.9 + n for n in noise]}
    for name in RIVALS[:3]:
        table[name] = [0.8 + n + 0.001 * i for i, n in enumerate(noise)]
    table["h2o"] = [0.9 + n - w for n, w in zip(noise, weak, strict=True)]
    flat = decide(document(correction="bonferroni"), states(table))
    step = decide(document(correction="holm"), states(table))
    assert flat.answer == "Not shown" and step.answer == "Holds"
    h2o = step.comparisons[-1]
    assert h2o.low == 0.0 and h2o.verdict is Verdict.SMALL


def test_lower_can_be_better(example):
    flipped = {arm: [1 - value for value in row] for arm, row in example.items()}
    result = decide(document(better="lower", correction="bonferroni"), states(flipped))
    same = decide(document(correction="bonferroni"), states(example))
    assert [i.verdict for i in result.comparisons] == [i.verdict for i in same.comparisons]


def test_a_missing_pair_is_never_dropped(example):
    found = states(example)
    lost = next(s for s in found.values() if s.job.arm == "delta" and s.job.seed == 3)
    lost.status = JobStatus.MISSING
    result = decide(document(primary="delta"), found)
    assert result.answer == "Incomplete" and result.comparisons[0].missing_pairs == 1


def items(groups=None):
    """Score 40 questions, in 8 documents of 5, where the documents share their luck."""
    draw = random.Random(2)
    luck = [draw.gauss(0.03, 0.05) for _ in range(8)]
    records, found = {}, {}
    for arm in ("slot", *RIVALS):
        for seed in range(2):
            gain = [luck[i // 5] if arm == "slot" else 0.0 for i in range(40)]
            state = run(arm, seed, 0.5, record={"sha256": f"{arm}{seed}"})
            records[f"{arm}{seed}"] = {
                "items": {"score": [0.5 + g for g in gain]},
                **({"groups": [i // 5 for i in range(40)]} if groups else {}),
            }
            found[state.job.id] = state
    return found, records.__getitem__


def test_claims_about_items_keep_groups_together():
    alone = decide(document(unit="item", primary="h2o"), *items())
    grouped = decide(document(unit="item", primary="h2o"), *items(groups=True))
    one, many = grouped.deciding[0].estimate, alone.deciding[0].estimate
    assert (one.pairs, many.pairs) == (8, 40)
    assert one.mean == pytest.approx(many.mean)
    # Treating questions about one document as independent claims too much certainty.
    assert one.high - one.low > 1.5 * (many.high - many.low)


def test_item_claims_need_item_scores():
    found, _ = items()
    with pytest.raises(ValueError, match="per-item scores"):
        decide(document(unit="item", primary="h2o"), found, lambda sha: {"score": 0.5})
