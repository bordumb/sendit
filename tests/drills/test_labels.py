"""Warning labels: one real finished study, then one fact changed at a time."""

import copy
from dataclasses import replace

import pytest
from lab import Lab

from sendit.adapters import statistics
from sendit.application.history import History, Read
from sendit.application.labels import labels
from sendit.application.report import make_case
from sendit.domain.jobs import DataPart, JobKind
from sendit.domain.ledger import SYSTEM, EntryType
from sendit.domain.study import Reference, Resources


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    found = Lab(tmp_path_factory.mktemp("labels") / "lab")
    found.tune()
    found.seal()
    found.freeze()
    found.confirmed = found.confirm()
    found.history = History.read("memory", found.entries())
    yield found
    found.close()


def look(finished, document=None, history=None, case=None, **plan_changes):
    """Build the case again with something changed, and return its labels by title."""
    past = copy.deepcopy(finished.history)
    if history:
        history(past)
    plan = next(reversed(past.plans.values()))
    changes = dict(plan_changes)
    if document:
        changes["document"] = plan.plan.document.model_copy(update=document(plan.plan.document))
    old, plan.plan = plan.id, plan.plan.model_copy(update=changes)
    # A changed plan has another ID, so its run and what it opened move along.
    past.plans[plan.id] = past.plans.pop(old)
    past.order = [plan.id if name == old else name for name in past.order]
    past.reads = [replace(r, plan=plan.id) if r.plan == old else r for r in past.reads]
    for run in past.runs.values():
        if run.submission.frozen == old:
            run.submission = run.submission.model_copy(update={"frozen": plan.id})
    made = make_case(past, plan, statistics.find, lambda sha: {})
    if case:
        made = case(made)
    return {label.title: label for label in labels(made)}


def arms(document, name, **changes):
    new = [a.model_copy(update=changes) if a.name == name else a for a in document.arms]
    return {"arms": tuple(new)}


def claim(**changes):
    return lambda document: {"claims": (document.claims[0].model_copy(update=changes),)}


def test_the_untouched_study_has_only_the_expected_labels(finished):
    assert set(look(finished)) == {"Not audited", "Code checks not run", "No outside timestamp"}


def test_a_baseline_with_published_settings_is_named(finished):
    found = look(finished, lambda d: arms(d, "lfu", published_settings=True))
    assert "lfu" in found["Baseline not tuned here"].detail


def test_a_baseline_that_misses_its_published_result_is_named(finished):
    right = Reference(value=0.5, tolerance=0.3, source="the paper")
    wrong = Reference(value=0.99, tolerance=0.01, source="the paper")
    title = "Baseline misses its published result"
    assert title not in look(finished, lambda d: arms(d, "h2o", reference=right))
    found = look(finished, lambda d: arms(d, "h2o", reference=wrong))
    assert "0.99 ± 0.01 in: the paper" in found[title].detail


def test_deciding_against_a_weak_rival_is_noticed(finished):
    title = "Named rival was not the strongest"
    assert title not in look(finished)
    found = look(finished, claim(primary="lfu"))
    assert "h2o scored better" in found[title].detail


def test_a_win_smaller_than_the_repeat_noise_is_serious(finished):
    def shaky(case):
        def move(reading):
            again = reading.job.kind is JobKind.REPEAT
            return replace(reading, value=reading.value - 0.9) if again else reading

        found = {name: [move(r) for r in rows] for name, rows in case.found.items()}
        return replace(case, found=found)

    label = look(finished, case=shaky)["Smaller than repeat noise"]
    assert label.level == "serious"


def test_test_data_used_by_an_earlier_plan_is_noticed(finished):
    used = finished.history.reads[0]

    def earlier(seq):
        old = Read(used.dataset, used.sha256, "r0", "older", "j", 1.0, seq, SYSTEM)
        return lambda past: past.elsewhere.append(old)

    assert "exam by 1" in look(finished, history=earlier(1))["Test data reused"].detail
    # What another plan does later does not change this result.
    assert "Test data reused" not in look(finished, history=earlier(10**9))


def test_pairs_on_different_gpus_are_counted(finished):
    def on_gpus(models):
        def change(case):
            states = {}
            for key, state in case.states.items():
                state = copy.copy(state)
                state.job = state.job.model_copy(update={"resources": Resources(gpus=1)})
                state.result = {**state.result, "gpu_model": models[state.job.arm]}
                states[key] = state
            return replace(case, states=states)

        return change

    title = "Mixed GPU models within a pair"
    same = {"slot": "A", "lfu": "A", "h2o": "A"}
    assert title not in look(finished, case=on_gpus(same))
    found = look(finished, case=on_gpus({**same, "h2o": "B"}))
    assert found[title].detail.startswith("6 seeds")


def test_choices_made_by_hand_are_noted(finished):
    def by_hand(document):
        confirm = document.confirm.model_copy(update={"seed_list": (1, 2, 3, 4, 5, 6)})
        return {"confirm": confirm}

    source = finished.history.plans[finished.history.order[-1]].plan.source
    found = look(finished, source=source.model_copy(update=by_hand(source)))
    assert "Seeds chosen by hand" in found
    found = look(finished, claim(test="lab:my_test"))
    assert found["Custom statistics"].claims == ("beats-rivals",)


def test_what_the_experiment_could_see_is_noted(finished):
    found = look(finished, lambda d: {"evaluator": None})
    assert "computed its own score" in found["Labels were visible to the experiment"].detail

    def whole(case):
        jobs = tuple(
            job.model_copy(
                update={
                    "datasets": tuple(
                        d.model_copy(update={"part": DataPart.WHOLE, "sealed": False})
                        for d in job.datasets
                    )
                }
            )
            for job in case.plan.plan.jobs
        )
        case.plan.plan = case.plan.plan.model_copy(update={"jobs": jobs})
        return case

    found = look(finished, case=whole)
    assert "exam" in found["Labels were visible to the experiment"].detail
    assert "Test data was not sealed" in found
    public = lambda d: {  # noqa: E731
        "datasets": tuple(x.model_copy(update={"public": True}) for x in d.datasets)
    }
    assert "exam" in look(finished, public)["Public data a pretrained model may have seen"].detail


def test_a_claim_about_items_says_it_covers_one_set_of_models(finished):
    def only_items(case):
        document = case.plan.plan.document
        update = claim(unit="item")(document)
        case.plan.plan = case.plan.plan.model_copy(
            update={"document": document.model_copy(update=update)}
        )
        return case

    assert "One set of trained models" in look(finished, case=only_items)


def test_arms_take_turns_over_time(finished):
    plan = finished.history.plans[finished.history.order[-1]].plan
    started = [
        entry.data["job_id"]
        for entry in finished.entries(EntryType.ATTEMPT_STARTED)
        if entry.run == finished.confirmed["run"]
    ]
    jobs = {job.id: job for job in plan.jobs}
    order = [jobs[i] for i in started if jobs[i].stage == "train"]
    pairs = [job for job in order if job.kind is not JobKind.REPEAT]
    # Each group of three neighbours is one seed with every arm, so slow drift hits all arms.
    for start in range(0, len(pairs), 3):
        group = pairs[start : start + 3]
        assert len({job.seed for job in group}) == 1
        assert {job.arm for job in group} == {"slot", "lfu", "h2o"}


def test_the_authors_own_summary_adds_and_never_replaces(finished):
    (finished.root / "src/lab/words.py").write_text(
        "def tell(report):\n"
        "    report['claims'].clear()\n"
        "    return 'My view of ' + str(report['runs']['confirm']['planned']) + ' jobs'\n"
    )
    finished.edit("[study]", '[study]\nsummarizer = "lab.words:tell"')
    report = finished.report()
    text = finished.client.analysis(finished.study, report)
    assert text == f"My view of {report['runs']['confirm']['planned']} jobs"
    assert report["claims"], "the summarizer only gets a copy"
    finished.edit("lab.words:tell", "lab.words:missing")
    assert finished.client.analysis(finished.study, report).startswith("It failed:")
