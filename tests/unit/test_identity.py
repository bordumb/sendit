"""Spec 0001 section 4: what changes a job's ID and what does not."""

import shutil

import pytest
from conftest import Project

from sendit.application.bundling import BundleError, build_archive, collect_sources
from sendit.application.compiler import Compiler, SealedDataError, Selection, gather_facts
from sendit.domain.primitives import canonical_digest


def changed(before, after):
    return {key for key in after if before.get(key) != after[key]}


def test_adding_a_seed_keeps_every_existing_job(project):
    before = project.jobs()
    project.edit("seeds = [1, 2]", "seeds = [1, 2, 3]")
    assert changed(before, project.jobs()) == {"seed-3-train", "seed-3-score"}


def test_changing_a_dataset_reruns_only_the_stages_that_read_it(project):
    before = project.jobs()
    project.words.write_text("one two four")
    project.write()
    assert changed(before, project.jobs()) == {"seed-1-score", "seed-2-score"}


def test_a_dataset_that_does_not_match_its_hash_is_refused(project):
    project.words.write_text("tampered")
    with pytest.raises(ValueError, match="does not match its hash"):
        project.jobs()


def test_ids_do_not_depend_on_the_checkout_folder(project, tmp_path):
    before = project.jobs()
    shutil.copytree(project.root, tmp_path / "elsewhere/deeper")
    clone = Project.__new__(Project)
    clone.root = tmp_path / "elsewhere/deeper"
    clone.study = clone.root / "study.toml"
    assert clone.jobs() == before


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("bonus = 1", "bonus = 2"),
        ("bonus = 1", "bonus = 1.0"),
        ("[code]", "[environment]\nenv = { FLAG = '1' }\n\n[code]"),
        ("[code]", "[environment]\npython = '3.11'\n\n[code]"),
    ],
)
def test_params_and_environment_change_every_id(project, old, new):
    before = project.jobs()
    project.edit(old, new)
    assert changed(before, project.jobs()) == set(before)


def test_timeouts_and_resources_do_not_change_ids(project):
    before = project.jobs()
    project.edit('timeout = "60s"', 'timeout = "90s"\nresources = { cpus = 2 }')
    assert project.jobs() == before


def test_a_stage_can_narrow_the_code_it_depends_on(project):
    (project.root / "src/tiny/train_only.py").write_text("A = 1")
    project.edit('name = "score"', 'name = "score"\ninclude = ["tiny/runner.py"]')
    before = project.jobs()
    (project.root / "src/tiny/train_only.py").write_text("A = 2")
    after = project.jobs()
    # The score job still changes, because the train job it reads from changed.
    assert changed(before, after) == set(before)


def test_field_framing_keeps_different_trees_apart():
    assert canonical_digest(["ab", "c"]) != canonical_digest(["a", "bc"])
    assert canonical_digest([1]) != canonical_digest(["1"])
    assert canonical_digest([True]) != canonical_digest([1])
    assert canonical_digest({"a": [1, 2]}) == canonical_digest({"a": (1, 2)})


def test_numeric_axes_override_params(project):
    project.edit("seeds = [1, 2]", "seeds = [1]\n\n[matrix.axes]\nbonus = [1, 5]\nlr = [0.1]")
    document = project.document()
    plan = Compiler(document, gather_facts(document, project.root)).plan(Selection())
    train = {job.key: job.params for job in plan.jobs if job.stage == "train"}
    assert train == {
        "seed-1-bonus-1-lr-0.1-train": {"bonus": 1},
        "seed-1-bonus-5-lr-0.1-train": {"bonus": 5},
    }


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("fast.so", b"\x7fELF", "compiled"),
        ("table.npz", b"PK", "looks like data"),
        ("keys.py", b"KEY = 'AKIAABCDEFGHIJKLMNOP'", "secret"),
        ("huge.txt", b"x" * (3 * 1024 * 1024), "too large"),
    ],
)
def test_the_bundler_stops_instead_of_skipping(project, name, content, message):
    (project.root / "src/tiny" / name).write_bytes(content)
    with pytest.raises(BundleError, match=message):
        project.jobs()


def test_data_listed_on_purpose_is_allowed(project):
    (project.root / "src/tiny/table.npz").write_bytes(b"PK")
    project.edit('include = ["tiny"]', 'include = ["tiny"]\nallow_data = ["tiny/table.npz"]')
    assert project.jobs()


def test_links_out_of_the_code_folder_are_refused(project):
    (project.root / "src/tiny/outside.py").symlink_to(project.words)
    with pytest.raises(BundleError, match="outside the code folder"):
        project.jobs()


def test_executable_bits_are_part_of_the_code(project):
    before = project.jobs()
    project.runner.chmod(0o755)
    assert changed(before, project.jobs()) == set(before)


def test_archives_are_byte_identical(project):
    files = collect_sources(project.root / "src", ["tiny"])
    first = build_archive(files)
    project.runner.touch()
    assert build_archive(collect_sources(project.root / "src", ["tiny"])) == first


def test_sealed_data_is_refused_outside_confirm(project):
    project.write(extra='\n[[datasets]]\nname = "exam"\npath = "data/exam.txt"\nsealed = true\n')
    assert project.jobs()
    project.edit('datasets = ["words"]', 'datasets = ["words", "exam"]')
    with pytest.raises(SealedDataError, match="only a confirm run"):
        project.jobs()


def test_study_wide_stage_waits_for_every_seed(project):
    project.write(extra='\n[[stages]]\nname = "summary"\nneeds = ["score"]\nscope = "study"\n')
    document = project.document()
    plan = Compiler(document, gather_facts(document, project.root)).plan(Selection())
    summary = next(job for job in plan.jobs if job.stage == "summary")
    assert [parent.key for parent in summary.parents] == ["seed-1-score", "seed-2-score"]
