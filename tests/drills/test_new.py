"""`sendit new`: a workspace of experiments that run as they are created."""

import json
import os
import signal
import time

import pytest
from fakes.aws import stop_agent

from sendit.adapters.cli.app import run
from sendit.adapters.cli.templates import package_name
from sendit.adapters.home import Home


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository without a workspace."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SENDIT_HOME", raising=False)
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    monkeypatch.chdir(root)
    yield root
    home = root / "experiments/.sendit"
    if home.is_dir():
        if door := Home(home).read_door():
            os.kill(door["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 10
            while Home(home).busy() and time.monotonic() < deadline:
                time.sleep(0.05)
        for folder in home.glob("nodes/*"):
            stop_agent(folder)


def ask(capsys, *words):
    code = run([*words, "--json"])
    return code, json.loads(capsys.readouterr().out)


def tree(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_the_first_experiment_creates_the_workspace(repo, capsys):
    code, made = ask(capsys, "new", "Slot vs LFU")
    assert code == 0 and made["study"] == "slot-vs-lfu"
    assert tree(repo / "experiments") == {
        "sendit.toml",
        ".gitignore",
        "targets/runpod.toml",
        "slot-vs-lfu/study.toml",
        "slot-vs-lfu/README.md",
        "slot-vs-lfu/src/slot_vs_lfu/__init__.py",
        "slot-vs-lfu/src/slot_vs_lfu/runner.py",
    }
    folder = repo / "experiments/slot-vs-lfu"
    for name in ("docs/papers", "docs/notes", "docs/figures", "exports"):
        assert (folder / name).is_dir() and not list((folder / name).iterdir())
    assert not (repo / "experiments/docs").exists()
    (repo / "experiments/sendit.toml").write_text("# mine\n")
    assert ask(capsys, "new", "memory/second")[0] == 0
    assert (repo / "experiments/memory/second/study.toml").is_file()
    assert (repo / "experiments/sendit.toml").read_text() == "# mine\n"


def test_the_workspace_is_found_from_anywhere_inside(repo, capsys, monkeypatch):
    ask(capsys, "new", "first")
    monkeypatch.chdir(repo / "experiments/first/src")
    assert ask(capsys, "new", "second")[1]["workspace"] == str(repo / "experiments")
    monkeypatch.chdir(repo)
    code, made = ask(capsys, "new", "third", "--in", "elsewhere")
    assert code == 0 and made["workspace"] == str(repo / "elsewhere")


def test_an_empty_experiments_folder_is_used_and_not_nested(repo, capsys, monkeypatch):
    (repo / "experiments").mkdir()
    monkeypatch.chdir(repo / "experiments")
    assert ask(capsys, "new", "first")[1]["folder"] == str(repo / "experiments/first")


@pytest.mark.parametrize("name", ["../outside", "/tmp/x", "data", "targets/x", "!!", "a" * 101])
def test_unusable_names_change_nothing(repo, capsys, name):
    assert ask(capsys, "new", name)[0] == 2
    assert not (repo / "experiments").exists()


def test_names_in_use_are_refused(repo, capsys):
    ask(capsys, "new", "first")
    before = tree(repo)
    assert ask(capsys, "new", "first")[0] == 2
    code, error = ask(capsys, "new", "topic/first")
    assert code == 2 and "already uses the study name" in error["error"]["message"]
    assert "cannot hold others" in ask(capsys, "new", "first/inner")[1]["error"]["message"]
    assert tree(repo) == before


def test_packages_never_hide_built_in_modules():
    assert [package_name(n) for n in ("random", "class", "2d-fit", "slot-vs-lfu")] == [
        "random_study",
        "class_study",
        "_2d_fit",
        "slot_vs_lfu",
    ]


def test_experiments_share_one_history_and_old_names_stay_taken(repo, capsys, monkeypatch):
    for name in ("first", "second"):
        ask(capsys, "new", name)
        monkeypatch.chdir(repo / "experiments" / name)
        code, status = ask(capsys, "run", "--practice")
        assert code == 0 and status["study"] == name
    runs = ask(capsys, "status", "--all")[1]
    assert [item["study"] for item in runs] == ["second", "first"]
    assert not (repo / ".sendit").exists() and not (repo / "experiments/first/.sendit").exists()
    monkeypatch.chdir(repo)
    (repo / "experiments/first").rename(repo / "gone")
    code, error = ask(capsys, "new", "first")
    assert code == 2 and "already has runs" in error["error"]["message"]


def test_the_comparison_goes_from_practice_to_an_audited_report(repo, capsys, monkeypatch):
    assert ask(capsys, "new", "mine-vs-rival", "--template", "compare")[0] == 0
    folder = repo / "experiments/mine-vs-rival"
    monkeypatch.chdir(folder)
    readme = (folder / "README.md").read_text()
    steps = [line.split()[1:] for line in readme.splitlines() if line.startswith("sendit ")]
    assert len(steps) == 8
    for words in steps[:-1]:
        extra = ["--yes"] if words[0] == "freeze" else []
        code = run([*words, *extra])
        out = capsys.readouterr()
        assert code == 0, (words, out.out[-1500:], out.err[-1500:])
    code, report = ask(capsys, *steps[-1])
    assert code == 0
    assert report["claims"][0]["answer"] == "Holds", report["claims"][0]
    found = {label["title"] for label in report["labels"]}
    assert found == {"No outside timestamp"}


def test_a_study_made_by_init_inside_a_repository_finds_its_target(repo, capsys, monkeypatch):
    from sendit.adapters.client import Client

    assert ask(capsys, "init", "alone")[0] == 0
    client = Client(repo / "alone")
    assert client.settings.project == repo / "alone"
    assert (client.settings.project / "targets/runpod.toml").is_file()
