"""`sendit new`: a workspace of experiments that run as they are created."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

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
    assert code == 0 and made["study"] == "00001_slot-vs-lfu"
    assert tree(repo / "experiments") == {
        "INDEX.md",
        "sendit.toml",
        ".gitignore",
        "targets/runpod.toml",
        "00001_slot-vs-lfu/study.toml",
        "00001_slot-vs-lfu/README.md",
        "00001_slot-vs-lfu/src/slot_vs_lfu/__init__.py",
        "00001_slot-vs-lfu/src/slot_vs_lfu/runner.py",
    }
    folder = repo / "experiments/00001_slot-vs-lfu"
    for name in ("docs/papers", "docs/notes", "docs/figures", "exports"):
        assert (folder / name).is_dir() and not list((folder / name).iterdir())
    assert not (repo / "experiments/docs").exists()
    (repo / "experiments/sendit.toml").write_text("# mine\n")
    assert ask(capsys, "new", "second")[1]["study"] == "00002_second"
    assert (repo / "experiments/sendit.toml").read_text() == "# mine\n"


def test_the_workspace_is_found_from_anywhere_inside(repo, capsys, monkeypatch):
    ask(capsys, "new", "first")
    monkeypatch.chdir(repo / "experiments/00001_first/src")
    assert ask(capsys, "new", "second")[1]["folder"] == str(repo / "experiments/00002_second")
    monkeypatch.chdir(repo)
    code, made = ask(capsys, "new", "third", "--in", "elsewhere")
    assert code == 0 and made["folder"] == str(repo / "elsewhere/00001_third")


def test_an_empty_experiments_folder_is_used_and_not_nested(repo, capsys, monkeypatch):
    (repo / "experiments").mkdir()
    monkeypatch.chdir(repo / "experiments")
    assert ask(capsys, "new", "first")[1]["folder"] == str(repo / "experiments/00001_first")


@pytest.mark.parametrize("name", ["../x", "/tmp/x", "topic/x", "!!", "a" * 101, "00007_x"])
def test_unusable_names_change_nothing(repo, capsys, name):
    assert ask(capsys, "new", name)[0] == 2
    assert not (repo / "experiments").exists()


def test_a_name_in_use_is_refused(repo, capsys):
    ask(capsys, "new", "first")
    before = tree(repo)
    code, error = ask(capsys, "new", "First")
    assert code == 2 and "00001_first" in error["error"]["message"]
    assert tree(repo) == before


def test_numbers_count_on_from_the_highest(repo, capsys):
    ask(capsys, "new", "first")
    (repo / "experiments/00041_by-hand").mkdir()
    (repo / "experiments/2024_old").mkdir()
    assert ask(capsys, "new", "next")[1]["study"] == "00042_next"


def test_experiments_made_at_the_same_moment_get_their_own_numbers(repo):
    program = "import sys; from sendit.adapters.cli.app import run; sys.exit(run(sys.argv[1:]))"
    words = [sys.executable, "-c", program, "new"]
    made = [subprocess.Popen([*words, f"idea-{n}"], stdout=subprocess.DEVNULL) for n in range(6)]
    assert [one.wait(timeout=60) for one in made] == [0] * 6
    numbers = sorted(p.name[:5] for p in (repo / "experiments").glob("0*"))
    assert numbers == [f"{n:05d}" for n in range(1, 7)]


def test_packages_never_hide_built_in_modules():
    assert [package_name(n) for n in ("random", "class", "2d-fit", "slot-vs-lfu")] == [
        "random_study",
        "class_study",
        "_2d_fit",
        "slot_vs_lfu",
    ]


def test_experiments_share_one_history_and_numbers_are_never_reused(repo, capsys, monkeypatch):
    for name in ("first", "second"):
        folder = ask(capsys, "new", name)[1]["folder"]
        monkeypatch.chdir(folder)
        code, status = ask(capsys, "run", "--practice")
        assert code == 0 and status["study"] == Path(folder).name
    runs = ask(capsys, "status", "--all")[1]
    assert [item["study"] for item in runs] == ["00002_second", "00001_first"]
    assert not (repo / ".sendit").exists() and not (Path(folder) / ".sendit").exists()
    monkeypatch.chdir(repo)
    Path(folder).rename(repo / "gone")
    assert ask(capsys, "new", "second")[1]["study"] == "00003_second"


def test_the_comparison_goes_from_practice_to_an_audited_report(repo, capsys, monkeypatch):
    assert ask(capsys, "new", "mine-vs-rival", "--template", "compare")[0] == 0
    folder = repo / "experiments/00001_mine-vs-rival"
    monkeypatch.chdir(folder)
    # Keep 6 confirm seeds (for statistical power / "Holds") and all 8 README commands,
    # but shrink the tuning grid from 54 jobs to 6 so the drill stays fast.
    study_toml = folder / "study.toml"
    study_toml.write_text(
        study_toml.read_text()
        .replace("steps = 500", "steps = 120")
        .replace("trials_per_arm = 3", "trials_per_arm = 1")
        .replace("space = { lr = [0.03, 0.1, 0.3] }", "space = { lr = [0.1] }")
        .replace("seeds = [1, 2, 3]", "seeds = [1]")
        .replace("repeat_jobs = 1", "repeat_jobs = 0")
    )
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


def test_locked_packages_are_used_on_this_computer_too(repo, capsys, monkeypatch):
    package = repo / "wheel/little_tool"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 41\n")
    (package.parent / "pyproject.toml").write_text(
        '[project]\nname = "little-tool"\nversion = "1"\n'
        '[build-system]\nrequires = []\nbuild-backend = "maker"\nbackend-path = ["."]\n'
    )
    # A build backend of a few lines, so that the test needs no network.
    (package.parent / "maker.py").write_text(
        "import zipfile\n"
        "def build_wheel(folder, config_settings=None, metadata_directory=None):\n"
        "    name, info = 'little_tool-1-py3-none-any.whl', 'little_tool-1.dist-info/'\n"
        "    with zipfile.ZipFile(folder + '/' + name, 'w') as out:\n"
        "        out.write('little_tool/__init__.py')\n"
        "        out.writestr(info + 'METADATA', 'Metadata-Version: 2.1\\n'\n"
        "                     'Name: little-tool\\nVersion: 1\\n')\n"
        "        out.writestr(info + 'WHEEL', 'Wheel-Version: 1.0\\n'\n"
        "                     'Root-Is-Purelib: true\\nTag: py3-none-any\\n')\n"
        "        out.writestr(info + 'RECORD', '')\n"
        "    return name\n"
    )
    ask(capsys, "new", "locked")
    folder = repo / "experiments/00001_locked"
    monkeypatch.chdir(folder)
    (folder / "requirements.lock").write_text(f"little-tool @ {package.parent.as_uri()}\n")
    study = folder / "study.toml"
    study.write_text(
        study.read_text() + '\n[environment]\npython = "3.12"\nlock = "requirements.lock"\n'
    )
    runner = folder / "src/locked/runner.py"
    runner.write_text(
        runner.read_text().replace("import json\n", "import json\n\nimport little_tool\n", 1)
    )
    # `uv run` activates its own environment, which must stay as it was.
    active = repo / "active"
    subprocess.run(["uv", "venv", "-q", "-p", "3.12", active], check=True)
    before = tree(active)
    monkeypatch.setenv("VIRTUAL_ENV", str(active))
    code, status = ask(capsys, "run", "--practice")
    assert code == 0 and status["outcome"] == "done", status
    assert {path for path in tree(active) if "__pycache__" not in path} == before
