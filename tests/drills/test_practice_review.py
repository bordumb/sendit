"""Check an entire local practice review in an isolated Sendit workspace."""

import json
import sys
from pathlib import Path

import pytest
from test_versions_cli import ask
from test_versions_cli import repo as repo

from scripts.practice_review import collect


def test_local_review(repo, capsys, monkeypatch):
    code, made = ask(capsys, "new", "practice-review")
    assert code == 0
    monkeypatch.chdir(made["folder"])
    study = Path("study.toml")
    study.write_text(study.read_text().rsplit("[[stages]]", 1)[0])
    template = Path("checks.json")
    template.write_text(
        json.dumps(
            dict(
                pin=["src/**/*.py"],
                checks={
                    "audit": [
                        sys.executable,
                        "-c",
                        "import json,sys; assert json.load(open(sys.argv[1]))['step']==5",
                        "{practice}/weights.json",
                    ],
                },
            )
        )
    )
    out = Path("exports/local-01")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "src"))
    collect(template, out, cli=str(Path(sys.executable).with_name("sendit")))
    collect(template, out, cli="never-execute", verify=True)
    assert json.loads((out / "times.json").read_bytes())["elapsed_s"] > 0
    assert (out / "evidence/review/packet.json").is_file()
    with pytest.raises(FileExistsError):
        collect(template, out, cli="never-execute")
    Path("src/extra.py").write_text("new")
    with pytest.raises(ValueError, match="source"):
        collect(template, out, verify=True)
