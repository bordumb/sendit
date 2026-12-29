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


@pytest.fixture
def locked_review(repo, capsys, monkeypatch):
    code, made = ask(capsys, "new", "review-again")
    assert code == 0
    monkeypatch.chdir(made["folder"])
    study = Path("study.toml")
    study.write_text(
        study.read_text().rsplit("[[stages]]", 1)[0]
        + f'\n[environment]\npython = "3.{sys.version_info.minor}"\nlock = "requirements.lock"\n'
    )
    Path("requirements.lock").write_text("# no dependencies\n")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "src"))


def test_recheck_after_verifier_failure(locked_review, capsys):
    study = Path("study.toml")
    verifier = Path("verify.py")
    verifier.write_text("raise SystemExit(1)\n")
    template = Path("checks.json")
    template.write_text(
        json.dumps(
            dict(
                pin=["src/**/*.py", "verify.py"],
                precheck={"schedule": [sys.executable, "-c", "print('ok')"]},
                fixture={"peak": [sys.executable, "-c", "print('ok')"]},
                verifier_only=["verify.py"],
                checks={"audit": [sys.executable, "verify.py", "{practice}/weights.json"]},
            )
        )
    )
    out, follow = Path("exports/local-01"), Path("exports/local-02")
    with pytest.raises(ValueError, match="checks failed"):
        collect(template, out, cli=str(Path(sys.executable).with_name("sendit")))
    failed = out / "evidence/review/packet.json"
    initial = failed.read_bytes()
    verifier.write_text("import sys,json\nassert json.load(open(sys.argv[1]))['step']==5\n")
    collect(template, out, cli="never-execute", explain=True)
    assert "verify.py" in capsys.readouterr().out
    collect(template, follow, cli="never-execute", recheck=out)
    collect(template, follow, cli="never-execute", recheck=out, verify=True)
    assert failed.read_bytes() == initial
    assert not (follow / "practice.json").exists()
    for phase in ["precheck", "fixture", "evidence"]:
        assert (
            json.loads((follow / phase / "review/packet.json").read_bytes())["status"] == "passed"
        )

    for path, replacement in [
        (study, study.read_text().replace("seeds = [1]", "seeds = [2]")),
        (Path("requirements.lock"), "# replaced"),
        (Path("src/review_again/runner.py"), "changed"),
        (template, template.read_text() + "\n"),
    ]:
        saved = path.read_bytes()
        path.write_text(replacement)
        with pytest.raises(ValueError, match="fresh practice"):
            collect(template, out, explain=True)
        path.write_bytes(saved)

    # A file omitted from a narrow pin pattern is still in the actual job bundle.
    extra = Path("src/review_again/constants.txt")
    extra.write_text("changed")
    with pytest.raises(ValueError, match="job ID"):
        collect(template, out, explain=True)
    extra.unlink()
    (out / "artifacts/weights.json").write_text("{}")
    with pytest.raises(ValueError, match="artifacts"):
        collect(template, follow, recheck=out, verify=True)


def test_adopt_unchanged_legacy_packet(locked_review):
    verifier = Path("verify.py")
    verifier.write_text("print('audited')\n")
    legacy, extended = Path("checks.json"), Path("extended.json")
    config = dict(pin=["src/**/*.py", "verify.py"], checks={"audit": [sys.executable, "verify.py"]})
    legacy.write_text(json.dumps(config))
    out, follow = Path("exports/practice"), Path("exports/recheck")
    collect(legacy, out, cli=str(Path(sys.executable).with_name("sendit")))
    config.update(verifier_only=["verify.py"], fixture={"peak": [sys.executable, "-c", "print(1)"]})
    config["checks"]["reference"] = [sys.executable, "-c", "print(2)"]
    extended.write_text(json.dumps(config))
    collect(extended, follow, cli="never-execute", recheck=out, original_template=legacy)
    collect(extended, follow, recheck=out, original_template=legacy, verify=True)
    assert (follow / "evidence/review/audit.log").read_text() == "audited\n"
    assert (follow / "evidence/review/reference.log").read_text() == "2\n"

    verifier.write_text("print('different')\n")
    with pytest.raises(ValueError, match="source"):
        collect(extended, out, original_template=legacy, explain=True)
    verifier.write_text("print('audited')\n")
    del config["checks"]["audit"]
    extended.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="preserve original"):
        collect(extended, out, original_template=legacy, explain=True)
