"""Local review evidence must bind a fresh first attempt and all declared inputs."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from scripts.practice_packet import build, execute


def write(path, obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "00001_probe"
    root.mkdir()
    monkeypatch.chdir(root)
    Path("study.toml").write_text("""[study]
name="00001_probe"
[environment]
python="3.12"
lock="requirements.lock"
[practice]
seeds=[7]
[[stages]]
name="fit"
outputs=[{name="scores",path="scores"}]
""")
    Path("requirements.lock").write_text("data")
    Path("src").mkdir()
    Path("src/model.py").write_text("")
    Path("export").mkdir()
    scores = Path("export/scores")
    scores.write_text("42")
    template, status, files = map(Path, ["template.json", "status.json", "files.json"])
    write(
        template,
        dict(
            pin=["src/**/*.py"],
            checks={
                "read": [
                    sys.executable,
                    "-c",
                    "import sys; assert sys.argv[1:]==['export','7'];print(open('export/scores').read())",
                    "{practice}",
                    "{seed}",
                ]
            },
        ),
    )
    write(
        status,
        dict(
            study=root.name,
            environment=dict(python="3.12", lock_sha256=hashlib.sha256(b"data").hexdigest()),
            run="r1",
            mode="practice",
            purpose="run",
            target={"backend": "local"},
            active=False,
            outcome="done",
            spent_usd=0.0,
            reused=0,
            jobs=dict(total=1, done=1),
            job_list=[
                dict(status="done", attempt=1, resumed_from=None, reused=False, seed=7, stage="fit")
            ],
        ),
    )
    write(files, dict(run="r1", out=str(scores.parent.absolute()), copied=[str(scores.absolute())]))
    return template, status, files


def test_round_trip_and_no_overwrite(inputs):
    out = Path("trial")
    execute(*inputs, out)
    assert (out / "review/read.log").read_text() == "42\n"
    execute(*inputs, out, verify=True)
    with pytest.raises(FileExistsError):
        execute(*inputs, out)


@pytest.mark.parametrize(
    "name",
    ["src/model.py", "src/new.py", "requirements.lock", "export/scores", "trial/review/read.log"],
)
def test_changed_evidence(inputs, name):
    out = Path("trial")
    execute(*inputs, out)
    Path(name).write_text("changed")
    with pytest.raises(ValueError):
        execute(*inputs, out, verify=True)


@pytest.mark.parametrize(
    "idx,change",
    [
        (1, dict(mode="run")),
        (1, dict(reused=1)),
        (1, dict(active=True)),
        (1, dict(outcome="failed")),
        (1, dict(study="other")),
        (1, dict(target=dict(backend="runpod"))),
        (1, dict(spent_usd=0.1)),
        (2, dict(run="other")),
        (2, dict(copied=[])),
        (0, dict(pin=["missing.py"])),
        (0, dict(pin=["../escape"])),
        (0, dict(pin=[".sendit/*"])),
        (0, dict(inputs={})),
    ],
)
def test_inconsistent(inputs, idx, change):
    f = inputs[idx]
    write(f, json.loads(f.read_bytes()) | change)
    with pytest.raises(ValueError):
        build(*inputs)


@pytest.mark.parametrize(
    "change",
    [
        dict(attempt=2),
        dict(attempt=True),
        dict(resumed_from=0),
        dict(reused=True),
        dict(seed=8),
        dict(stage="other"),
    ],
)
def test_not_fresh(inputs, change):
    obj = json.loads(inputs[1].read_bytes())
    obj["job_list"][0].update(change)
    write(inputs[1], obj)
    with pytest.raises(ValueError):
        build(*inputs)


def test_symlinks(inputs):
    Path("src/linked.py").symlink_to("model.py")
    with pytest.raises(ValueError):
        build(*inputs)


def test_unlisted_file_and_wrong_python(inputs):
    p = Path("export/unlisted")
    p.write_text("x")
    with pytest.raises(ValueError, match="unexpected files"):
        build(*inputs)
    p.unlink()
    doc = json.loads(inputs[1].read_bytes())
    doc["environment"]["python"] = "3.11"
    write(inputs[1], doc)
    with pytest.raises(ValueError, match="Python"):
        build(*inputs)


def test_export_from_different_job(inputs):
    p = Path("export/record.json")
    write(p, {"loss": 0.2})
    summary = json.loads(inputs[1].read_bytes())
    summary["job_list"][0]["values"] = {"loss": 0.4}
    write(inputs[1], summary)
    files = json.loads(inputs[2].read_bytes())
    files["copied"].append(str(p.absolute()))
    write(inputs[2], files)
    with pytest.raises(ValueError, match="metrics"):
        build(*inputs)


@pytest.mark.parametrize("problem", ["source", "failed", "remote", "different"])
def test_review_stops_before_export(inputs, monkeypatch, problem):
    from scripts import practice_review

    def changed(cli, path, *args):
        assert args == ("run", "--practice")
        data = json.loads(inputs[1].read_bytes())
        data["run"] = "r42-123abc"
        if problem == "source":
            Path("src/model.py").write_text("different")
        elif problem == "failed":
            data["outcome"] = "failed"
        elif problem == "remote":
            data["target"]["backend"] = "runpod"
        else:
            data["study"] = "another"
        write(path, data)
        return data

    monkeypatch.setattr(practice_review, "capture", changed)
    out = Path("exports/test")
    with pytest.raises(ValueError, match="mismatched"):
        practice_review.collect(inputs[0], out)
    assert (out / "practice.json").is_file()
    assert not (out / "files.json").exists()


@pytest.mark.parametrize(
    "location", ["../outside", "exports/.sendit/review", "exports", "src/test"]
)
def test_review_rejects_unsafe_outputs(inputs, location):
    from scripts.practice_review import collect

    with pytest.raises(ValueError):
        collect(inputs[0], Path(location), cli="never-execute")
