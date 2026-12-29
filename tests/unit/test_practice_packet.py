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


def test_offline_failure_stops_before_practice(inputs):
    from scripts.practice_review import collect

    template = inputs[0]
    out = Path("exports/first")
    config = json.loads(template.read_bytes())
    config["precheck"] = {"gradient": [sys.executable, "-c", "raise SystemExit(2)"]}
    write(template, config)
    with pytest.raises(ValueError, match="checks failed"):
        collect(template, out, cli="never-execute")
    failed = json.loads((out / "precheck/review/packet.json").read_bytes())
    assert failed["checks"]["gradient"]["exit_code"] == 2
    assert not (out / "practice.json").exists()


@pytest.mark.parametrize(
    "argv", [["sendit", "run"], ["echo", "{practice}"], [], ["echo", "{seed}"]]
)
def test_invalid_fixture_blocks_precheck(inputs, argv):
    from scripts.practice_review import collect

    template = inputs[0]
    config = json.loads(template.read_bytes())
    config.update(fixture={"peak": argv}, precheck={"schedule": ["never-execute"]})
    write(template, config)
    out = Path("exports/offline")
    with pytest.raises(ValueError):
        collect(template, out, cli="never-execute")
    assert not (out / "precheck").exists()


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_fixture_reserves_cpus_and_blocks_on_failure(inputs, monkeypatch, workers):
    import time

    from scripts import practice_review

    study = Path("study.toml")
    study.write_text(study.read_text() + "resources = {cpus=2}\n")
    template = inputs[0]
    config = json.loads(template.read_bytes())
    config.update(
        workers=workers,
        fixture={
            "peak": [
                sys.executable,
                "-c",
                "from pathlib import Path; Path('started').touch(); raise SystemExit(1)",
            ],
        },
    )
    write(template, config)
    out = Path("exports/fixture")
    calls = []

    def capture(cli, path, *args):
        calls.append(args[0])
        assert workers > 2
        deadline = time.monotonic() + 3
        while not Path("started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert Path("started").exists()
        result = json.loads(inputs[1].read_bytes()) | {"run": "r42-123abc"}
        write(path, result)
        return result

    monkeypatch.setattr(practice_review, "capture", capture)
    with pytest.raises(ValueError, match="checks failed"):
        practice_review.collect(template, out)
    assert calls == (["run", "files"] if workers > 2 else [])
    failed = json.loads((out / "fixture/review/packet.json").read_bytes())
    assert failed["workers"] == (workers - 2 if workers > 2 else workers)
    assert failed["status"] == "failed"
    assert not (out / "evidence").exists()


@pytest.mark.parametrize(
    "paths", [["src/model.py"], ["requirements.lock"], ["study.toml"], ["other.py"], []]
)
def test_rejects_ambiguous_verifier_only(inputs, paths):
    from scripts.practice_review import collect

    study = Path("study.toml")
    study.write_text(
        study.read_text().replace(
            "[environment]", 'entrypoint="model:run"\n[code]\ninclude=["src"]\n[environment]'
        )
    )
    template = inputs[0]
    write(template, json.loads(template.read_bytes()) | {"verifier_only": paths})
    with pytest.raises(ValueError, match="verifier_only"):
        collect(template, Path("exports/first"), cli="never-execute")
