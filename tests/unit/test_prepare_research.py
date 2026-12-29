"""Blind packet generation and verification have no workflow dependency."""

import hashlib
import json

import pytest

from scripts.prepare_research import ROLES, prepare


@pytest.fixture
def source(tmp_path):
    contract = dict(
        question="Does the fixture survive a round trip?",
        contrasts=["original versus restored, paired by row"],
        interface={"item": {"dtype": "int64", "axes": ["row"]}},
        acceptance_tests=["All identifiers must match."],
        stop_conditions=["A row is missing."],
        roles={r: dict(task=f"Implement {r}.", files=[f"src/{r}.py"]) for r in ROLES},
        prior_evidence=["exports/never-open.json"],
        blind_files=["schema.txt"],
        next_options={"Mismatch": "Inspect decoding.", "Exact": "Consider more columns."},
    )
    (tmp_path / "schema.txt").write_text("row")
    path = tmp_path / "design.json"
    path.write_text(json.dumps(contract))
    return path


def test_packet_is_reproducible_and_never_requires_outcomes(source, tmp_path):
    out = tmp_path / "handoff"
    out.mkdir()
    log = out / "task.log"
    log.touch()
    packet = prepare(source, out)
    assert not log.read_bytes()
    assert (packet / "contract.json").read_bytes() == source.read_bytes()
    manifest = json.loads((packet / "manifest.json").read_bytes())
    assert manifest["blind_sha256"] == {"schema.txt": hashlib.sha256(b"row").hexdigest()}
    brief = (packet / "brief.md").read_text()
    assert "int64" in brief and "Mismatch" in brief and "Exact" in brief
    for role in ROLES:
        text = (packet / f"{role}.md").read_text()
        assert manifest["input_sha256"] in text and manifest["input_sha256"] in brief
        assert f"Implement {role}." in text
        assert [r for r in ROLES if f"src/{r}.py" in text] == [role]
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports/never-open.json").write_bytes(b"unrelated")
    again = prepare(source, tmp_path / "again")
    for path in packet.iterdir():
        assert path.read_bytes() == (again / path.name).read_bytes()
    with pytest.raises(FileExistsError):
        prepare(source, out)
    assert prepare(source, out, verify=True) == packet


@pytest.mark.parametrize(
    "file",
    ["design.json", "schema.txt", "packet/model.md", "packet/manifest.json", "packet/extra"],
)
def test_drift_is_read_only(source, tmp_path, file):
    prepare(source, tmp_path)
    path = tmp_path / file
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="changed"):
        prepare(source, tmp_path, verify=True)
    assert path.read_bytes().endswith(b" ")


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c.update(question=" "),
        lambda c: c.update(acceptance_tests=[]),
        lambda c: c.pop("stop_conditions"),
        lambda c: c.update(next_options={}),
        lambda c: c.update(launch=True),
        lambda c: c["interface"]["item"].pop("dtype"),
        lambda c: c["interface"]["item"].update(axes="row"),
        lambda c: c["roles"].pop("verifier"),
        lambda c: c["roles"]["model"].update(files=["SRC/Scorer.py"]),
        lambda c: c["roles"]["model"].update(files=["src"]),
        lambda c: c["roles"]["model"].update(files=["../other"]),
        lambda c: c.update(blind_files=["./schema.txt"]),
        lambda c: c.update(blind_files=[".sendit/run"]),
        lambda c: c.update(blind_files=["exports/main.json"]),
        lambda c: c.update(blind_files=["/tmp/output"]),
        lambda c: c.update(blind_files=["link.txt"]),
        lambda c: c.update(blind_files=c["blind_files"] * 2),
    ],
)
def test_invalid_inputs_leave_no_packet(source, tmp_path, change):
    (tmp_path / "link.txt").symlink_to("schema.txt")
    contract = json.loads(source.read_bytes())
    change(contract)
    source.write_text(json.dumps(contract))
    with pytest.raises(ValueError):
        prepare(source, tmp_path)
    assert not (tmp_path / "packet").exists()


def test_duplicate_keys_rejected(source, tmp_path):
    source.write_text('{"question":"different",' + source.read_text()[1:])
    with pytest.raises(ValueError, match="duplicate"):
        prepare(source, tmp_path)


def test_never_create_history(source, tmp_path):
    with pytest.raises(ValueError, match="history"):
        prepare(source, tmp_path / ".sendit")
    assert not (tmp_path / ".sendit").exists()


@pytest.mark.parametrize(
    "shape,dtype", [((8, 0), "float32"), ((8, 1, 32), "float32"), ((8, 0, 32), "float64")]
)
def test_fixture_requires_full_axes_and_precision(shape, dtype):
    from types import SimpleNamespace

    from scripts.prepare_research import check_fixture

    api = {"keys": {"dtype": "float32", "axes": ["history", "delay", "feature"]}}
    sizes = dict(history=8, delay=0, feature=32)
    good = {"keys": SimpleNamespace(shape=(8, 0, 32), dtype="float32")}
    check_fixture(api, good, sizes)
    with pytest.raises(ValueError, match="keys expected"):
        check_fixture(api, {"keys": SimpleNamespace(shape=shape, dtype=dtype)}, sizes)


@pytest.mark.parametrize(
    "sizes", [{}, {"row": True}, {"row": -1}, {"row": 1.0}, {"row": 1, "missing": 1}]
)
def test_no_inferred_dimensions(source, sizes):
    from scripts.prepare_research import check_fixture

    with pytest.raises(ValueError, match="axis"):
        check_fixture(json.loads(source.read_bytes())["interface"], {}, sizes)
