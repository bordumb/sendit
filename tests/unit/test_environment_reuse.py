"""All registry and build operations in this file are simulated."""

import json
import subprocess
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import Mock

import pytest

from sendit.adapters import images
from sendit.adapters.base_images import RUNPOD
from sendit.adapters.cli.app import run
from sendit.adapters.environments import inspect_environment
from sendit.domain.target import Target

REPO = "ghcr.io/owner/envs"
BASE = "runpod/pytorch@sha256:" + "a" * 64
PIN = REPO + "@sha256:" + "b" * 64
OTHER = REPO + "@sha256:" + "c" * 64
LOCK = """# generated with uv
torch==2.9.1
    # via -r requirements.in
nvidia-cuda-runtime-cu12==12.8.90 ; platform_machine == 'x86_64' and sys_platform == 'linux'
"""


@pytest.fixture
def workspace(tmp_path, project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    monkeypatch.setenv("SENDIT_HOME", str(tmp_path / "history"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    (tmp_path / "sendit.toml").write_text("")
    (tmp_path / "targets").mkdir()
    (tmp_path / "targets/runpod.toml").write_text('backend = "runpod"')
    project.write('[environment]\nlock = "requirements.lock"\n')
    (project.root / "requirements.lock").write_text(LOCK)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "study.toml").write_bytes(project.study.read_bytes())
    (sibling / "requirements.lock").write_text(LOCK)
    remote = Mock(side_effect=lambda name: BASE if name == RUNPOD else None)
    monkeypatch.setattr(images, "probe_digest", remote)
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=AssertionError("unexpected build")))

    def prepare(*args, code=0):
        status = run(["image", "prepare", "--registry", REPO, "--json", *args])
        output = capsys.readouterr().out
        assert status == code, output
        return json.loads(output)

    return prepare, remote, tmp_path / "history", sibling / "study.toml"


def test_preflight_groups_by_full_identity_and_is_read_only(workspace, project):
    prepare, remote, home, sibling = workspace
    (group,) = prepare("study.toml", str(sibling), str(sibling), "--check", code=1)
    assert len(group["studies"]) == 2 and group["status"] == "missing"
    assert group["base_image"] == BASE and group["python"] == "3.12"
    assert "COPY requirements.lock ./" in group["dockerfile"]
    assert remote.call_count == 2
    assert not home.exists()
    sibling.write_text(sibling.read_text() + 'python = "3.11"\n')
    groups = prepare("study.toml", str(sibling))
    assert len({g["env_hash"] for g in groups}) == 2
    prepare("study.toml", str(sibling), "--publish", group["env_hash"], code=2)
    sibling.write_bytes(project.study.read_bytes())
    sibling.with_name("requirements.lock").write_text(LOCK + "\n")
    assert len(prepare("study.toml", str(sibling))) == 2
    sibling.write_text(sibling.read_text() + f'image = "other/base@sha256:{"1" * 64}"\n')
    sibling.with_name("requirements.lock").write_text(LOCK)
    assert len(prepare("study.toml", str(sibling))) == 2
    assert not home.exists()


def test_explicit_registration_and_planner_agree(workspace, project, tmp_path):
    prepare, remote, home, sibling = workspace
    remote.side_effect = lambda tag: BASE if tag == RUNPOD else PIN
    assert prepare()[0]["status"] == "unregistered"
    for bad in (OTHER, "wrong/repo@sha256:" + "b" * 64, REPO + ":latest", REPO + "@sha256:abc"):
        prepare("--register", bad, code=2)
    prepare("--register", PIN, "--check", code=2)
    assert not home.exists()
    original = project.study.read_bytes()
    assert prepare("--register", PIN)[0]["action"] == "registered"
    catalog = (home / "images.json").read_bytes()
    assert prepare("study.toml", str(sibling), "--check")[0]["status"] == "ready"
    assert prepare("--register", PIN)[0]["status"] == "ready"
    info = inspect_environment(project.root, tmp_path, project.document(), Target(backend="runpod"))
    assert info["selected"] == PIN
    remote.side_effect = lambda tag: BASE if tag == RUNPOD else OTHER
    assert prepare("--check", code=1)[0]["status"] == "conflict"
    prepare("--register", OTHER, code=2)
    assert (home / "images.json").read_bytes() == catalog
    assert project.study.read_bytes() == original


@pytest.mark.parametrize("outcome", ["ok", "failed", "mismatch", "no-metadata", "unverified"])
def test_build_once_only_by_reviewed_key(workspace, project, monkeypatch, outcome):
    prepare, remote, home, sibling = workspace
    (group,) = prepare()
    key = group["env_hash"]
    prepare("--publish", "0" * 16, code=2)
    calls = []

    def docker(cmd, **kwargs):
        calls.append(cmd)
        assert "--push" in cmd and group["tag"] in cmd and "linux/amd64" in cmd
        context = Path(cmd[-1])
        assert {p.name for p in context.iterdir()} == {"Dockerfile", "requirements.lock"}
        assert (context / "requirements.lock").read_text() == LOCK
        assert (context / "Dockerfile").read_text() == group["dockerfile"]
        metadata = Path(cmd[cmd.index("--metadata-file") + 1])
        metadata.write_text(
            json.dumps(
                {}
                if outcome == "no-metadata"
                else {
                    "containerimage.digest": PIN.split("@")[1],
                }
            )
        )
        pushed = OTHER if outcome == "mismatch" else PIN
        if outcome != "unverified":
            remote.side_effect = lambda tag: BASE if tag == RUNPOD else pushed
        return subprocess.CompletedProcess(cmd, int(outcome == "failed"), PIN, "hidden build log")

    monkeypatch.setattr(subprocess, "run", docker)
    result = prepare("study.toml", str(sibling), "--publish", key, code=0 if outcome == "ok" else 2)
    assert len(calls) == 1
    if outcome == "ok":
        assert result[0]["action"] == "published"
        assert images.load_baked_images(home)[0]["baked_image"] == PIN
        prepare("--check")
        prepare("--publish", key, code=2)
        assert len(calls) == 1
    else:
        assert "hidden build log" not in str(result)
        assert not home.exists()


def test_fail_closed_on_changed_tag_lock_and_base(workspace, project):
    prepare, remote, home, _ = workspace
    key = prepare()[0]["env_hash"]
    remote.side_effect = [BASE, None, PIN]
    prepare("--publish", key, code=2)
    remote.side_effect = [BASE, PIN, OTHER]
    prepare("--register", PIN, code=2)
    remote.side_effect = [None]
    prepare("--publish", key, code=2)
    remote.side_effect = lambda tag: BASE if tag == RUNPOD else None
    (project.root / "requirements.lock").write_text(LOCK + "\n")
    prepare("--publish", key, code=2)
    project.edit("[environment]", '[environment]\nimage="tagged/image:latest"')
    prepare(code=2)
    project.edit('image="tagged/image:latest"', f'baked_image="{PIN}"')
    prepare(code=2)
    assert not home.exists()


@pytest.mark.parametrize(
    "extra", ["torch>=2", "-r nested.txt", "lib @ https://token@example.com/pkg"]
)
def test_reject_non_pins_and_credentials(workspace, project, extra):
    prepare, _, home, _ = workspace
    (project.root / "requirements.lock").write_text(LOCK + extra)
    result = prepare(code=2)
    assert "token" not in str(result) and not home.exists()


def test_only_manifest_not_found_counts_as_missing(monkeypatch):
    tag = REPO + ":env-abc"
    request = Mock()
    monkeypatch.setattr(images.urllib.request, "urlopen", request)
    request.side_effect = urllib.error.HTTPError(tag, 404, "missing", Message(), None)
    assert images.probe_digest(tag) is None
    for code in (403, 429, 500):
        request.side_effect = urllib.error.HTTPError(tag, code, "error", Message(), None)
        with pytest.raises(ValueError, match="registry"):
            images.probe_digest(tag)
        assert images.find_digest(tag) is None
    request.side_effect = None
    request.return_value = Mock()
    request.return_value.__enter__ = Mock(
        return_value=Mock(headers={"Docker-Content-Digest": "sha256:bad"})
    )
    request.return_value.__exit__ = Mock(return_value=False)
    with pytest.raises(ValueError, match="registry"):
        images.probe_digest(tag)


def test_unverified_registry_still_reports_build_identity(workspace):
    prepare, remote, home, sibling = workspace

    def denied(name):
        if name == RUNPOD:
            return BASE
        raise ValueError("denied")

    remote.side_effect = denied
    (group,) = prepare("study.toml", str(sibling), "--check", code=1)
    assert group["status"] == "unverified" and len(group["studies"]) == 2
    assert group["base_image"] == BASE and group["env_hash"] and group["baked_image"] is None
    assert "COPY requirements.lock ./" in group["dockerfile"]
    prepare("--register", PIN, code=2)
    prepare("--publish", group["env_hash"], code=2)
    assert not home.exists()


def test_refuse_changed_build_context_and_damaged_catalog(workspace, monkeypatch):
    prepare, _, home, _ = workspace
    key = prepare()[0]["env_hash"]

    def changed_copy(source, target):
        target.write_text("unexpected replacement")

    monkeypatch.setattr(images.shutil, "copy2", changed_copy)
    result = prepare("--publish", key, code=2)
    assert "inputs changed" in result["error"]["message"]
    assert not home.exists()
    home.mkdir()
    catalog = home / "images.json"
    catalog.write_text('{"damaged":true}')
    prepare("--publish", key, code=2)
    assert catalog.read_text() == '{"damaged":true}'


def test_offline_inventory_never_verifies_or_writes(workspace, project):
    prepare, remote, home, sibling = workspace
    remote.side_effect = AssertionError("unexpected registry access")
    options = ("--offline", "--base-digest", BASE)
    (group,) = prepare("study.toml", str(sibling), *options)
    assert len(group["studies"]) == 2
    assert group["status"] == "offline" and group["baked_image"] is None
    prepare("--offline", code=2)
    prepare("--base-digest", BASE, code=2)
    prepare("--offline", "--base-digest", OTHER, code=2)
    prepare(*options, "--register", PIN, code=2)
    prepare(*options, "--publish", group["env_hash"], code=2)
    prepare(*options, "--check", code=2)
    project.edit("[environment]", f'[environment]\nimage="{OTHER}"')
    (explicit,) = prepare("--offline")
    assert explicit["base_image"] == OTHER and explicit["env_hash"] != group["env_hash"]
    assert len(prepare("study.toml", str(sibling), *options)) == 2
    assert not home.exists() and not remote.called
    remote.side_effect = lambda tag: BASE if tag == RUNPOD else PIN
    assert prepare(str(sibling))[0]["env_hash"] == group["env_hash"]
