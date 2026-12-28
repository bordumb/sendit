"""Outside timestamps, against a local git remote and a local timestamp service."""

import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from lab import Lab, titles

from sendit.adapters.anchors import GitTag, Timestamp
from sendit.adapters.cli.app import run
from sendit.ports.anchors import AnchorError


def git(folder, *words):
    subprocess.run(["git", *words], cwd=folder, check=True, capture_output=True)


@pytest.fixture
def repository(tmp_path):
    folder, remote = tmp_path / "work", tmp_path / "remote.git"
    folder.mkdir()
    git(tmp_path, "init", "-q", "--bare", str(remote))
    prepare(folder, remote)
    return folder


def prepare(folder, remote):
    git(folder, "init", "-q")
    git(folder, "config", "user.email", "test@example.com")
    git(folder, "config", "user.name", "Test")
    git(folder, "remote", "add", "origin", str(remote))
    git(folder, "commit", "-q", "--allow-empty", "-m", "start")


def test_a_pushed_tag_proves_only_its_own_hash(repository):
    anchor = GitTag(repository, {})
    proof = anchor.publish("memory/abc", "a" * 64)
    assert "sendit/memory/abc" in anchor.check("a" * 64, proof)
    with pytest.raises(AnchorError, match="another hash"):
        anchor.check("b" * 64, proof)


def test_a_failed_push_leaves_no_tag_behind(repository):
    git(repository, "remote", "set-url", "origin", "/nowhere/at/all")
    with pytest.raises(AnchorError):
        GitTag(repository, {}).publish("memory/abc", "a" * 64)
    done = subprocess.run(["git", "tag"], cwd=repository, capture_output=True, text=True)
    assert done.stdout == ""


CONFIG = """
[tsa]
default_tsa = here
[here]
serial = {folder}/serial
signer_cert = {folder}/cert.pem
signer_key = {folder}/key.pem
certs = {folder}/cert.pem
default_policy = 1.2.3.4
digests = sha256
signer_digest = sha256
accuracy = secs:1
ess_cert_id_chain = no
[req]
distinguished_name = name
x509_extensions = ext
prompt = no
[name]
CN = Test timestamps
[ext]
basicConstraints = critical,CA:TRUE
extendedKeyUsage = critical,timeStamping
"""


@pytest.fixture
def service(tmp_path):
    folder = tmp_path / "tsa"
    folder.mkdir()
    (folder / "serial").write_text("01\n")
    (folder / "conf").write_text(CONFIG.format(folder=folder))

    def openssl(*words):
        return subprocess.run(["openssl", *words], cwd=folder, check=True, capture_output=True)

    openssl(*["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "key.pem", "-out", "cert.pem", "-days", "2"],
            "-config", "conf")  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers["Content-Length"])
            (folder / "query").write_bytes(self.rfile.read(size))
            openssl(*["ts", "-reply", "-config", "conf", "-queryfile", "query", "-out", "answer"])
            data = (folder / "answer").read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield {"url": f"http://127.0.0.1:{server.server_port}", "ca_file": str(folder / "cert.pem")}
    server.shutdown()


def test_a_signed_timestamp_proves_only_its_own_hash(service, tmp_path):
    anchor = Timestamp(tmp_path, service)
    proof = anchor.publish("memory/abc", "a" * 64)
    assert "GMT" in anchor.check("a" * 64, proof)
    with pytest.raises(AnchorError):
        anchor.check("b" * 64, proof)


def test_freezing_from_the_command_line_publishes_the_hash(tmp_path, capsys, monkeypatch):
    lab = Lab(tmp_path / "lab")
    try:
        git(tmp_path, "init", "-q", "--bare", str(tmp_path / "remote.git"))
        prepare(lab.root, tmp_path / "remote.git")
        lab.study_file.write_text(lab.study_file.read_text() + '\n[anchor]\nkind = "git-tag"\n')
        # The command reads its settings beside the study file.
        settings = (lab.root / "clients/me/sendit.toml").read_text()
        (lab.root / "sendit.toml").write_text(settings)
        # Keep 3 tuning seeds for outlook estimation and 6 confirm seeds for "Holds" + 38 jobs,
        # but run 1 tuning trial per arm instead of 3.
        lab.edit("trials_per_arm = 3", "trials_per_arm = 1")
        lab.edit("space = { lr = [0.1, 0.2, 0.3] }", "space = { lr = [0.2] }")
        lab.tune()
        file = str(lab.study_file)
        assert run(["data", "seal", file]) == 0
        assert "stays readable" in capsys.readouterr().out
        assert run(["freeze", file]) == 0
        shown = capsys.readouterr().out
        assert "Drafted, not frozen" in shown and "odds of detecting a 0.05 difference" in shown
        assert "h2o alone, named now" in shown
        assert run(["freeze", file, "--yes"]) == 0
        assert "Timestamp: git tag sendit/memory/" in capsys.readouterr().out
        assert (lab.root / "study.frozen.json").is_file()
        assert "No outside timestamp" not in titles(lab.report())
        # A frozen plan needs a reason to change.
        assert run(["freeze", file, "--yes"]) == 3
        assert "sendit amend" in capsys.readouterr().err
        assert run(["run", file, "--confirm"]) == 0
        assert run(["audit", file]) == 0
        capsys.readouterr()
        assert run(["report", file]) == 0
        shown = capsys.readouterr().out
        for text in ("Holds", "h2o", "38 planned · 38 finished", "report --verify", "supporting"):
            assert text in shown, shown
        print(shown)
    finally:
        lab.close()
