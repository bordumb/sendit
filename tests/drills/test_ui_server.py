"""End-to-end drills for Spec 0006 localhost UI server: auth, CSRF, read-only guards, SPA, anti-peeking."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import signal
import time
from pathlib import Path

import pytest
from fakes.aws import stop_agent

from sendit.adapters.cli.app import run as cli_run
from sendit.adapters.home import Home
from sendit.adapters.ui.server import ClientUIBackend, start_ui_server


@pytest.fixture
def workspace_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    home_dir = tmp_path / "home"
    monkeypatch.setenv("SENDIT_HOME", str(home_dir))
    monkeypatch.delenv("SENDIT_TOKEN", raising=False)
    work = tmp_path / "study"
    work.mkdir()
    monkeypatch.chdir(work)
    yield work
    if home_dir.is_dir():
        if door := Home(home_dir).read_door():
            with contextlib.suppress(ProcessLookupError):
                os.kill(door["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 10
            while Home(home_dir).busy() and time.monotonic() < deadline:
                time.sleep(0.05)
        for folder in home_dir.glob("nodes/*"):
            stop_agent(folder)


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    req_headers = dict(headers or {})
    raw = b""
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=raw if body is not None else None, headers=req_headers)
    resp = conn.getresponse()
    data = resp.read()
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_headers, data


def test_ui_server_auth_security_spa_fallback_and_read_only_enforcement(
    workspace_env: Path, capsys
):
    """Auth cookie bootstrap, replay block, CSRF Origin checks, read-only whitelist, SPA fallback, and file preview."""
    (workspace_env / "study.toml").write_text(
        """
[study]
name = "00001_ui-demo"
entrypoint = "runner:run_stage"

[code]
include = ["runner.py"]

[matrix]
seeds = [1]

[[stages]]
name = "train"
outputs = [{ name = "preds", path = "predictions.json" }]
"""
    )
    (workspace_env / "runner.py").write_text(
        """
import json, pathlib

def run_stage(ctx):
    ctx["log"]({"loss": 1.25}, step=1, total=2, phase="p1")
    ctx["log"]({"loss": 0.45}, step=2, total=2, phase="p1")
    ctx["event"]("done_train", {"ok": True})
    print("hello ui log line")
    pathlib.Path("predictions.json").write_text(json.dumps({"acc": 0.88}))
    return {"acc": 0.88}
"""
    )
    assert cli_run(["run", "--json"]) == 0
    run_id = json.loads(capsys.readouterr().out)["run"]

    fake_dist = workspace_env / "dist"
    fake_dist.mkdir()
    (fake_dist / "index.html").write_text("<!doctype html><html><body>SENDIT_SPA</body></html>")

    server = start_ui_server(
        ClientUIBackend(workspace_env), port=0, strict_port=True, dist_dir=fake_dist
    )
    try:
        # 1. SPA deep-link fallback returns index.html with strict CSP headers.
        st, hdrs, body = _request(server.port, "GET", f"/runs/{run_id}/jobs/seed-1-train")
        assert st == 200
        assert b"SENDIT_SPA" in body
        assert "default-src 'self'" in hdrs["content-security-policy"]
        assert hdrs["x-frame-options"] == "DENY"

        # 2. Unauthenticated POST /ui/op is rejected with 401.
        st, _, _ = _request(server.port, "POST", "/ui/op", body={"op": "overview", "args": {}})
        assert st == 401

        # 3. One-time /auth?code=... sets HttpOnly SameSite=Strict cookie and redirects to /.
        st, hdrs, _ = _request(server.port, "GET", f"/auth?code={server.bootstrap_code}")
        assert st == 303
        assert hdrs["location"] == "/"
        cookie_hdr = hdrs["set-cookie"]
        assert "HttpOnly" in cookie_hdr and "SameSite=Strict" in cookie_hdr
        cookie_pair = cookie_hdr.split(";", 1)[0]

        # Replaying the one-time code fails with 403.
        st, _, _ = _request(server.port, "GET", f"/auth?code={server.bootstrap_code}")
        assert st == 403

        # 4. Cross-origin / cross-site POST is refused with 403 even with valid cookie.
        st, _, _ = _request(
            server.port,
            "POST",
            "/ui/op",
            body={"op": "overview", "args": {}},
            headers={"Cookie": cookie_pair, "Origin": "https://evil.example"},
        )
        assert st == 403
        st, _, _ = _request(
            server.port,
            "POST",
            "/ui/op",
            body={"op": "overview", "args": {}},
            headers={"Cookie": cookie_pair, "Sec-Fetch-Site": "cross-site"},
        )
        assert st == 403

        # 5. Mutating operations and `peek` are hard-blocked with 403.
        auth_headers = {
            "Cookie": cookie_pair,
            "Origin": f"http://127.0.0.1:{server.port}",
            "Sec-Fetch-Site": "same-origin",
        }
        for forbidden_op in ("submit", "cancel", "stop", "peek", "token_create", "refresh_env"):
            st, _, _ = _request(
                server.port,
                "POST",
                "/ui/op",
                body={"op": forbidden_op, "args": {}},
                headers=auth_headers,
            )
            assert st == 403, f"expected 403 for {forbidden_op}, got {st}"

        # 6. Whitelisted read-only operations work end-to-end (overview, job_detail, logs, file preview).
        st, _, raw = _request(
            server.port,
            "POST",
            "/ui/op",
            body={"op": "overview", "args": {"limit": 10}},
            headers=auth_headers,
        )
        assert st == 200
        overview = json.loads(raw)["value"]
        assert overview["kpis"]["total_runs"] >= 1
        job_key = overview["jobs"]["items"][0]["key"]

        st, _, raw = _request(
            server.port,
            "POST",
            "/ui/op",
            body={"op": "job_detail", "args": {"run": run_id, "job": job_key}},
            headers=auth_headers,
        )
        assert st == 200
        detail = json.loads(raw)["value"]
        assert detail["job"]["key"] == job_key
        pred_file = next(f for f in detail["files"] if f["path"] == "predictions.json")

        st, _, raw = _request(
            server.port,
            "GET",
            f"/ui/file/{run_id}/{pred_file['sha256']}?preview=1",
            headers={"Cookie": cookie_pair},
        )
        assert st == 200
        assert json.loads(json.loads(raw)["content"]) == {"acc": 0.88}

        st, _, raw = _request(
            server.port,
            "POST",
            "/ui/op",
            body={"op": "logs", "args": {"run": run_id, "job": job_key, "tail": 50}},
            headers=auth_headers,
        )
        assert st == 200
        logs_val = json.loads(raw)["value"]
        assert any("hello ui log line" in ln["text"] for ln in logs_val["log_lines"])
    finally:
        server.close()


def test_ui_server_enforces_confirm_anti_peeking_end_to_end(workspace_env: Path, capsys):
    """During an active --confirm run, UI strips claim metrics and blocks file downloads & peek."""
    gate = workspace_env / "go.flag"
    (workspace_env / "study.toml").write_text(
        """
[study]
name = "00002_confirm-ui"
entrypoint = "runner:run_stage"

[code]
include = ["runner.py"]

[[arms]]
name = "base"
params = { bonus = 0.0 }

[[arms]]
name = "treat"
params = { bonus = 0.2 }

[[claims]]
name = "acc"
question = "better?"
metric = "test_acc"
better = "higher"
treatment = "treat"
baselines = ["base"]
min_effect = 0.05

[confirm]
seeds = 2
seed_list = [1, 2]

[[stages]]
name = "train"
"""
    )
    (workspace_env / "runner.py").write_text(
        f"""
import pathlib, time

def run_stage(ctx):
    bonus = float(ctx["params"]["bonus"])
    ctx["log"]({{"grad_norm": 1.5, "test_acc": 0.5 + bonus}}, step=1, total=2)
    gate = pathlib.Path({str(gate)!r})
    deadline = time.monotonic() + 20.0
    while not gate.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    return {{"test_acc": 0.5 + bonus, "grad_norm": 1.5}}
"""
    )
    assert cli_run(["freeze", "--yes"]) == 0
    capsys.readouterr()
    assert cli_run(["run", "--confirm", "--detach", "--json"]) == 0
    run_id = json.loads(capsys.readouterr().out)["run"]

    server = start_ui_server(ClientUIBackend(workspace_env), port=0, strict_port=True)
    try:
        st, hdrs, _ = _request(server.port, "GET", f"/auth?code={server.bootstrap_code}")
        assert st == 303
        cookie_pair = hdrs["set-cookie"].split(";", 1)[0]
        auth_headers = {
            "Cookie": cookie_pair,
            "Origin": f"http://127.0.0.1:{server.port}",
            "Sec-Fetch-Site": "same-origin",
        }
        # Wait for live grad_norm metric while confirm run is active.
        deadline = time.monotonic() + 15.0
        metrics_val: dict = {}
        while time.monotonic() < deadline:
            st, _, raw = _request(
                server.port,
                "POST",
                "/ui/op",
                body={"op": "metrics", "args": {"run": run_id, "peek": True}},
                headers=auth_headers,
            )
            assert st == 200
            metrics_val = json.loads(raw)["value"]
            if metrics_val.get("series"):
                break
            time.sleep(0.1)
        assert metrics_val["scores_hidden"] is True
        metric_names = {s["metric"] for s in metrics_val["series"]}
        assert "grad_norm" in metric_names
        assert "test_acc" not in metric_names

        # `files` op is refused while confirm run is active & unpeeked.
        st, _, _ = _request(
            server.port,
            "POST",
            "/ui/op",
            body={"op": "files", "args": {"run": run_id}},
            headers=auth_headers,
        )
        assert st == 400
    finally:
        gate.write_text("go")
        server.close()
        cli_run(["attach", run_id, "--json"])
