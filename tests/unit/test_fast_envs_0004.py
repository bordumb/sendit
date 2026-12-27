"""Unit tests for Spec 0004: startup telemetry, Layer A `[cache]`, Layer B `bake_image`, and digest pinning."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from sendit.adapters.cli.smoke import advice
from sendit.adapters.client import Client, Report
from sendit.adapters.images import (
    bake_image,
    compute_env_hash,
    load_baked_images,
    render_baked_dockerfile,
)
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.compiler import Selection
from sendit.application.forecast import Forecast
from sendit.application.planning import build_submission
from sendit.domain.ledger import Actor
from sendit.domain.study import Mode, StudyDocument
from sendit.domain.target import Target


def test_env_hash_determinism_dockerfile_and_bake_reuse(tmp_path: Path):
    """`env_hash` is deterministic, changes on 1-byte lock edit, and skips build if registry has tag."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'ok': 1.0}\n")
    (tmp_path / "requirements.lock").write_text("numpy==2.1.0\n")

    digest_a = "runpod/pytorch@sha256:" + "a" * 64
    h1 = compute_env_hash(digest_a, "3.12", "1" * 64)
    h2 = compute_env_hash(digest_a, "3.12", "1" * 64)
    h3 = compute_env_hash(digest_a, "3.12", "2" * 64)
    assert h1 == h2 and len(h1) == 16 and h1 != h3

    df = render_baked_dockerfile(digest_a, "3.12", "requirements.lock", h1, "1" * 64)
    assert f"FROM {digest_a}" in df
    assert "/opt/sendit-venv/.sendit-env.json" in df
    assert "requirements.lock" in df

    doc = StudyDocument.parse(
        {
            "study": {"name": "bake-test", "entrypoint": "pkg.run:run"},
            "environment": {"python": "3.12", "lock": "requirements.lock", "image": digest_a},
            "code": {"root": "src", "include": ["pkg"]},
            "matrix": {"seeds": [1]},
            "stages": [{"name": "train", "resources": {"cpus": 1}}],
        }
    )

    # 1) Cache hit in registry skips docker build completely!
    built_cmds: list[list[str]] = []

    def fake_run(cmd, **_kw):
        built_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=f"sha256:{'c' * 64}\n", stderr="")

    home = tmp_path / ".sendit"
    home.mkdir()
    hit = bake_image(
        tmp_path,
        doc,
        "ghcr.io/tester/sendit-envs",
        home_root=home,
        run_cmd=fake_run,
        lookup=lambda img: f"ghcr.io/tester/sendit-envs@sha256:{'b' * 64}" if "env-" in img else None,
    )
    assert hit["cached"] is True
    assert hit["baked_image"].endswith("@sha256:" + "b" * 64)
    assert built_cmds == []
    assert len(load_baked_images(home)) == 1

    # 2) Cache miss builds deterministically via docker buildx and records digest!
    miss = bake_image(
        tmp_path,
        doc,
        "ghcr.io/tester/sendit-envs",
        home_root=home,
        run_cmd=fake_run,
        lookup=lambda _img: None,
    )
    assert miss["cached"] is False
    assert len(built_cmds) == 1 and "buildx" in built_cmds[0]
    assert miss["baked_image"] == f"ghcr.io/tester/sendit-envs@sha256:{'c' * 64}"


def test_confirm_rejects_unpinned_baked_image_and_warns_on_cache_volume_datacenter(tmp_path: Path):
    """Unpinned `baked_image:latest` is refused outside practice; `[cache]` datacenter stock warns cleanly."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/__init__.py").write_text("")
    (tmp_path / "src/pkg/run.py").write_text("def run(ctx): return {'ok': 1.0}\n")

    doc = StudyDocument.parse(
        {
            "study": {"name": "pin-test", "entrypoint": "pkg.run:run"},
            "environment": {
                "python": "3.12",
                "image": "runpod/pytorch@sha256:" + "a" * 64,
                "baked_image": "ghcr.io/user/sendit-envs:latest",
            },
            "code": {"root": "src", "include": ["pkg"]},
            "matrix": {"seeds": [1]},
            "stages": [{"name": "train", "resources": {"gpus": 1}}],
        }
    )
    target = Target.parse(
        {
            "backend": "runpod",
            "node": {"gpu": "A100", "gpus": 1},
            "lease": {"length": "1h", "max_budget_usd": 10.0, "max_hourly_usd_per_node": 2.0},
            "cache": {"volume_id": "nv_abc123", "data_center": "US-TX-3", "mount_path": "/sendit-cache"},
        }
    )
    blobs = LocalBlobStore(tmp_path / "store")
    sub = build_submission(
        doc,
        tmp_path,
        target,
        Selection(mode=Mode.CONFIRM, seeds=(1,)),
        blobs=blobs,
        python=(sys.executable,),
        actor=Actor(name="tester"),
        request_id="r-pin",
    )
    report = Report(
        sub,
        [],
        Forecast(60.0, 1, 1, 1, 1),
        {
            "protections": {"paid": True, "provider_timer": True, "provider_timer_note": ""},
            "offers": [{"gpus": 1, "hourly_usd": 1.39, "stock": "none", "detail": "secure"}],
            "problem": "",
        },
    )
    from types import SimpleNamespace

    Client._judge(SimpleNamespace(connection=SimpleNamespace(local=True, hello={"warnings": []})), report)  # type: ignore[arg-type]
    assert any("baked_image" in p and "@sha256" in p for p in report.problems)
    assert any(
        "Cache volume nv_abc123 restricts stock to US-TX-3" in w and "--no-cache" in w
        for w in report.warnings
    )


def test_smoke_advice_surfaces_startup_breakdown_and_bake_tip():
    """Startup boot + install timing shows clearly and recommends baking/caching when install >= 30s."""
    status: dict[str, Any] = {
        "run": "r-start",
        "outcome": "done",
        "machines": [
            {
                "name": "pod-1",
                "status": "released",
                "gpus": 1,
                "gpu_model": "NVIDIA A100-SXM4-80GB",
                "vram_gb": 80.0,
                "cpus": 16,
                "hourly_usd": 2.0,
                "boot_seconds": 28.0,
                "prepare_seconds": 64.0,
            }
        ],
        "job_list": [
            {
                "key": "train/s1",
                "stage": "train",
                "status": "done",
                "usage": {"seconds": 12.0, "peak_gpu_gb": 4.0, "gpu_percent": 50.0},
                "resources": {"cpus": 2, "gpus": 1},
            }
        ],
    }
    found = advice(status)
    assert found["startup"] == {"boot_seconds": 28.0, "prepare_seconds": 64.0}
    joined = "\n".join(found["advice"])
    assert "boot 28s · install 64s (92s before first job" in joined
    assert "sendit image bake" in joined
