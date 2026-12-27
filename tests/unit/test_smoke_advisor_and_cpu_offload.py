"""Unit tests for smart smoke right-sizing advisor and per-stage hardware audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sendit.adapters.cli.smoke import SMOKE_VRAM_HEADROOM, advice, query_alternatives, suggest
from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.secrets import MemoryVault, SealedFiles
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.coordinator import Coordinator, Settings, Tools
from sendit.application.operations import Service
from sendit.application.state import JobState, JobStatus
from sendit.application.versions import inspect_hardware
from sendit.domain.access import Grant
from sendit.domain.jobs import Job, Software
from sendit.domain.study import Resources
from sendit.domain.target import Target
from sendit.ports.nodes import Offer, Protections


def test_suggest_caps_by_cpu_ram_vram_and_compute():
    """Packing respects VRAM, compute, CPU cores per GPU, and host RAM per GPU."""
    # Backwards-compatible 3-arg call.
    assert suggest(8.0, 30.0, 80.0) == {"vram_gb": 10.0, "max_jobs_per_gpu": 3}

    # 80 GB A100, 4.6 GB peak VRAM, 10% util -> VRAM/compute would allow 10+,
    # but 16 CPUs/GPU with 2 CPUs/job caps packing cleanly at 8.
    cpu_capped = suggest(
        4.6,
        10.0,
        80.0,
        cpus_per_gpu=16,
        job_cpus=2,
        headroom=SMOKE_VRAM_HEADROOM,
    )
    assert cpu_capped == {"vram_gb": 6.5, "max_jobs_per_gpu": 8}

    # RAM-capped when host RAM per GPU is tight.
    ram_capped = suggest(
        4.0,
        10.0,
        80.0,
        cpus_per_gpu=32,
        job_cpus=2,
        memory_gb_per_gpu=32.0,
        job_memory_gb=12.0,
        headroom=SMOKE_VRAM_HEADROOM,
    )
    assert ram_capped == {"vram_gb": 5.5, "max_jobs_per_gpu": 2}


def test_advice_flags_cpu_cap_low_utilization_and_cheaper_gpus():
    """`advice()` surfaces CPU caps, low-utilization hints, and cheaper GPU recommendations."""
    status = {
        "run": "r8-smoke",
        "outcome": "done",
        "machines": [
            {
                "name": "sendit-me-r8-1",
                "status": "released",
                "gpus": 1,
                "gpu_model": "NVIDIA A100-SXM4-80GB",
                "vram_gb": 80.0,
                "cpus": 16,
                "memory_gb": 128.0,
                "cuda": "12.4",
                "hourly_usd": 1.39,
            }
        ],
        "job_list": [
            {
                "key": "train/slot/s1",
                "stage": "train",
                "status": "done",
                "usage": {"seconds": 18.0, "peak_gpu_gb": 4.6, "gpu_percent": 10.0},
                "resources": {"cpus": 2, "gpus": 1, "memory_gb": None},
            },
            {
                "key": "verify/slot/s1",
                "stage": "verify",
                "status": "done",
                "usage": {"seconds": 4.0, "peak_gpu_gb": 0.0, "gpu_percent": 0.0},
                "resources": {"cpus": 2, "gpus": 0, "memory_gb": None},
            },
        ],
    }
    alts = [
        {"gpu": "L4", "vram_gb": 24, "gpus": 1, "hourly_usd": 0.39, "stock": "high", "detail": "secure"},
        {"gpu": "RTX4090", "vram_gb": 24, "gpus": 1, "hourly_usd": 0.59, "stock": "medium", "detail": "secure"},
    ]
    found = advice(status, alternatives=alts)
    train = found["stages"]["train"]
    assert train["vram_gb"] == 6.5
    assert train["max_jobs_per_gpu"] == 8
    assert train["limited_by"] == "cpu"
    assert train["low_gpu_utilization"] is True
    assert found["gpu_alternatives"] == alts

    joined = "\n".join(found["advice"])
    assert "CPU-limited: 16 CPUs/GPU ÷ 2 CPUs/job" in joined
    assert "GPU utilization was low (10%)" in joined
    assert "Cheaper in-stock GPUs that fit 6.5 GB VRAM" in joined
    assert "L4 (24 GB, $0.39/h, stock high)" in joined
    assert "RTX4090 (24 GB, $0.59/h, stock medium)" in joined

    # When max_jobs_per_gpu == 1 (e.g. 2 CPUs/GPU and 2 CPUs/job) and util is low, hint focuses on bottleneck.
    tight = {
        **status,
        "machines": [{**status["machines"][0], "cpus": 2}],
    }
    tight_found = advice(tight)
    assert tight_found["stages"]["train"]["max_jobs_per_gpu"] == 1
    assert any("dataloader workers or batch size" in line for line in tight_found["advice"])


def test_gpu_alternatives_operation_filters_vram_price_stock_cuda_and_survives_errors(tmp_path: Path):
    """`gpu_alternatives` picks cheaper in-stock CUDA-compatible GPUs and never fails smoke."""
    catalog: dict[str, tuple[Offer, ...]] = {
        "L4": (Offer(gpus=1, hourly_usd=0.39, stock="high", detail="secure", cuda_versions=("12.4", "12.8")),),
        "RTX3090": (Offer(gpus=1, hourly_usd=0.22, stock="high", detail="secure", cuda_versions=("11.8",)),),  # CUDA too old
        "RTX4090": (Offer(gpus=1, hourly_usd=0.59, stock="medium", detail="secure", cuda_versions=("12.4",)),),
        "L40S": (Offer(gpus=1, hourly_usd=0.86, stock="none", detail="secure", cuda_versions=("12.8",)),),  # out of stock
        "H100": (Offer(gpus=1, hourly_usd=2.99, stock="high", detail="secure", cuda_versions=("12.8",)),),  # more expensive
        "T4": (Offer(gpus=1, hourly_usd=0.19, stock="high", detail="secure", cuda_versions=("12.4",)),),  # 16 GB < 20 GB min
    }

    class _CatalogProvider:
        def protections(self, target: Target) -> Protections:
            del target
            return Protections(paid=True, provider_timer=True)

        def offers(self, target: Target) -> tuple[Offer, ...]:
            gpu = target.node.gpu or ""
            if gpu not in catalog:
                raise ValueError(f"unsupported GPU {gpu}")
            return catalog[gpu]

    ledger = SqliteLedger(tmp_path / "ledger.db")
    blobs = LocalBlobStore(tmp_path / "store")
    tools = Tools(
        ledger=ledger,
        blobs=blobs,
        links=None,  # type: ignore[arg-type]
        relay=None,  # type: ignore[arg-type]
        provider=lambda _t: _CatalogProvider(),  # type: ignore[arg-type]
        vault=MemoryVault(),
        sealed=SealedFiles(tmp_path / "keys.json"),
    )
    coord = Coordinator(tools, Settings(owner="test"), epoch=1)
    service = Service(coord)
    admin = Grant(name="tester", role="admin")
    target = Target.parse(
        {
            "backend": "runpod",
            "node": {"gpu": "A100", "gpus": 1},
            "lease": {"length": "1h", "max_budget_usd": 10.0, "max_hourly_usd_per_node": 2.0},
            "options": {"gpu_id": "NVIDIA A100-SXM4-80GB"},
        }
    )

    result = service.call(
        admin,
        "gpu_alternatives",
        {
            "target": target.model_dump(mode="json"),
            "min_vram_gb": 20.0,
            "max_hourly_usd": 1.39,
            "min_cuda": "12.4",
        },
    )
    assert [item["gpu"] for item in result["alternatives"]] == ["L4", "RTX4090"]

    # `query_alternatives` gracefully returns [] on any client/network error.
    class _BrokenClient:
        def call(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("network offline")

    status = {
        "machines": [{"vram_gb": 80.0, "hourly_usd": 1.39, "cuda": "12.4"}],
        "job_list": [{"status": "done", "usage": {"peak_gpu_gb": 4.6}}],
    }
    assert query_alternatives(_BrokenClient(), status, target) == []  # type: ignore[arg-type]


def test_inspect_hardware_checks_heterogeneity_per_stage():
    """GPU `train` + local CPU `verify` is NOT mixed hardware, while A100 + H100 `train` IS."""
    sw = Software(code="a" * 64, environment="b" * 64)
    j_train_1 = Job(
        id="1" * 64,
        key="train/s1",
        stage="train",
        task="train",
        entrypoint="pkg:run",
        seed=1,
        software=sw,
        resources=Resources(gpus=1),
    )
    j_verify_1 = Job(
        id="2" * 64,
        key="verify/s1",
        stage="verify",
        task="verify",
        entrypoint="pkg:run",
        seed=1,
        software=sw,
        resources=Resources(gpus=0),
    )
    j_train_2 = Job(
        id="3" * 64,
        key="train/s2",
        stage="train",
        task="train",
        entrypoint="pkg:run",
        seed=2,
        software=sw,
        resources=Resources(gpus=1),
    )

    s_train_1 = JobState(
        j_train_1,
        status=JobStatus.DONE,
        result={"hardware": {"fingerprint": "gpu:A100|cuda=12.4", "label": "A100 (CUDA 12.4)"}},
    )
    s_verify_1 = JobState(
        j_verify_1,
        status=JobStatus.DONE,
        result={"hardware": {"fingerprint": "cpu:darwin/arm64", "label": "CPU (darwin/arm64)"}},
    )
    audit_ok = inspect_hardware([s_train_1, s_verify_1])
    assert audit_ok.mixed is False
    assert audit_ok.warning == ""
    assert set(audit_ok.labels) == {"A100 (CUDA 12.4)", "CPU (darwin/arm64)"}

    s_train_2 = JobState(
        j_train_2,
        status=JobStatus.DONE,
        result={"hardware": {"fingerprint": "gpu:H100|cuda=12.8", "label": "H100 (CUDA 12.8)"}},
    )
    audit_mixed = inspect_hardware([s_train_1, s_train_2, s_verify_1])
    assert audit_mixed.mixed is True
    assert "train:" in audit_mixed.warning
