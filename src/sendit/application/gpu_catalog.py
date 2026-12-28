"""Provider GPU offer lookups, CUDA version matching, and cheaper alternative probing."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from ..domain.target import GPU_MEMORY_GB, Target

if TYPE_CHECKING:
    from ..ports.nodes import AllocationPort, Offer

__all__ = [
    "cuda_compatible",
    "find_gpu_alternatives",
    "parse_cuda_version",
    "query_offers",
]

_UNAVAILABLE_STOCK = frozenset({"", "none", "unavailable", "unknown"})


def parse_cuda_version(raw: str | None) -> tuple[int, int] | None:
    """Parse a CUDA version string into a `(major, minor)` integer pair."""
    if not raw:
        return None
    nums = re.findall(r"\d+", str(raw))
    if not nums:
        return None
    major = int(nums[0])
    minor = int(nums[1]) if len(nums) > 1 else 0
    return (major, minor)


def cuda_compatible(available: tuple[str, ...], wanted: tuple[int, int] | None) -> bool:
    """Return whether an offer's CUDA versions satisfy a minimum `(major, minor)` requirement."""
    if wanted is None or not available:
        return True
    parsed = [ver for item in available if (ver := parse_cuda_version(item)) is not None]
    return not parsed or any(ver >= wanted for ver in parsed)


def query_offers(
    target_raw: Any,
    provider_for: Callable[[Target], AllocationPort],
) -> dict[str, Any]:
    """Look up current provider offers, safety protections, and any lookup error for a target."""
    target = Target.parse(target_raw)
    provider = provider_for(target)
    problem, offers = "", ()
    try:
        offers = provider.offers(target)
    except Exception as exc:
        problem = str(exc)
    return {
        "protections": provider.protections(target).model_dump(mode="json"),
        "offers": [offer.model_dump(mode="json") for offer in offers],
        "problem": problem,
    }


def _best_candidate_offer(
    gpu_name: str,
    vram: float,
    offers: Sequence[Offer],
    *,
    max_hourly: float | None,
    min_cuda: tuple[int, int] | None,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for offer in offers:
        stock = (offer.stock or "").lower()
        if stock in _UNAVAILABLE_STOCK or offer.hourly_usd is None:
            continue
        if max_hourly is not None and offer.hourly_usd >= max_hourly * 0.95:
            continue
        if not cuda_compatible(offer.cuda_versions, min_cuda):
            continue
        if best is None or offer.hourly_usd < best["hourly_usd"]:
            best = {
                "gpu": gpu_name,
                "vram_gb": vram,
                "gpus": offer.gpus,
                "hourly_usd": round(offer.hourly_usd, 4),
                "stock": stock,
                "detail": offer.detail,
            }
    return best


def _probe_gpu_candidate(
    item: tuple[str, float],
    *,
    target: Target,
    provider: AllocationPort,
    gpu_count: int,
    clean_options: Mapping[str, Any],
    max_hourly: float | None,
    min_cuda: tuple[int, int] | None,
) -> dict[str, Any] | None:
    gpu_name, vram = item
    node = target.node.model_copy(update={"gpu": gpu_name, "gpus": gpu_count, "vram_gb": None})
    candidate = target.model_copy(
        update={"node": node, "total_gpus": None, "shapes": (), "options": dict(clean_options)}
    )
    try:
        offers = provider.offers(candidate)
    except Exception:
        return None
    return _best_candidate_offer(
        gpu_name,
        vram,
        offers,
        max_hourly=max_hourly,
        min_cuda=min_cuda,
    )


def find_gpu_alternatives(
    target_raw: Any,
    provider_for: Callable[[Target], AllocationPort],
    *,
    min_vram_gb: float = 0.0,
    max_hourly_usd: float | None = None,
    min_cuda_raw: str | None = None,
) -> list[dict[str, Any]]:
    """Find up to five cheaper, in-stock GPUs on the same provider fitting a VRAM/CUDA floor."""
    target = Target.parse(target_raw)
    max_hourly = float(max_hourly_usd) if max_hourly_usd is not None else None
    min_cuda = parse_cuda_version(min_cuda_raw or target.options.get("min_cuda_version"))
    try:
        provider = provider_for(target)
        protections = provider.protections(target)
    except Exception:
        return []
    if not protections.paid:
        return []

    current_gpu = (target.node.gpu or "").upper()
    gpu_count = max(1, target.node.gpus or min(target.sizes, default=1))
    clean_options = {k: v for k, v in target.options.items() if k != "gpu_id"}
    candidates = [
        (name, vram)
        for name, vram in GPU_MEMORY_GB.items()
        if vram >= min_vram_gb and name.upper() != current_gpu
    ]

    def probe(item: tuple[str, float]) -> dict[str, Any] | None:
        return _probe_gpu_candidate(
            item,
            target=target,
            provider=provider,
            gpu_count=gpu_count,
            clean_options=clean_options,
            max_hourly=max_hourly,
            min_cuda=min_cuda,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        found = [item for item in pool.map(probe, candidates) if item is not None]
    found.sort(key=lambda item: (item["hourly_usd"], item["vram_gb"], item["gpu"]))
    return found[:5]
