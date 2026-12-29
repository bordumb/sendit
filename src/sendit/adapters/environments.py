"""Discover reusable dependency environments without changing a study on disk."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from ..application.bundling import file_sha256
from ..domain.study import StudyDocument
from ..domain.target import Target
from . import images
from .base_images import base_image


def _shared_locks(root: Path, digest: str) -> int:
    """Count matching sibling locks without opening data or following external paths."""
    count = 0
    for manifest in root.parent.glob("[0-9][0-9][0-9][0-9][0-9]*_*/study.toml"):
        if manifest.parent == root or manifest.parent.is_symlink() or manifest.is_symlink():
            continue
        try:
            name = tomllib.loads(manifest.read_text())["environment"]["lock"]
            path = (manifest.parent / name).resolve()
            if path.is_relative_to(manifest.parent) and path.is_file():
                count += file_sha256(path) == digest
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return count


def inspect_environment(
    root: Path, project: Path, doc: StudyDocument, target: Target, *, automatic: bool = True
) -> dict[str, Any]:
    """Recommend a local record only after verifying its base and registry tag."""
    env = doc.environment
    base = base_image(target, env.image)
    cache = target.cache
    volume = bool(target.backend == "runpod" and cache and cache.volume_id)
    info: dict[str, Any] = {
        "base_image": base,
        "python": env.python,
        "platform": "linux/amd64",
        "volume_configured": volume,
        "volume_eligible": target.backend == "runpod"
        and bool(env.lock)
        and images.exact_image(env.baked_image or base or ""),
        "selected": None,
        "verified": None,
        "matching_locks": 0,
        "candidate_count": None,
    }

    def miss(reason: str) -> dict[str, Any]:
        info["reason"] = reason
        if env.lock and target.backend == "runpod" and not env.baked_image:
            info["recommendation"] = (
                "Pin the base image digest before sharing a volume environment"
                if volume and not info["volume_eligible"]
                else "Include the first fill and warmup when comparing this volume with --no-cache"
                if volume
                else "Measure fresh setup first. For repeated locks compare "
                "sendit image bake --target TARGET --registry REPO including build and pulls"
            )
        return info

    if not env.lock:
        return miss("no dependency lock")
    lock = root / env.lock
    digest = file_sha256(lock)
    info["lock_sha256"] = digest
    info["matching_locks"] = _shared_locks(root, digest)
    if base and images.exact_image(base):
        # A pinned cold start can be compared even without a local image record.
        info.update(
            base_digest=base, env_hash=images.bake_key(base, env.python, lock, info["platform"])
        )
    if env.baked_image:
        return miss(f"explicit baked image {env.baked_image} takes precedence")
    if target.backend != "runpod" or not base:
        return miss(f"automatic baked images unavailable for {target.backend}")
    if not automatic:
        return miss("automatic image selection disabled")
    home = Path(os.environ.get("SENDIT_HOME") or project / ".sendit").expanduser()
    records = images.load_baked_images(home)
    info["candidate_count"] = 0
    if not records:
        return miss("no locally recorded images")
    candidates = [r for r in records if r.get("lock_sha256") == digest]
    if not candidates:
        return miss("dependency lock changed")
    candidates = [
        r
        for r in candidates
        if r.get("python") == env.python
        and r.get("platform") == info["platform"]
        and r.get("published") is True
        and images.exact_image(str(r.get("baked_image")))
    ]
    if not candidates:
        return miss("no published digest for this Python and platform")
    pinned = base if images.exact_image(base) else images.find_digest(base)
    if not pinned or not images.exact_image(pinned):
        return miss("base digest unavailable")
    key = images.bake_key(pinned, env.python, lock, info["platform"])
    info.update(base_digest=pinned, env_hash=key)
    candidates = [
        r
        for r in candidates
        if r.get("base_image") == pinned
        and r.get("env_hash") == key
        and r.get("tag") == r["baked_image"].split("@")[0] + ":env-" + key
    ]
    info["candidate_count"] = len(candidates)
    if len(candidates) != 1:
        return miss("ambiguous records" if candidates else "base or build inputs changed")
    item = candidates[0]
    if images.find_digest(item["tag"]) != item["baked_image"]:
        return miss("registry digest changed or could not be verified")
    info.update(
        selected=item["baked_image"],
        volume_eligible=True,
        verified=item["baked_image"],
        reason="verified dependency image selected",
        recommendation="Reuse the pinned image",
    )
    return info


def describe(info: dict[str, Any]) -> str:
    """Explain eligibility, observed identity and recommended action."""
    parts = [
        str(info["base_image"] or "host"),
        f"Python {info['python']}",
        info["platform"],
        info["reason"],
    ]
    if info.get("lock_sha256"):
        parts.extend([f"lock {info['lock_sha256']}", f"{info['matching_locks']} matching siblings"])
    if info["volume_eligible"]:
        parts.append("volume configured" if info["volume_configured"] else "cache volume eligible")
    else:
        parts.append("volume ineligible")
    if info["selected"]:
        parts.append(info["selected"])
    if info.get("recommendation"):
        parts.append(info["recommendation"])
    return " · ".join(parts)
