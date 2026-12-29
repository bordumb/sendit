"""Preflight one shared Runpod image without starting a coordinator or renting machines."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from ..application.bundling import file_sha256
from ..domain.study import StudyDocument
from . import images
from .base_images import RUNPOD
from .config import find_project, load_settings, load_study, load_target
from .home import Home

_REPOSITORY = r"[a-z0-9]+(?:[._-]+[a-z0-9]+)*(?::[0-9]+)?(?:/[a-z0-9]+(?:[._-]+[a-z0-9]+)*)+"
_PIN = re.compile(r"[a-zA-Z0-9][\w.-]*==[\w.+!-]+(?:\s*;\s*[\w. '<>=!()\"-]+)?", re.ASCII)


def _check_lock(path: Path) -> None:
    """Limit this publishing shortcut to plain pinned requirements and environment markers."""
    if path.name != "requirements.lock":
        raise ValueError(
            "image prepare requires requirements.lock. Use image bake for other formats"
        )
    pins = 0
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not _PIN.fullmatch(line):
            raise ValueError(f"{path}:{number} expected package==version with optional markers")
        pins += 1
    if not pins:
        raise ValueError(f"{path} contains no pinned packages")


def _publish(root: Path, doc: StudyDocument, repo: str, plan: dict[str, Any]) -> str:
    """Check the exact build context, then bind the pushed manifest to Buildx's own digest."""
    digest = ""

    def build(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal digest
        context = Path(cmd[-1])
        if (
            set(p.name for p in context.iterdir()) != {"Dockerfile", "requirements.lock"}
            or (context / "Dockerfile").read_text() != plan["dockerfile"]
            or file_sha256(context / "requirements.lock") != plan["lock_sha256"]
        ):
            raise ValueError("build inputs changed after preflight")
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "metadata.json"
            done = subprocess.run([*cmd[:-1], "--metadata-file", str(metadata), cmd[-1]], **kwargs)
            if done.returncode:
                raise ValueError(f"Docker build or push failed (exit {done.returncode})")
            data = json.loads(metadata.read_bytes())
            if not isinstance(data, dict) or not isinstance(data.get("containerimage.digest"), str):
                raise ValueError("missing Buildx image digest")
            digest = f"{repo}@{data['containerimage.digest']}"
            return done

    result = images.bake_image(root, doc, repo, lookup=images.probe_digest, run_cmd=build)
    if result["cached"]:
        raise ValueError("registry tag appeared after preflight. Review it before registering")
    if not images.exact_image(digest) or result["baked_image"] != digest or not result["published"]:
        raise ValueError("published image could not be verified against the Buildx digest")
    return digest


def _registry_status(
    identity: dict[str, Any], records: list[dict[str, Any]]
) -> tuple[str, str | None]:
    """Distinguish unpublished tags from denied or otherwise unverifiable lookups."""
    try:
        remote = images.probe_digest(identity["tag"])
    except ValueError:
        return "unverified", None
    local = [r for r in records if r.get("env_hash") == identity["env_hash"]]
    if not local:
        return ("unregistered" if remote else "missing"), remote
    if (
        len(local) == 1
        and all(local[0].get(k) == v for k, v in identity.items())
        and local[0].get("published") is True
        and remote
        and remote == local[0].get("baked_image")
    ):
        return "ready", remote
    return "conflict", remote


def prepare(
    studies: list[Path],
    target: str,
    registry: str,
    *,
    register: str | None = None,
    publish: str | None = None,
    offline: bool = False,
    base_digest: str | None = None,
) -> list[dict[str, Any]]:
    """Check each unique environment once. Only act on a single reviewed identity."""
    if offline and (register is not None or publish is not None):
        raise ValueError("--offline cannot register or publish images")
    if base_digest is not None and (
        not offline
        or not images.exact_image(base_digest)
        or base_digest.split("@")[0] != RUNPOD.split(":")[0]
    ):
        raise ValueError(
            "--base-digest requires --offline and the pinned default Runpod repository"
        )
    if not re.fullmatch(_REPOSITORY, registry):
        raise ValueError(
            "pass --registry OWNER/REPO or HOST/OWNER/REPO without a tag or credentials"
        )
    if register is not None and (
        not images.exact_image(register) or register.split("@")[0] != registry
    ):
        raise ValueError("--register requires the exact REPO@sha256:... from --registry")
    if register is not None and publish is not None:
        raise ValueError("choose --register or --publish")
    paths = list(dict.fromkeys(p.resolve() for p in studies or [Path("study.toml")]))
    root = paths[0].parent
    project = find_project(root) if offline else load_settings(root).project
    home = Path(os.environ.get("SENDIT_HOME") or project / ".sendit").expanduser()
    target_file = (
        Path(target) if target.endswith(".toml") else project / "targets" / f"{target}.toml"
    )
    if load_target(target_file).backend != "runpod":
        raise ValueError("automatic reuse requires a Runpod target")
    records = [] if offline else images.load_baked_images(home, strict=True)
    default_base = base_digest
    groups: dict[str, dict[str, Any]] = {}
    sources: dict[str, tuple[Path, StudyDocument, dict[str, Any]]] = {}
    for path in paths:
        if find_project(path.parent) != project:
            raise ValueError("provide studies from a single Sendit project")
        doc = load_study(path)
        env = doc.environment
        if env.baked_image:
            raise ValueError(f"{path} already overrides automatic reuse with baked_image")
        if not env.lock or not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", env.python):
            raise ValueError(f"{path} requires a lock and numeric Python version")
        if not env.image and default_base is None and not offline:
            default_base = images.probe_digest(RUNPOD)
        base = env.image or default_base
        if (
            not base
            or not images.exact_image(base)
            or not re.fullmatch(_REPOSITORY, base.split("@")[0])
        ):
            raise ValueError(f"{path} requires an immutable base image digest")
        pinned = doc.model_copy(update={"environment": env.model_copy(update={"image": base})})
        # Let bake validate the build inputs and compute the existing catalog key.
        # Probe the registry only after grouping, once per distinct environment.
        plan = images.bake_image(path.parent, pinned, registry, dry_run=True, lookup=lambda _: None)
        _check_lock(path.parent / env.lock)
        key = plan["env_hash"]
        identity = {
            "env_hash": key,
            "base_image": base,
            "lock_sha256": plan["lock_sha256"],
            "python": env.python,
            "platform": "linux/amd64",
            "tag": plan["tag"],
        }
        if key in groups:
            if any(groups[key][k] != v for k, v in identity.items()):
                raise ValueError("ambiguous environment key")
            groups[key]["studies"].append(str(path))
            continue
        sources[key] = path.parent, pinned, identity
        status, remote = ("offline", None) if offline else _registry_status(identity, records)
        groups[key] = dict(
            **identity,
            studies=[str(path)],
            status=status,
            baked_image=remote,
            dockerfile=plan["dockerfile"],
            warnings=plan["warnings"],
        )

    if register is not None or publish is not None:
        if len(groups) != 1:
            raise ValueError("select studies sharing one environment for --register or --publish")
        key, group = next(iter(groups.items()))
        root, pinned, identity = sources[key]
        if group["status"] == "unverified":
            raise ValueError("registry lookup failed. Check public read access and retry")
        if publish is not None:
            if publish != key or group["status"] != "missing":
                raise ValueError(
                    "--publish requires a missing tag and its reviewed environment hash"
                )
            digest = _publish(root, pinned, registry, group)
        else:
            if not register or register != group["baked_image"]:
                raise ValueError("--register digest does not match the environment tag")
            if group["status"] == "conflict":
                raise ValueError("existing catalog entry conflicts with the registry")
            digest = register
        if group["status"] != "ready":
            if images.probe_digest(group["tag"]) != digest:
                raise ValueError("registry digest changed during preparation")
            if images.load_baked_images(home, strict=True) != records:
                raise ValueError("image catalog changed during preparation")
            images.record_baked_image(
                Home.default(project).root,
                dict(
                    **identity,
                    baked_image=digest,
                    published=True,
                    study=pinned.study.name,
                    baked_at=time.time(),
                    cached=register is not None,
                ),
            )
            group.update(
                status="ready", baked_image=digest, action="registered" if register else "published"
            )
    return list(groups.values())
