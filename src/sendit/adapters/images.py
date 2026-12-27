"""Finding digests and baking content-addressed pre-baked container images (Spec 0004)."""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..application.bundling import file_sha256
from ..domain.study import StudyDocument
from .files import write_atomic

_ACCEPT = ", ".join(
    f"application/vnd.{kind}"
    for kind in (
        "oci.image.index.v1+json",
        "docker.distribution.manifest.list.v2+json",
        "oci.image.manifest.v1+json",
        "docker.distribution.manifest.v2+json",
    )
)
_CHALLENGE = re.compile(r'(\w+)="([^"]*)"')
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")


def pinned(image: str) -> bool:
    """Whether an image is named by its digest, which can never change."""
    return "@sha256:" in image


def compute_env_hash(base_image: str, python: str, lock_sha256: str) -> str:
    """Return a deterministic 16-hex-char fingerprint for a pre-baked environment image."""
    payload = f"{base_image}\n{python}\n{lock_sha256}\n".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def render_baked_dockerfile(
    base_image: str,
    python: str,
    lock_name: str,
    env_hash: str,
    lock_sha256: str,
    *,
    has_pyproject: bool = False,
) -> str:
    """Generate a minimal deterministic Dockerfile that bakes ONLY the lockfile (zero secrets)."""
    meta = json.dumps(
        {
            "env_hash": env_hash,
            "lock_sha256": lock_sha256,
            "base_digest": base_image,
            "python": python,
        },
        sort_keys=True,
    )
    copy_files = f"{lock_name} pyproject.toml" if has_pyproject else lock_name
    if lock_name == "uv.lock" and has_pyproject:
        install = (
            f"uv sync --frozen --no-install-project --no-dev -p {python} "
            "&& mv .venv /opt/sendit-venv"
        )
    else:
        install = (
            f"uv venv -q -p {python} /opt/sendit-venv "
            f"&& uv pip install --no-cache -q -p /opt/sendit-venv -r {lock_name}"
        )
    lines = [
        f"FROM {base_image}",
        "RUN command -v uv >/dev/null 2>&1 || "
        "(curl -LsSf https://astral.sh/uv/install.sh | sh && ln -sf /root/.local/bin/uv /usr/local/bin/uv)",
        "WORKDIR /tmp/sendit-bake",
        f"COPY {copy_files} ./",
        f"RUN {install} && rm -rf /tmp/sendit-bake",
        f"RUN printf '%s\\n' '{meta}' > /opt/sendit-venv/.sendit-env.json",
    ]
    return "\n".join(lines) + "\n"


def load_baked_images(home_root: Path) -> list[dict[str, Any]]:
    """Read locally recorded baked images from `.sendit/images.json`."""
    path = home_root / "images.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except (OSError, ValueError):
        return []


def record_baked_image(home_root: Path, entry: dict[str, Any]) -> None:
    """Upsert a baked image record into `.sendit/images.json` atomically."""
    items = [item for item in load_baked_images(home_root) if item.get("env_hash") != entry.get("env_hash")]
    items.append(entry)
    items.sort(key=lambda item: float(item.get("baked_at") or 0.0), reverse=True)
    write_atomic(home_root / "images.json", (json.dumps(items, indent=2) + "\n").encode())


@dataclass(frozen=True)
class _BakeSpec:
    """Validated, content-addressed inputs for baking a pre-baked environment image."""

    study_name: str
    python: str
    lock_path: Path
    lock_sha256: str
    base_image: str
    env_hash: str
    repo: str
    tag: str
    warnings: list[str]


def _resolve_bake_spec(
    study_root: Path,
    document: StudyDocument,
    registry: str,
    *,
    builder: str,
    platform: str,
    resolve: Callable[[str], str | None],
) -> _BakeSpec:
    """Validate study environment inputs and compute content-addressed bake metadata."""
    env = document.environment
    if not env.lock:
        raise ValueError("`sendit image bake` requires [environment].lock in study.toml")
    if not env.image:
        raise ValueError("`sendit image bake` requires [environment].image in study.toml")
    lock_path = study_root / env.lock
    if not lock_path.is_file():
        raise FileNotFoundError(f"lock file not found: {lock_path}")

    base_image = env.image
    if not pinned(base_image):
        resolved = resolve(base_image)
        if resolved:
            base_image = resolved
    lock_sha256 = file_sha256(lock_path)
    env_hash = compute_env_hash(base_image, env.python, lock_sha256)
    repo = registry.rstrip("/")
    tag = f"{repo}:env-{env_hash}"
    warnings: list[str] = []
    host_arch = _platform.machine().lower()
    if builder == "docker" and host_arch in ("arm64", "aarch64") and "amd64" in platform:
        warnings.append(
            "Apple Silicon building linux/amd64 via local Docker uses slow QEMU emulation; "
            "consider --builder remote or a Layer A [cache] volume"
        )
    return _BakeSpec(
        study_name=document.study.name,
        python=env.python,
        lock_path=lock_path,
        lock_sha256=lock_sha256,
        base_image=base_image,
        env_hash=env_hash,
        repo=repo,
        tag=tag,
        warnings=warnings,
    )


def _bake_result(
    spec: _BakeSpec,
    *,
    baked_image: str,
    cached: bool,
    dry_run: bool = False,
    dockerfile: str | None = None,
) -> dict[str, Any]:
    """Assemble the metadata dictionary returned by `bake_image`."""
    result: dict[str, Any] = {
        "env_hash": spec.env_hash,
        "lock_sha256": spec.lock_sha256,
        "base_image": spec.base_image,
        "tag": spec.tag,
        "baked_image": baked_image,
        "cached": cached,
        "study": spec.study_name,
        "warnings": spec.warnings,
    }
    if dry_run:
        result["dry_run"] = True
        result["dockerfile"] = dockerfile
    else:
        result["baked_at"] = time.time()
    return result


def _run_docker_bake(
    spec: _BakeSpec,
    dockerfile: str,
    *,
    pyproject: Path | None,
    platform: str,
    push: bool,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    resolve: Callable[[str], str | None],
) -> str:
    """Build the baked image in a temporary buildx context and return its pinned reference."""
    with tempfile.TemporaryDirectory(prefix="sendit-bake-") as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        shutil.copy2(spec.lock_path, ctx_dir / spec.lock_path.name)
        if pyproject is not None:
            shutil.copy2(pyproject, ctx_dir / "pyproject.toml")
        cmd = ["docker", "buildx", "build", "--platform", platform, "-t", spec.tag]
        cmd.append("--push" if push else "--load")
        cmd.append(str(ctx_dir))
        done = run_cmd(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            detail = (done.stderr or done.stdout or "").strip()[-1000:]
            raise RuntimeError(f"image build failed (exit {done.returncode}): {detail}")
        baked = resolve(spec.tag) if push else None
        if not baked:
            matched = _DIGEST_RE.search(f"{done.stdout}\n{done.stderr}")
            baked = f"{spec.repo}@{matched.group(0)}" if matched else spec.tag
        return baked


def bake_image(
    study_root: Path,
    document: StudyDocument,
    registry: str,
    *,
    home_root: Path | None = None,
    builder: str = "docker",
    platform: str = "linux/amd64",
    push: bool = True,
    dry_run: bool = False,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    lookup: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Build (or reuse from registry) a deterministic pre-baked image for a study's lockfile."""
    resolve = find_digest if lookup is None else lookup
    spec = _resolve_bake_spec(
        study_root, document, registry, builder=builder, platform=platform, resolve=resolve
    )

    existing = resolve(spec.tag)
    if existing and pinned(existing):
        result = _bake_result(spec, baked_image=existing, cached=True)
        if home_root is not None and not dry_run:
            record_baked_image(home_root, result)
        return result

    pyproject_path = spec.lock_path.parent / "pyproject.toml"
    pyproject = (
        pyproject_path if spec.lock_path.name == "uv.lock" and pyproject_path.is_file() else None
    )
    dockerfile = render_baked_dockerfile(
        spec.base_image,
        spec.python,
        spec.lock_path.name,
        spec.env_hash,
        spec.lock_sha256,
        has_pyproject=pyproject is not None,
    )
    if dry_run:
        return _bake_result(
            spec, baked_image=spec.tag, cached=False, dry_run=True, dockerfile=dockerfile
        )

    baked = _run_docker_bake(
        spec,
        dockerfile,
        pyproject=pyproject,
        platform=platform,
        push=push,
        run_cmd=run_cmd,
        resolve=resolve,
    )
    result = _bake_result(spec, baked_image=baked, cached=False)
    if home_root is not None:
        record_baked_image(home_root, result)
    return result


def find_digest(image: str) -> str | None:
    """Ask a public registry which digest a tag means now. Returns the full pinned name."""
    name, _, tag = image.partition(":") if image.count(":") == 1 else image.rpartition(":")
    first, _, rest = name.partition("/")
    if rest and ("." in first or ":" in first):
        host, path = first, rest
    else:
        host, path = "registry-1.docker.io", name if rest else f"library/{name}"
    url = f"https://{host}/v2/{path}/manifests/{tag or 'latest'}"
    headers = {"Accept": _ACCEPT}
    try:
        for _ in range(2):
            request = urllib.request.Request(url, headers=headers, method="HEAD")
            try:
                with urllib.request.urlopen(request, timeout=10) as answer:
                    digest = answer.headers["Docker-Content-Digest"]
                    return f"{name}@{digest}" if digest else None
            except urllib.error.HTTPError as exc:
                if exc.code != 401:
                    return None
                asked = dict(_CHALLENGE.findall(exc.headers.get("WWW-Authenticate", "")))
                query = f"?service={asked['service']}&scope=repository:{path}:pull"
                with urllib.request.urlopen(asked["realm"] + query, timeout=10) as answer:
                    headers["Authorization"] = f"Bearer {json.load(answer)['token']}"
    except (OSError, KeyError, ValueError):
        return None
    return None


__all__ = [
    "bake_image",
    "compute_env_hash",
    "find_digest",
    "load_baked_images",
    "pinned",
    "record_baked_image",
    "render_baked_dockerfile",
]
