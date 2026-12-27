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
    env = document.environment
    if not env.lock:
        raise ValueError("`sendit image bake` requires [environment].lock in study.toml")
    if not env.image:
        raise ValueError("`sendit image bake` requires [environment].image in study.toml")
    lock_path = study_root / env.lock
    if not lock_path.is_file():
        raise FileNotFoundError(f"lock file not found: {lock_path}")

    resolve = find_digest if lookup is None else lookup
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

    existing = resolve(tag)
    if existing and pinned(existing):
        result = {
            "env_hash": env_hash,
            "lock_sha256": lock_sha256,
            "base_image": base_image,
            "tag": tag,
            "baked_image": existing,
            "cached": True,
            "study": document.study.name,
            "baked_at": time.time(),
            "warnings": warnings,
        }
        if home_root is not None and not dry_run:
            record_baked_image(home_root, result)
        return result

    pyproject = lock_path.parent / "pyproject.toml"
    has_pyproject = lock_path.name == "uv.lock" and pyproject.is_file()
    dockerfile = render_baked_dockerfile(
        base_image,
        env.python,
        lock_path.name,
        env_hash,
        lock_sha256,
        has_pyproject=has_pyproject,
    )
    if dry_run:
        return {
            "env_hash": env_hash,
            "lock_sha256": lock_sha256,
            "base_image": base_image,
            "tag": tag,
            "baked_image": tag,
            "cached": False,
            "dry_run": True,
            "dockerfile": dockerfile,
            "study": document.study.name,
            "warnings": warnings,
        }

    with tempfile.TemporaryDirectory(prefix="sendit-bake-") as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        shutil.copy2(lock_path, ctx_dir / lock_path.name)
        if has_pyproject:
            shutil.copy2(pyproject, ctx_dir / "pyproject.toml")
        cmd = ["docker", "buildx", "build", "--platform", platform, "-t", tag]
        cmd.append("--push" if push else "--load")
        cmd.append(str(ctx_dir))
        done = run_cmd(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            detail = (done.stderr or done.stdout or "").strip()[-1000:]
            raise RuntimeError(f"image build failed (exit {done.returncode}): {detail}")
        baked = resolve(tag) if push else None
        if not baked:
            matched = _DIGEST_RE.search(f"{done.stdout}\n{done.stderr}")
            baked = f"{repo}@{matched.group(0)}" if matched else tag

    result = {
        "env_hash": env_hash,
        "lock_sha256": lock_sha256,
        "base_image": base_image,
        "tag": tag,
        "baked_image": baked,
        "cached": False,
        "study": document.study.name,
        "baked_at": time.time(),
        "warnings": warnings,
    }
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
