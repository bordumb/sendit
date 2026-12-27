"""Finding the digest behind a container image tag."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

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


def pinned(image: str) -> bool:
    """Whether an image is named by its digest, which can never change."""
    return "@sha256:" in image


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
