"""AWS Signature Version 4, for request headers and for short-lived links."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import parse_qsl, quote, urlsplit

ALGORITHM = "AWS4-HMAC-SHA256"
UNSIGNED = "UNSIGNED-PAYLOAD"
EMPTY = hashlib.sha256(b"").hexdigest()


@dataclass(frozen=True)
class Keys:
    """One set of access keys. Temporary ones carry a token and a time they stop working."""

    access: str
    secret: str
    token: str | None = None
    expires: float | None = None

    def __repr__(self) -> str:
        """Never show the secret."""
        return f"Keys({self.access[:4]}…)"


def _escape(text: str, safe: str = "") -> str:
    return quote(text, safe=f"-_.~{safe}")


def _canonical_query(pairs: list[tuple[str, str]]) -> str:
    return "&".join(f"{k}={v}" for k, v in sorted((_escape(k), _escape(v)) for k, v in pairs))


def _signature(
    keys: Keys, scope: tuple[str, str, str], stamp: str, canonical: str
) -> tuple[str, str]:
    day, region, service = scope
    where = f"{day}/{region}/{service}/aws4_request"
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    key = f"AWS4{keys.secret}".encode()
    for part in (day, region, service, "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    text = f"{ALGORITHM}\n{stamp}\n{where}\n{digest}"
    return where, hmac.new(key, text.encode(), hashlib.sha256).hexdigest()


def _canonical(
    method: str, path: str, query: str, headers: Mapping[str, str], payload: str
) -> tuple[str, str]:
    clean = sorted((name.lower(), " ".join(value.split())) for name, value in headers.items())
    names = ";".join(name for name, _ in clean)
    lines = "".join(f"{name}:{value}\n" for name, value in clean)
    return f"{method}\n{path or '/'}\n{query}\n{lines}\n{names}\n{payload}", names


def sign(
    method: str,
    url: str,
    headers: Mapping[str, str],
    payload_sha256: str,
    keys: Keys,
    *,
    region: str,
    service: str,
    now: datetime | None = None,
) -> dict[str, str]:
    """Return the headers of a signed request. The path in `url` must already be escaped."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    parts = urlsplit(url)
    signed = {**headers, "host": parts.netloc, "x-amz-date": stamp}
    if service == "s3":
        signed["x-amz-content-sha256"] = payload_sha256
    if keys.token:
        signed["x-amz-security-token"] = keys.token
    path = parts.path if service == "s3" else _escape(parts.path, "/")
    query = _canonical_query(parse_qsl(parts.query, keep_blank_values=True))
    canonical, names = _canonical(method, path, query, signed, payload_sha256)
    where, signature = _signature(keys, (stamp[:8], region, service), stamp, canonical)
    signed["authorization"] = (
        f"{ALGORITHM} Credential={keys.access}/{where}, SignedHeaders={names}, "
        f"Signature={signature}"
    )
    signed.pop("host")
    return signed


def presign(
    method: str,
    url: str,
    keys: Keys,
    *,
    region: str,
    seconds: int,
    headers: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> str:
    """Return a link that allows one S3 request until it expires.

    Whoever uses the link must send exactly the given headers.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    parts = urlsplit(url)
    signed = {**(headers or {}), "host": parts.netloc}
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    pairs += [
        ("X-Amz-Algorithm", ALGORITHM),
        ("X-Amz-Credential", f"{keys.access}/{stamp[:8]}/{region}/s3/aws4_request"),
        ("X-Amz-Date", stamp),
        ("X-Amz-Expires", str(seconds)),
        ("X-Amz-SignedHeaders", ";".join(sorted(name.lower() for name in signed))),
    ]
    if keys.token:
        pairs.append(("X-Amz-Security-Token", keys.token))
    query = _canonical_query(pairs)
    canonical, _ = _canonical(method, parts.path, query, signed, UNSIGNED)
    _, signature = _signature(keys, (stamp[:8], region, "s3"), stamp, canonical)
    return f"{parts.scheme}://{parts.netloc}{parts.path}?{query}&X-Amz-Signature={signature}"
