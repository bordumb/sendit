"""A small client for AWS services, with the standard library only."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any

from .keys import KeySource
from .signing import sign

EC2_VERSION = "2016-11-15"
_BUSY = {"RequestLimitExceeded", "Throttling", "ThrottlingException", "InternalError"}


class AwsError(RuntimeError):
    """AWS refused a request, or could not be reached."""

    def __init__(self, code: str, detail: str) -> None:
        """Keep AWS's own name for the problem."""
        super().__init__(f"{detail} ({code})")
        self.code = code
        self.detail = detail


class AwsApi:
    """Signs and sends requests to the services of one region."""

    def __init__(
        self, keys: KeySource, region: str, *, endpoint: str | None = None, patience: float = 1.0
    ) -> None:
        """Remember who asks. `endpoint` replaces the real address, for tests and copies."""
        self.region = region
        self._keys = keys
        self._endpoint = endpoint
        self._patience = patience

    def ec2(self, action: str, fields: Mapping[str, Any] | None = None) -> ET.Element:
        """Call an EC2 action. Lists and tables in `fields` are written the way EC2 wants."""
        pairs = {"Action": action, "Version": EC2_VERSION, **flatten(fields or {})}
        body = urllib.parse.urlencode(pairs).encode()
        kind = "application/x-www-form-urlencoded; charset=utf-8"
        text = self._send("ec2", self.region, "POST", "/", body, {"content-type": kind})
        root = ET.fromstring(text)  # noqa: S314 - it comes from AWS over an encrypted link
        for element in root.iter():
            element.tag = element.tag.rpartition("}")[2]
        return root

    def json(self, service: str, target: str, body: Any, *, region: str | None = None) -> Any:
        """Call a service that speaks JSON and picks its action by a header."""
        words = {"content-type": "application/x-amz-json-1.1", "x-amz-target": target}
        data = json.dumps(body).encode()
        return json.loads(self._send(service, region or self.region, "POST", "/", data, words))

    def rest(self, service: str, method: str, path: str, body: Any = None) -> Any:
        """Call a service that speaks JSON and picks its action by the path."""
        data = b"" if body is None else json.dumps(body).encode()
        text = self._send(
            service, self.region, method, path, data, {"content-type": "application/json"}
        )
        return json.loads(text) if text.strip() else None

    def _send(
        self, service: str, region: str, method: str, path: str, body: bytes, words: dict[str, str]
    ) -> bytes:
        host = "api.pricing" if service == "pricing" else service
        base = self._endpoint or f"https://{host}.{region}.amazonaws.com"
        url = base + path
        digest = hashlib.sha256(body).hexdigest()
        for attempt in range(1, 5):
            headers = sign(method, url, words, digest, self._keys(), region=region, service=service)
            request = urllib.request.Request(url, body or None, headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=60) as answer:
                    return answer.read()
            except urllib.error.HTTPError as exc:
                error = _problem(exc)
                again = exc.code >= 500 or exc.code == 429 or error.code in _BUSY
                # Running out of machines is reported as a 500 too, and asking again is no help.
                again = again and "Capacity" not in error.code
            except OSError as exc:
                error = AwsError("NoAnswer", str(getattr(exc, "reason", exc)))
                again = True
            if attempt == 4 or not again:
                raise error
            time.sleep(self._patience * 2**attempt / 2)
        raise AssertionError("unreachable")


def flatten(fields: Mapping[str, Any], before: str = "") -> dict[str, str]:
    """Write nested data as `Name.1.Part=value`, which is how EC2 reads it."""
    found: dict[str, str] = {}
    for name, value in fields.items():
        where = f"{before}{name}"
        if value is None:
            continue
        if isinstance(value, Mapping):
            found |= flatten(value, f"{where}.")
        elif isinstance(value, list | tuple):
            numbered = {str(n): item for n, item in enumerate(value, 1)}
            found |= flatten(numbered, f"{where}.")
        elif isinstance(value, bool):
            found[where] = str(value).lower()
        else:
            found[where] = str(value)
    return found


def _problem(error: urllib.error.HTTPError) -> AwsError:
    text = error.read(20000).decode(errors="replace").strip()
    try:
        if text.startswith("<"):
            root = ET.fromstring(text)  # noqa: S314 - it comes from AWS over an encrypted link
            return AwsError(root.findtext(".//Code") or "Error", root.findtext(".//Message") or "")
        data = json.loads(text)
        code = str(data.get("__type") or error.headers.get("x-amzn-ErrorType") or error.code)
        detail = data.get("message") or data.get("Message") or ""
        return AwsError(code.rpartition("#")[2].partition(":")[0], detail)
    except (ET.ParseError, ValueError, AttributeError):
        return AwsError(str(error.code), text[:300] or str(error.reason))
