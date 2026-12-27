"""A small JSON client for provider APIs. Credentials never reach a message or a log."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any


class ApiError(RuntimeError):
    """A provider refused a request or could not be reached."""

    def __init__(self, status: int, detail: str) -> None:
        """Keep the status code, or 0 when there was no answer."""
        super().__init__(f"{detail} (HTTP {status})" if status else detail)
        self.status = status
        self.detail = detail


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Following a redirect could send the credential to another host."""

    def redirect_request(self, req: Any, fp: Any, code: Any, msg: Any, headers: Any, newurl: Any):  # noqa: ANN201
        """Treat every redirect as an error."""
        return


class JsonApi:
    """Calls one HTTP API with one credential."""

    def __init__(
        self, base: str, headers: Mapping[str, str], *, timeout: float = 60, patience: float = 1.0
    ) -> None:
        """Remember where to call.

        Raises:
            ValueError: If the address would send a credential without encryption.
        """
        parts = urllib.parse.urlsplit(base)
        if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"{base} must use https, because a credential is sent to it")
        self.base = base.rstrip("/")
        self._headers = dict(headers)
        self._timeout = timeout
        self._patience = patience
        self._opener = urllib.request.build_opener(_NoRedirects)

    def call(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        query: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        safe: bool | None = None,
    ) -> Any:
        """Send a request and return the parsed answer.

        Requests that are `safe` to repeat are tried up to 4 times when the provider is busy
        or unreachable. By default only reading and deleting are safe.

        Raises:
            ApiError: If the provider refuses, or never answers.
        """
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode(
                {key: value for key, value in query.items() if value is not None}, doseq=True
            )
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        words = {"Accept": "application/json", "User-Agent": "sendit", **self._headers}
        words |= {"Content-Type": "application/json"} if data is not None else {}
        words |= dict(headers or {})
        tries = 4 if (method in ("GET", "DELETE") if safe is None else safe) else 1
        for attempt in range(1, tries + 1):
            request = urllib.request.Request(url, data, words, method=method)
            try:
                with self._opener.open(request, timeout=self._timeout) as answer:
                    text = answer.read()
                return json.loads(text) if text.strip() else None
            except urllib.error.HTTPError as exc:
                error = ApiError(exc.code, _detail(exc))
                wait = exc.headers.get("Retry-After", "") if exc.headers else ""
            except (OSError, http.client.HTTPException, ValueError) as exc:
                reason = getattr(exc, "reason", exc)
                error, wait = ApiError(0, f"no usable answer from {self._host()}: {reason}"), ""
            if attempt == tries or not (error.status in (0, 408, 429) or error.status >= 500):
                raise error
            pause = _retry_delay(wait, self._patience * 2**attempt / 2)
            time.sleep(min(pause, 30.0))
        raise AssertionError("unreachable")

    def _host(self) -> str:
        return urllib.parse.urlsplit(self.base).netloc


def _retry_delay(header: str, default: float) -> float:
    text = header.strip()
    if text:
        try:
            value = float(text)
        except ValueError:
            return default
        if value >= 0:
            return value
    return default


def _detail(error: urllib.error.HTTPError) -> str:
    try:
        text = error.read(4000).decode(errors="replace").strip()
    except (OSError, http.client.HTTPException):
        return str(error.reason or f"HTTP {error.code}")
    try:
        data = json.loads(text)
    except ValueError:
        return text[:300] or str(error.reason)
    if isinstance(data, dict):
        for name in ("detail", "message", "error", "title"):
            value = data.get(name)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, dict) and isinstance(value.get("message"), str) and value["message"]:
                return value["message"]
    return text[:300]
