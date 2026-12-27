"""What the Fly.io host and the Fly.io provider share.

Facts about the API are in `docs/provider-apis.md`.
"""

from __future__ import annotations

import base64
import threading
import time
from collections.abc import Callable
from typing import Any

from .http import ApiError, JsonApi

ENDPOINT = "https://api.machines.dev/v1"
# Preset sizes: kind, processors, memory in MB, and dollars an hour in Ashburn (iad).
# Read from https://fly.io/pricing.md on 2026-12-27. The API does not report prices.
SIZES: dict[str, tuple[str, int, int, float]] = {
    "shared-1x": ("shared", 1, 256, 0.0030),
    "shared-2x": ("shared", 2, 512, 0.0061),
    "shared-4x": ("shared", 4, 1024, 0.0122),
    "shared-8x": ("shared", 8, 2048, 0.0244),
    "performance-1x": ("performance", 1, 2048, 0.0458),
    "performance-2x": ("performance", 2, 4096, 0.0917),
    "performance-4x": ("performance", 4, 8192, 0.1833),
    "performance-8x": ("performance", 8, 16384, 0.3667),
    "performance-16x": ("performance", 16, 32768, 0.7334),
}
EXTRA_GB_HOUR = 6.00 / 720
# Other regions cost more than Ashburn.
REGIONS = {"iad": 1.0, "lhr": 1.135, "fra": 1.154, "sjc": 1.192, "sin": 1.269, "nrt": 1.308}


class FlyApi:
    """The Machines API, kept under its limit of about one request a second per operation."""

    def __init__(
        self, token: str, *, endpoint: str = ENDPOINT, patience: float = 1.0, pause: float = 1.0
    ) -> None:
        """Remember the token. Fly's newer tokens carry their own scheme."""
        words = token if token.startswith("FlyV1 ") else f"Bearer {token}"
        self._api = JsonApi(endpoint, {"Authorization": words}, patience=patience)
        self._pause = pause
        self._next = 0.0
        self._lock = threading.Lock()

    def call(self, method: str, path: str, body: Any = None, **query: Any) -> Any:
        """Send one request. Creating things is never repeated blindly."""
        if method != "GET":
            with self._lock:
                wait = self._next - time.monotonic()
                self._next = max(time.monotonic(), self._next) + self._pause
            if wait > 0:
                time.sleep(wait)
        return self._api.call(method, path, body, query=query or None, safe=method != "POST")

    def find(self, path: str) -> Any:
        """Return something, or nothing if it does not exist."""
        try:
            return self.call("GET", path)
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

    def ensure_app(self, name: str, organization: str) -> None:
        """Create an app unless we have it. App names are shared by everyone on Fly.io.

        Raises:
            ValueError: If somebody else has the name.
        """
        taken = ValueError(
            f"the Fly.io app name {name!r} belongs to somebody else. Choose another with "
            "options.app"
        )
        try:
            if self.find(f"/apps/{name}") is not None:
                return
            self.call("POST", "/apps", {"name": name, "org_slug": organization})
        except ApiError as exc:
            if exc.status in (403, 422):
                raise taken from exc
            raise


def file(path: str, text: str) -> dict[str, Any]:
    """Describe a file that Fly.io writes into a machine before it starts."""
    return {"guest_path": path, "raw_value": base64.b64encode(text.encode()).decode()}


def until(check: Callable[[], Any], patience: float, every: float) -> Any:
    """Ask again until the answer is true, or return the last answer."""
    deadline = time.monotonic() + patience
    while True:
        found = check()
        if found or time.monotonic() > deadline:
            return found
        time.sleep(every)
