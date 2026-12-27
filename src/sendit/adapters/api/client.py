"""Talking to a coordinator, wherever it is."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ...domain.jobs import BlobRef
from ..storage.local import CorruptBlobError
from ..storage.s3 import checksum_header

Dial = Callable[[], http.client.HTTPConnection]


class CoordinatorError(RuntimeError):
    """The coordinator said no. `kind` says why in one word."""

    def __init__(self, kind: str, message: str) -> None:
        """Keep the reason."""
        super().__init__(message)
        self.kind = kind


class CoordinatorUnreachableError(ConnectionError):
    """Nobody answers at the coordinator's address."""


def dial_url(url: str) -> Dial:
    """Connect over HTTPS, or plain HTTP to this computer only.

    Raises:
        ValueError: If a token would be sent without encryption.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme == "https":
        context = ssl.create_default_context()
        return lambda: http.client.HTTPSConnection(host, parts.port, timeout=120, context=context)
    if parts.scheme != "http" or host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"{url} must use https, because your token is sent to it")
    return lambda: http.client.HTTPConnection(host, parts.port, timeout=120)


class _Piped(http.client.HTTPConnection):
    """HTTP through a command such as `ssh -W`, so nothing listens on a public port."""

    def __init__(self, command: tuple[str, ...]) -> None:
        super().__init__("coordinator", timeout=120)
        self._command = command
        self._process: subprocess.Popen[bytes] | None = None

    def connect(self) -> None:
        mine, theirs = socket.socketpair()
        self._process = subprocess.Popen(
            list(self._command), stdin=theirs.fileno(), stdout=theirs.fileno()
        )
        theirs.close()
        mine.settimeout(120)
        self.sock = mine

    def close(self) -> None:
        super().close()
        if self._process is not None:
            self._process.terminate()
            self._process.wait()
            self._process = None


def dial_command(command: tuple[str, ...]) -> Dial:
    """Connect through a command's input and output."""
    return lambda: _Piped(command)


class ApiClient:
    """One coordinator, one token."""

    def __init__(self, dial: Dial, token: str, where: str = "the coordinator") -> None:
        """Remember how to connect."""
        self._dial = dial
        self._token = token
        self._where = where
        self._local = threading.local()

    def _request(
        self, method: str, path: str, body: Any = None, size: int | None = None, tries: int = 3
    ) -> http.client.HTTPResponse:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if size is not None:
            headers["Content-Length"] = str(size)
        problem: Exception | None = None
        for attempt in range(tries):
            if attempt:
                time.sleep(0.3 * attempt)
            link = getattr(self._local, "link", None)
            if link is None:
                link = self._local.link = self._dial()
            try:
                if hasattr(body, "seek"):
                    body.seek(0)
                link.request(method, path, body, headers)
                return link.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                problem = exc
                link.close()
                self._local.link = None
        raise CoordinatorUnreachableError(f"cannot reach {self._where}: {problem}")

    def _checked(self, answer: http.client.HTTPResponse) -> Any:
        text = answer.read()
        try:
            data = json.loads(text)
        except ValueError:
            raise CoordinatorError(
                "internal", f"unexpected answer (HTTP {answer.status})"
            ) from None
        if error := data.get("error"):
            raise CoordinatorError(error["kind"], error["message"])
        return data

    def call(self, operation: str, **args: Any) -> Any:
        """Ask for one operation.

        Raises:
            CoordinatorError: If the coordinator refuses.
            CoordinatorUnreachableError: If it does not answer.
        """
        data = json.dumps(args).encode()
        # Everything else can be repeated without harm.
        tries = 1 if operation == "token_create" else 3
        path = f"/v1/call/{operation}"
        return self._checked(self._request("POST", path, data, len(data), tries))["ok"]

    def put(self, sha256: str, path: Path) -> None:
        """Send a file."""
        with path.open("rb") as source:
            answer = self._request("PUT", f"/v1/blobs/{sha256}", source, path.stat().st_size)
        self._checked(answer)

    def get(self, sha256: str, output: Any) -> None:
        """Receive a file."""
        answer = self._request("GET", f"/v1/blobs/{sha256}")
        if answer.status != 200:
            self._checked(answer)
        while block := answer.read(1024 * 1024):
            output.write(block)

    def close(self) -> None:
        """Hang up."""
        if link := getattr(self._local, "link", None):
            link.close()
            self._local.link = None


class RemoteFiles:
    """The coordinator's store as seen by a client: files only, never records."""

    def __init__(self, api: ApiClient) -> None:
        """Remember the coordinator."""
        self._api = api
        self._known: set[str] = set()

    @property
    def local_root(self) -> Path | None:
        """The store is somewhere else."""
        return None

    @property
    def largest_file(self) -> int:
        """The coordinator checks sizes itself."""
        return 2**63

    def has(self, sha256: str) -> bool:
        """Whether a file is stored."""
        if sha256 not in self._known and not self._api.call("missing", names=[sha256]):
            self._known.add(sha256)
        return sha256 in self._known

    def put_file(self, path: Path, *, expected: str | None = None) -> BlobRef:
        """Upload a file, straight to the bucket when there is one."""
        with path.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected is not None and sha256 != expected:
            raise CorruptBlobError(f"{path} has hash {sha256}, expected {expected}")
        ref = BlobRef(sha256=sha256, size=path.stat().st_size)
        if self.has(sha256):
            return ref
        link = self._api.call("upload", sha256=sha256, size=ref.size)["link"]
        if link is None:
            self._api.put(sha256, path)
        else:
            _put_link(link, path, sha256, ref.size)
        self._known.add(sha256)
        return ref

    def put_bytes(self, data: bytes) -> BlobRef:
        """Upload bytes."""
        with tempfile.NamedTemporaryFile() as output:
            output.write(data)
            output.flush()
            return self.put_file(Path(output.name))

    def read(self, sha256: str) -> bytes:
        """Return a file's bytes after checking its hash."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "file"
            self.fetch(sha256, path)
            return path.read_bytes()

    def fetch(self, sha256: str, destination: Path) -> None:
        """Download a file after checking its hash."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".tmp-", dir=destination.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as output:
                link = self._api.call("download", sha256=sha256)["link"]
                if link is None:
                    self._api.get(sha256, output)
                else:
                    with urllib.request.urlopen(link, timeout=600) as answer:
                        while block := answer.read(1024 * 1024):
                            output.write(block)
            with temporary.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != sha256:
                    raise CorruptBlobError(f"file {sha256} arrived damaged")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def verify(self, sha256: str) -> bool:
        """Whether a file is stored."""
        return self.has(sha256)

    def upload_link(self, sha256: str, size: int) -> str | None:
        """Ask the coordinator for a link."""
        return self._api.call("upload", sha256=sha256, size=size)["link"]

    def download_link(self, sha256: str) -> str | None:
        """Ask the coordinator for a link."""
        return self._api.call("download", sha256=sha256)["link"]

    def put_record(self, name: str, data: bytes, *, only_if_absent: bool = False) -> bool:
        """Only the coordinator writes records."""
        raise NotImplementedError(f"a client cannot write {name}")

    def get_record(self, name: str) -> bytes | None:
        """Only the coordinator reads records."""
        raise NotImplementedError(f"a client cannot read {name}")

    def list_records(self, prefix: str) -> Iterator[str]:
        """Only the coordinator reads records."""
        raise NotImplementedError(f"a client cannot list {prefix}")

    def delete_blob(self, sha256: str) -> None:
        """Only the coordinator deletes files."""
        raise NotImplementedError(f"a client cannot delete {sha256}")


def _put_link(link: str, path: Path, sha256: str, size: int) -> None:
    headers: Mapping[str, str] = {
        "Content-Length": str(size),
        "Content-Type": "application/octet-stream",
        **checksum_header(sha256),
    }
    for attempt in range(4):
        if attempt:
            time.sleep(2**attempt)
        with path.open("rb") as source:
            request = urllib.request.Request(link, source, dict(headers), method="PUT")
            try:
                urllib.request.urlopen(request, timeout=3600).close()
                return
            except urllib.error.HTTPError as exc:
                problem = f"HTTP {exc.code}"
            except OSError as exc:
                problem = str(getattr(exc, "reason", exc))
    raise CoordinatorError("transfer", f"could not upload {path.name} to the store: {problem}")
