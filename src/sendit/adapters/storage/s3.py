"""A blob store in any S3-compatible bucket."""

from __future__ import annotations

import base64
import hashlib
import http.client
import os
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

from ...domain.jobs import BlobRef
from ..aws.keys import KeySource
from ..aws.signing import EMPTY, presign, sign
from .local import CorruptBlobError, checked_name

LINK_SECONDS = 6 * 3600
# S3 accepts at most this much in one request.
LARGEST_FILE = 5 * 1024**3


class StoreError(OSError):
    """The bucket refused a request or could not be reached."""

    def __init__(self, status: int, code: str, action: str) -> None:
        """Say what was attempted, without showing any link or key."""
        super().__init__(f"the store could not {action}: {code}")
        self.status = status
        self.code = code


class S3BlobStore:
    """Objects named `<prefix>/blobs/<first two characters>/<sha256>` and `<prefix>/records/…`."""

    def __init__(
        self,
        url: str,
        keys: KeySource,
        *,
        endpoint: str | None = None,
        region: str = "us-east-1",
        patience: float = 1.0,
    ) -> None:
        """Connect to `s3://bucket/prefix`.

        Raises:
            ValueError: If the address is not an S3 address, or would be sent unencrypted.
        """
        parts = urlsplit(url)
        if parts.scheme != "s3" or not parts.netloc:
            raise ValueError(f"{url!r} must look like s3://bucket/folder")
        self._keys = keys
        self._region = region
        self._patience = patience
        prefix = parts.path.strip("/")
        self._prefix = f"{prefix}/" if prefix else ""
        if endpoint is not None:
            where = urlsplit(endpoint)
            local = where.hostname in ("127.0.0.1", "localhost", "::1")
            if where.scheme != "https" and not local:
                raise ValueError(f"{endpoint} must use https")
            self._base = f"{endpoint.rstrip('/')}/{parts.netloc}"
        elif "." in parts.netloc:
            self._base = f"https://s3.{region}.amazonaws.com/{parts.netloc}"
        else:
            self._base = f"https://{parts.netloc}.s3.{region}.amazonaws.com"
        self._known: set[str] = set()

    @property
    def local_root(self) -> Path | None:
        """A bucket is not a folder."""
        return None

    @property
    def largest_file(self) -> int:
        """The most bytes one file may have."""
        return LARGEST_FILE

    def _blob(self, sha256: str) -> str:
        if len(sha256) != 64 or not all(ch in "0123456789abcdef" for ch in sha256):
            raise ValueError(f"invalid blob name {sha256!r}")
        return f"{self._prefix}blobs/{sha256[:2]}/{sha256}"

    def _address(self, key: str) -> str:
        return f"{self._base}/{quote(key, safe='/-_.~')}" if key else f"{self._base}/"

    def _call(
        self,
        method: str,
        key: str,
        action: str,
        *,
        body: bytes | Path | None = None,
        sha256: str = EMPTY,
        headers: Mapping[str, str] | None = None,
        query: Mapping[str, str] | None = None,
        accept: tuple[int, ...] = (),
    ) -> http.client.HTTPResponse | urllib.error.HTTPError:
        url = self._address(key) + (f"?{urlencode(query, quote_via=quote)}" if query else "")
        size = body.stat().st_size if isinstance(body, Path) else len(body or b"")
        extra = {**(headers or {})}
        if body is not None:
            extra |= {"content-length": str(size), "content-type": "application/octet-stream"}
        error: StoreError | None = None
        for attempt in range(5):
            if attempt:
                time.sleep(min(self._patience * 2**attempt / 4, 20.0))
            signed = sign(
                method, url, extra, sha256, self._keys(), region=self._region, service="s3"
            )
            stream: Any = body.open("rb") if isinstance(body, Path) else body
            request = urllib.request.Request(url, stream, signed, method=method)
            try:
                return urllib.request.urlopen(request, timeout=600)
            except urllib.error.HTTPError as exc:
                if exc.code in accept:
                    return exc
                code = _code(exc)
                error = StoreError(exc.code, code, action)
                # 409 means another writer is busy with the same name right now.
                if exc.code < 500 and exc.code not in (408, 409, 429):
                    raise error from None
            except (OSError, http.client.HTTPException) as exc:
                error = StoreError(0, str(getattr(exc, "reason", exc)), action)
            finally:
                if isinstance(body, Path):
                    stream.close()
        assert error is not None
        raise error

    def has(self, sha256: str) -> bool:
        """Whether a blob is stored."""
        if sha256 in self._known:
            return True
        with self._call("HEAD", self._blob(sha256), "look for a file", accept=(404,)) as answer:
            found = answer.status == 200
        if found:
            self._known.add(sha256)
        return found

    def put_file(self, path: Path, *, expected: str | None = None) -> BlobRef:
        """Upload a file. The store checks the bytes it received against the hash."""
        with path.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        size = path.stat().st_size
        if expected is not None and sha256 != expected:
            raise CorruptBlobError(f"{path} has hash {sha256}, expected {expected}")
        if size > LARGEST_FILE:
            raise StoreError(0, "a file may have at most 5 GB. Split it up", f"save {path.name}")
        self._put(sha256, path)
        return BlobRef(sha256=sha256, size=size)

    def put_bytes(self, data: bytes) -> BlobRef:
        """Upload bytes."""
        sha256 = hashlib.sha256(data).hexdigest()
        self._put(sha256, data)
        return BlobRef(sha256=sha256, size=len(data))

    def _put(self, sha256: str, body: bytes | Path) -> None:
        # Uploads are checked and all-or-nothing, so a file that is there is whole.
        if self.has(sha256):
            return
        headers = checksum_header(sha256)
        with self._call(
            "PUT", self._blob(sha256), "save a file", body=body, sha256=sha256, headers=headers
        ):
            self._known.add(sha256)

    def read(self, sha256: str) -> bytes:
        """Return a blob's bytes after checking its hash."""
        with self._call("GET", self._blob(sha256), f"read {sha256[:12]}") as answer:
            data = answer.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise CorruptBlobError(f"blob {sha256} is damaged")
        return data

    def fetch(self, sha256: str, destination: Path) -> None:
        """Download a blob to a file after checking its hash."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".tmp-", dir=destination.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as output:
                if self._copy(sha256, output) != sha256:
                    raise CorruptBlobError(f"blob {sha256} is damaged")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _copy(self, sha256: str, output: Any = None) -> str:
        digest = hashlib.sha256()
        with self._call("GET", self._blob(sha256), f"read {sha256[:12]}") as answer:
            while block := answer.read(1024 * 1024):
                digest.update(block)
                if output is not None:
                    output.write(block)
        return digest.hexdigest()

    def verify(self, sha256: str) -> bool:
        """Whether the stored bytes still match their name.

        The store keeps the checksum it verified at upload. One without that is read back.
        """
        headers = {"x-amz-checksum-mode": "ENABLED"}
        with self._call(
            "HEAD", self._blob(sha256), "check a file", headers=headers, accept=(404,)
        ) as answer:
            if answer.status == 404:
                self._known.discard(sha256)
                return False
            kept = answer.headers.get("x-amz-checksum-sha256")
        if kept is not None:
            return kept == _checksum(sha256)
        return self._copy(sha256) == sha256

    def upload_link(self, sha256: str, size: int) -> str | None:
        """Return a link that accepts only these bytes."""
        del size
        return self._link("PUT", sha256, checksum_header(sha256))

    def download_link(self, sha256: str) -> str | None:
        """Return a link to one file."""
        return self._link("GET", sha256)

    def _link(self, method: str, sha256: str, headers: Mapping[str, str] | None = None) -> str:
        address = self._address(self._blob(sha256))
        return presign(
            method,
            address,
            self._keys(),
            region=self._region,
            seconds=LINK_SECONDS,
            headers=headers,
        )

    def put_record(self, name: str, data: bytes, *, only_if_absent: bool = False) -> bool:
        """Store a small named record."""
        key = f"{self._prefix}records/{checked_name(name)}"
        headers = {"if-none-match": "*"} if only_if_absent else {}
        accept = (412,) if only_if_absent else ()
        sha256 = hashlib.sha256(data).hexdigest()
        with self._call(
            "PUT", key, f"save {name}", body=data, sha256=sha256, headers=headers, accept=accept
        ) as answer:
            if answer.status != 412:
                return True
        # A retry after a lost answer finds the record this call wrote itself.
        return False

    def get_record(self, name: str) -> bytes | None:
        """Return a named record."""
        key = f"{self._prefix}records/{checked_name(name)}"
        with self._call("GET", key, f"read {name}", accept=(404,)) as answer:
            return None if answer.status == 404 else answer.read()

    def list_records(self, prefix: str) -> Iterator[str]:
        """List record names under a prefix, in order."""
        base = f"{self._prefix}records/"
        query = {"list-type": "2", "prefix": base + prefix}
        while True:
            with self._call("GET", "", "list records", query=query) as answer:
                page = ET.fromstring(answer.read())
            space = page.tag.partition("}")[0] + "}" if page.tag.startswith("{") else ""
            for item in page.iter(f"{space}Key"):
                yield (item.text or "").removeprefix(base)
            following = page.findtext(f"{space}NextContinuationToken")
            if not following:
                return
            query["continuation-token"] = following

    def delete_blob(self, sha256: str) -> None:
        """Remove a blob."""
        self._known.discard(sha256)
        with self._call("DELETE", self._blob(sha256), "delete a file", accept=(404,)):
            pass


def checksum_header(sha256: str) -> dict[str, str]:
    """Return the header that makes S3 refuse any other bytes."""
    return {"x-amz-checksum-sha256": _checksum(sha256)}


def _checksum(sha256: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256)).decode()


def _code(error: urllib.error.HTTPError) -> str:
    try:
        text = error.read(4000).decode(errors="replace")
    except (OSError, http.client.HTTPException):
        return str(error.reason or f"HTTP {error.code}")
    start, end = text.find("<Code>"), text.find("</Code>")
    code = text[start + 6 : end] if 0 <= start < end else (error.reason or f"HTTP {error.code}")
    if error.code == 403 and "<Code>" not in text:
        return "access denied. Check store.credential"
    if code in ("PermanentRedirect", "AuthorizationHeaderMalformed"):
        code += " (is store.region right?)"
    return str(code)
