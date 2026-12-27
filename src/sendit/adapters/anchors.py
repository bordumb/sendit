"""Outside timestamps: a pushed git tag, or a timestamp service."""

from __future__ import annotations

import base64
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from ..ports.anchors import AnchorError, AnchorPort

GROUP = "sendit.anchors"


def _run(command: list[str], folder: Path) -> str:
    try:
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AnchorError(f"{command[0]} did not work: {exc}") from exc
    if done.returncode != 0:
        raise AnchorError(f"{' '.join(command[:3])} failed: {done.stderr.strip()}")
    return done.stdout


class GitTag:
    """An annotated tag that holds the hash, pushed to a remote."""

    def __init__(self, folder: Path, options: Mapping[str, str]) -> None:
        """Use the repository around a folder. `remote` defaults to origin."""
        self._folder = folder
        self._remote = options.get("remote", "origin")

    def publish(self, name: str, digest: str) -> dict[str, Any]:
        """Create the tag and push only that tag."""
        tag = f"sendit/{name}"
        _run(["git", "tag", "-a", tag, "-m", digest, "--no-sign"], self._folder)
        try:
            _run(["git", "push", self._remote, f"refs/tags/{tag}"], self._folder)
        except AnchorError:
            _run(["git", "tag", "-d", tag], self._folder)
            raise
        url = _run(["git", "remote", "get-url", "--push", self._remote], self._folder).strip()
        # A remote's address can hold a password. The part before @ is never recorded.
        return {"tag": tag, "remote": url.rsplit("@", 1)[-1]}

    def check(self, digest: str, proof: dict[str, Any]) -> str:
        """Read the tag back from the remote."""
        with tempfile.TemporaryDirectory(prefix="sendit-tag-") as raw:
            folder, tag = Path(raw), proof["tag"]
            url = _run(["git", "remote", "get-url", self._remote], self._folder).strip()
            _run(["git", "init", "-q", "--bare", "."], folder)
            _run(
                ["git", "fetch", "-q", "--depth=1", url, f"refs/tags/{tag}:refs/tags/{tag}"], folder
            )
            text = _run(["git", "tag", "-l", "--format=%(contents)", tag], folder)
        if text.strip() != digest:
            raise AnchorError(f"the tag {tag} on the remote holds another hash")
        return f"git tag {tag} on {proof['remote']}"


class Timestamp:
    """A signed timestamp in the RFC 3161 format, from any service that offers one."""

    def __init__(self, folder: Path, options: Mapping[str, str]) -> None:
        """Take the service's `url` and `ca_file`, its certificate for checking."""
        self._folder = folder
        self._options = options

    def publish(self, name: str, digest: str) -> dict[str, Any]:
        """Send the hash, and nothing else, to the service."""
        del name
        if "url" not in self._options:
            raise AnchorError("the timestamp anchor needs a url")
        with tempfile.TemporaryDirectory(prefix="sendit-tsa-") as raw:
            query = Path(raw) / "query"
            command = ["openssl", "ts", "-query", "-digest", digest, "-sha256", "-cert"]
            _run([*command, "-out", str(query)], Path(raw))
            request = urllib.request.Request(
                self._options["url"],
                query.read_bytes(),
                {"Content-Type": "application/timestamp-query"},
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as answer:
                    token = answer.read(1024 * 1024)
            except (urllib.error.URLError, OSError) as exc:
                raise AnchorError(f"the timestamp service did not answer: {exc}") from exc
        proof = {"token": base64.b64encode(token).decode(), "url": self._options["url"]}
        self.check(digest, proof)
        return proof

    def check(self, digest: str, proof: dict[str, Any]) -> str:
        """Check the signature against the service's certificate."""
        if "ca_file" not in self._options:
            raise AnchorError("the timestamp anchor needs ca_file, the service's certificate")
        authority = (self._folder / self._options["ca_file"]).resolve()
        with tempfile.TemporaryDirectory(prefix="sendit-tsa-") as raw:
            token = Path(raw) / "token"
            token.write_bytes(base64.b64decode(proof["token"]))
            command = ["openssl", "ts", "-verify", "-digest", digest, "-in", str(token)]
            _run([*command, "-CAfile", str(authority)], Path(raw))
            text = _run(["openssl", "ts", "-reply", "-in", str(token), "-text"], Path(raw))
        when = next(
            (line.partition(":")[2].strip() for line in text.splitlines() if "Time stamp" in line),
            "an unknown time",
        )
        return f"signed by {proof['url']} at {when}"


BUILT_IN: dict[str, Callable[[Path, Mapping[str, str]], AnchorPort]] = {
    "git-tag": GitTag,
    "timestamp": Timestamp,
}


def open_anchor(kind: str, folder: Path, options: Mapping[str, str]) -> AnchorPort:
    """Create the adapter for an anchor.

    Raises:
        AnchorError: If nothing is installed under that name.
    """
    if kind in BUILT_IN:
        return BUILT_IN[kind](folder, options)
    for entry in entry_points(group=GROUP):
        if entry.name == kind:
            return entry.load()(folder, options)
    raise AnchorError(f"there is no anchor called {kind!r}. Use {' or '.join(BUILT_IN)}")
