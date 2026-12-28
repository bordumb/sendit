"""Answering requests over HTTP. Encryption is the job of whatever sits in front."""

from __future__ import annotations

import json
import logging
import tempfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ...application.coordinator import RefusedError
from ...application.operations import ForbiddenError, Service
from ...domain.access import Grant, Power
from ..storage.local import CorruptBlobError

_log = logging.getLogger(__name__)
_MAX_JSON = 64 * 1024 * 1024
_CHUNK = 1024 * 1024


class _Refused(Exception):
    def __init__(self, status: int, kind: str, message: str) -> None:
        self.status, self.kind, self.message = status, kind, message


def serve(
    service: Service, host: str, port: int, *, heard: Callable[[], None] = lambda: None
) -> ThreadingHTTPServer:
    """Start answering in the background and return the server."""

    class Handler(_Handler):
        pass

    Handler.service, Handler.heard = service, staticmethod(heard)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, name="api", daemon=True
    ).start()
    return server


class _Handler(BaseHTTPRequestHandler):
    service: Service
    heard: Callable[[], None]
    protocol_version = "HTTP/1.1"
    server_version = "sendit"
    sys_version = ""
    timeout = 300

    def log_message(self, format: str, *args: Any) -> None:
        """Keep request lines out of the log. They can name private things."""

    def do_GET(self) -> None:
        """Answer a health check or send a file."""
        self._answer(self._get)

    def do_POST(self) -> None:
        """Answer one operation."""
        self._answer(self._post)

    def do_PUT(self) -> None:
        """Take a file."""
        self._answer(self._put)

    def _answer(self, work: Callable[[], None]) -> None:
        self._unread = int(self.headers.get("Content-Length") or 0)
        try:
            work()
        except _Refused as exc:
            self._send(exc.status, {"error": {"kind": exc.kind, "message": exc.message}})
        except ForbiddenError as exc:
            self._send(403, {"error": {"kind": "forbidden", "message": str(exc)}})
        except (RefusedError, ValueError, FileNotFoundError, PermissionError) as exc:
            self._send(400, {"error": {"kind": "refused", "message": str(exc)}})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            _log.exception("a request failed")
            text = f"{type(exc).__name__}: {exc}"
            self._send(500, {"error": {"kind": "internal", "message": text}})

    def _who(self) -> Grant:
        self.heard()
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        who = self.service.who(token.strip()) if scheme.lower() == "bearer" else None
        if who is None:
            time.sleep(0.2)
            raise _Refused(401, "unauthorized", "the token is missing, wrong or expired")
        return who

    def _send(self, status: int, answer: Any) -> None:
        data = json.dumps(answer, allow_nan=False).encode()
        # A body nobody read would be mistaken for the next request.
        if self._unread:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> bytes:
        if self._unread > _MAX_JSON:
            raise _Refused(413, "refused", "the request is too large")
        data, self._unread = self.rfile.read(self._unread), 0
        return data

    def _get(self) -> None:
        if self.path == "/healthz":
            self._send(200, {"ok": True})
            return
        who = self._who()
        sha256 = self._blob_name()
        self.service.need(who, Power.READ, "read files")
        if not self.service.blobs.has(sha256):
            raise _Refused(404, "missing", "the store does not have this file")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "file"
            self.service.blobs.fetch(sha256, path)
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as source:
                while block := source.read(_CHUNK):
                    self.wfile.write(block)

    def _put(self) -> None:
        who = self._who()
        sha256 = self._blob_name()
        self.service.need(who, Power.RUN, "upload files")
        with tempfile.NamedTemporaryFile() as output:
            while self._unread:
                block = self.rfile.read(min(_CHUNK, self._unread))
                if not block:
                    raise _Refused(400, "refused", "the upload was cut short")
                self._unread -= len(block)
                output.write(block)
            output.flush()
            try:
                self.service.blobs.put_file(Path(output.name), expected=sha256)
            except CorruptBlobError as exc:
                raise _Refused(400, "refused", "the file does not match its hash") from exc
        self._send(200, {"stored": sha256})

    def _blob_name(self) -> str:
        prefix, _, name = self.path.rpartition("/")
        if prefix != "/v1/blobs" or len(name) != 64:
            raise _Refused(404, "missing", "there is nothing at this address")
        return name

    def _post(self) -> None:
        prefix, _, name = self.path.rpartition("/")
        if prefix != "/v1/call":
            raise _Refused(404, "missing", "there is nothing at this address")
        who = self._who()
        try:
            args = json.loads(self._body() or b"{}")
        except ValueError as exc:
            raise _Refused(400, "refused", "the request is not valid JSON") from exc
        if not isinstance(args, dict):
            raise _Refused(400, "refused", "the request must be a JSON object")
        self._send(200, {"ok": self.service.call(who, name, args)})
