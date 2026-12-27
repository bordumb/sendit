"""A pretend S3 bucket that checks signatures, checksums, link expiry and create-only writes."""

from __future__ import annotations

import base64
import hashlib
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

from sendit.adapters.aws.signing import UNSIGNED, Keys, _canonical, _canonical_query, _signature

KEYS = Keys("AKIDEXAMPLE", "wJalrXUtnFEMI")


class FakeS3:
    def __init__(self, *, checksums=True) -> None:
        self.objects: dict[str, tuple[bytes, str | None]] = {}
        self.calls: list[tuple[str, str]] = []
        self.fail_next: list[int] = []
        self.offline = False
        self.checksums = checksums
        self.now = lambda: datetime.now(UTC)
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with fake.lock:
                    status, data, extra = fake.answer(self, body)
                self.send_response(status)
                for name, value in extra.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_PUT = do_HEAD = do_DELETE = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()

    def allowed(self, request, body) -> str:
        parts = urlsplit(request.path)
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        query = dict(pairs)
        if "X-Amz-Signature" in query:
            pairs = [(k, v) for k, v in pairs if k != "X-Amz-Signature"]
            names, stamp = query["X-Amz-SignedHeaders"], query["X-Amz-Date"]
            given, payload = query["X-Amz-Signature"], UNSIGNED
            made = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            if self.now() > made + timedelta(seconds=int(query["X-Amz-Expires"])):
                return "AccessDenied"
            scope = query["X-Amz-Credential"]
        else:
            words = request.headers.get("Authorization", "")
            if not words:
                return "AccessDenied"
            fields = dict(w.strip().split("=", 1) for w in words.split(" ", 1)[1].split(","))
            names, given, scope = (
                fields["SignedHeaders"], fields["Signature"], fields["Credential"],
            )  # fmt: skip
            stamp = request.headers["x-amz-date"]
            payload = request.headers["x-amz-content-sha256"]
            if payload != hashlib.sha256(body).hexdigest():
                return "XAmzContentSHA256Mismatch"
        headers = {name: request.headers.get(name) or "" for name in names.split(";")}
        query_text = _canonical_query(pairs)
        canonical, _ = _canonical(request.command, parts.path, query_text, headers, payload)
        region = scope.split("/")[2]
        _, right = _signature(KEYS, (stamp[:8], region, "s3"), stamp, canonical)
        return "" if right == given else "SignatureDoesNotMatch"

    def answer(self, request, body):
        parts = urlsplit(request.path)
        name = unquote(parts.path).lstrip("/")
        self.calls.append((request.command, name))
        if self.offline:
            return error(503, "SlowDown")
        if self.fail_next:
            return error(self.fail_next.pop(0), "InternalError")
        if problem := self.allowed(request, body):
            return error(403, problem)
        query = dict(parse_qsl(parts.query))
        if query.get("list-type") == "2":
            return self.listing(name.rstrip("/"), query)
        if request.command == "PUT":
            if request.headers.get("If-None-Match") == "*" and name in self.objects:
                return error(412, "PreconditionFailed")
            checksum = request.headers.get("x-amz-checksum-sha256")
            if checksum and checksum != base64.b64encode(hashlib.sha256(body).digest()).decode():
                return error(400, "BadDigest")
            self.objects[name] = (body, checksum if self.checksums else None)
            return 200, b"", {}
        if request.command == "DELETE":
            self.objects.pop(name, None)
            return 204, b"", {}
        if name not in self.objects:
            return error(404, "NoSuchKey")
        data, checksum = self.objects[name]
        extra = {}
        if checksum and request.headers.get("x-amz-checksum-mode") == "ENABLED":
            extra["x-amz-checksum-sha256"] = checksum
        return 200, data, extra

    def listing(self, bucket, query):
        prefix = f"{bucket}/{query['prefix']}"
        names = sorted(n for n in self.objects if n.startswith(prefix))
        start = int(query.get("continuation-token", 0))
        page = names[start : start + 3]
        keys = "".join(
            f"<Contents><Key>{n.removeprefix(bucket + '/')}</Key></Contents>" for n in page
        )
        more = start + 3 < len(names)
        token = f"<NextContinuationToken>{start + 3}</NextContinuationToken>" if more else ""
        space = "http://s3.amazonaws.com/doc/2006-03-01/"
        text = f'<ListBucketResult xmlns="{space}">{keys}{token}</ListBucketResult>'
        return 200, text.encode(), {}


def error(status, code):
    return status, f"<Error><Code>{code}</Code></Error>".encode(), {}
