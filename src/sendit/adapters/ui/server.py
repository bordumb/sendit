"""Thin 127.0.0.1 read-only HTTP server + SPA fallback for `sendit ui`."""

from __future__ import annotations

import errno
import json
import logging
import mimetypes
import secrets
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote, urlparse

from ...application.coordinator import RefusedError
from ...application.operations import ForbiddenError
from ..api.client import CoordinatorError, CoordinatorUnreachableError
from ..cli import catalog
from ..cli.workspace import find_workspace

_log = logging.getLogger(__name__)

ALLOWED_OPS = frozenset(
    {
        "overview",
        "list",
        "versions",
        "runs",
        "status",
        "job_detail",
        "metrics",
        "logs",
        "files",
        "report",
        "machines",
    }
)

_MAX_BODY = 1024 * 1024
_MAX_PREVIEW_BYTES = 2 * 1024 * 1024
_CHUNK = 1024 * 1024
_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)
DEFAULT_DIST = Path(__file__).parent / "dist"


class UIBackend(Protocol):
    """Read-only data source backing `sendit ui` (coordinator client or in-process service)."""

    def call(self, op: str, args: Mapping[str, Any]) -> Any:
        """Execute one whitelisted read-only operation."""
        ...

    def read_blob(self, sha256: str) -> bytes:
        """Read a blob's bytes for inline preview."""
        ...

    def fetch_blob(self, sha256: str, destination: Path) -> None:
        """Copy a blob to `destination` for streaming download."""
        ...

    def list_catalog(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Return paginated experiment catalog rows."""
        ...

    def inspect_versions(self, study: str) -> dict[str, Any]:
        """Return version lineage and runs for one experiment."""
        ...


class ClientUIBackend:
    """Connects `sendit ui` to the local coordinator and workspace catalog (read-only)."""

    def __init__(self, start: Path | None = None) -> None:
        """Bind to the workspace starting at `start` (or cwd)."""
        self._start = (start or Path.cwd()).resolve()
        self._workspace = find_workspace(self._start) or self._start

    def _client(self) -> Any:
        from ..client import Client

        return Client(self._start)

    def call(self, op: str, args: Mapping[str, Any]) -> Any:
        """Dispatch one whitelisted read-only call to the coordinator."""
        with self._client() as client:
            return client.call(op, **dict(args))

    def read_blob(self, sha256: str) -> bytes:
        """Read one blob's bytes from the coordinator's store."""
        with self._client() as client:
            return client.connection.files.read(sha256)

    def fetch_blob(self, sha256: str, destination: Path) -> None:
        """Stream one blob from the coordinator's store to `destination`."""
        with self._client() as client:
            client.connection.files.fetch(sha256, destination)

    def list_catalog(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Return paginated, filtered experiment catalog rows."""
        return _paginate_catalog(self._workspace, args)

    def inspect_versions(self, study: str) -> dict[str, Any]:
        """Return version history and runs for one study."""
        return catalog.inspect_versions(study, cwd=self._start, workspace=self._workspace)


def _is_unknown_op(exc: Exception) -> bool:
    return "does not know the request" in str(exc).lower()


def _compat_runs(backend: UIBackend, args: Mapping[str, Any]) -> Any:
    raw = backend.call("runs", args)
    if not isinstance(raw, list):
        return raw
    study_filter = str(args.get("study") or "").strip().lower()
    status_filter = str(args.get("status") or "").strip().lower()
    mode_filter = str(args.get("mode") or "").strip().lower()
    q_filter = str(args.get("q") or "").strip().lower()
    filtered = []
    for run in raw:
        state_label = "running" if run.get("active") else (run.get("outcome") or "done")
        if study_filter and str(run.get("study") or "").lower() != study_filter:
            continue
        if status_filter and state_label.lower() != status_filter:
            continue
        if mode_filter and str(run.get("mode") or "").lower() != mode_filter:
            continue
        if (
            q_filter
            and q_filter not in str(run.get("run") or "").lower()
            and q_filter not in str(run.get("study") or "").lower()
        ):
            continue
        filtered.append(run)
    limit = max(1, min(int(args.get("limit", 20)), 500))
    offset = max(0, int(args.get("offset", 0)))
    page = filtered[offset : offset + limit]
    if args.get("paged"):
        return {"runs": page, "total": len(filtered), "limit": limit, "offset": offset}
    return page


def _compat_overview(backend: UIBackend, args: Mapping[str, Any]) -> dict[str, Any]:
    import time as _time

    runs = _compat_runs(backend, {"limit": 50})
    active_runs = [r for r in runs if r.get("active")]
    all_jobs: list[dict[str, Any]] = []
    machines: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    running_jobs = waiting_jobs = failed_jobs = done_jobs = active_gpus = 0
    burn_rate = 0.0
    gpu_utils: list[float] = []
    for summary in runs[:15]:
        try:
            detail = backend.call("status", {"run": summary["run"]})
        except Exception:
            continue
        for m in detail.get("machines") or ():
            if m.get("status") in ("requested", "ready"):
                burn_rate += float(m.get("hourly_usd") or 0.0)
                active_gpus += int(m.get("gpus") or 0)
                live_m = m.get("live") or {}
                if isinstance(live_m.get("gpu_percent"), int | float):
                    gpu_utils.append(float(live_m["gpu_percent"]))
                machines.append({"run": detail["run"], "study": detail["study"], **m})
        for job in detail.get("job_list") or ():
            st = job.get("status")
            if st == "running":
                running_jobs += 1
            elif st == "waiting":
                waiting_jobs += 1
            elif st == "failed":
                failed_jobs += 1
                alerts.append(
                    {
                        "run": detail["run"],
                        "study": detail["study"],
                        "job": job["key"],
                        "stage": job["stage"],
                        "status": st,
                        "kind": "failed",
                        "message": str((job.get("failure") or {}).get("message") or "failed")[:120],
                    }
                )
            elif st == "done":
                done_jobs += 1
            all_jobs.append(
                {
                    "run": detail["run"],
                    "study": detail["study"],
                    "mode": detail["mode"],
                    "run_active": detail["active"],
                    "scores_hidden": detail.get("scores_hidden", False),
                    "has_alert": st == "failed",
                    "alert_kinds": ["failed"] if st == "failed" else [],
                    **job,
                }
            )
    limit = max(1, min(int(args.get("limit", 50)), 200))
    offset = max(0, int(args.get("offset", 0)))
    return {
        "now": _time.time(),
        "kpis": {
            "active_runs": len(active_runs),
            "total_runs": len(runs),
            "running_jobs": running_jobs,
            "waiting_jobs": waiting_jobs,
            "failed_jobs": failed_jobs,
            "done_jobs": done_jobs,
            "burn_rate_usd_hr": round(burn_rate, 4),
            "active_gpus": active_gpus,
            "avg_gpu_percent": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
            "alerts_count": len(alerts),
        },
        "active_runs": active_runs,
        "recent_runs": runs[:10],
        "machines": machines,
        "alerts": alerts[:100],
        "jobs": {
            "total": len(all_jobs),
            "limit": limit,
            "offset": offset,
            "items": all_jobs[offset : offset + limit],
        },
    }


def _compat_job_detail(backend: UIBackend, args: Mapping[str, Any]) -> dict[str, Any]:
    run_id = str(args.get("run") or "")
    job_key = str(args.get("job") or "")
    detail = backend.call("status", {"run": run_id})
    matched = next(
        (j for j in detail.get("job_list") or () if job_key in (j.get("key"), j.get("id"))),
        None,
    )
    if matched is None:
        raise RefusedError(f"there is no job {job_key!r}")
    metrics = backend.call("metrics", {"run": run_id, "job": matched["key"], "full": True})
    hidden = bool(detail.get("scores_hidden"))
    files: list[dict[str, Any]] = []
    if not hidden:
        try:
            files = backend.call("files", {"run": run_id, "job": matched["key"]}).get("files", [])
        except Exception:
            files = []
    return {
        "run": detail,
        "job": {
            **matched,
            "task": matched.get("stage", ""),
            "kind": "work",
            "timeout": None,
            "params": {},
            "axes": {},
            "datasets": [],
            "checkpoints": [],
            "has_metrics_log": False,
            "events": (matched.get("live") or {}).get("events", []),
        },
        "parents": [],
        "children": [],
        "node": None,
        "specs": detail.get("metrics") or {},
        "series": metrics.get("series", []),
        "files": files,
        "files_hidden": hidden,
    }


def _compat_machines(backend: UIBackend, args: Mapping[str, Any]) -> dict[str, Any]:
    import time as _time

    now = _time.time()
    runs = _compat_runs(backend, {"limit": 50})
    items: list[dict[str, Any]] = []
    active_count = active_gpus = 0
    total_spent = burn_rate = startup_waste = 0.0
    for summary in runs[:25]:
        try:
            detail = backend.call("status", {"run": summary["run"]})
        except Exception:
            continue
        for m in detail.get("machines") or ():
            end = now if m.get("released_at") is None else float(m["released_at"])
            dur = max(0.0, end - float(m.get("requested_at") or now))
            rate = float(m.get("hourly_usd") or 0.0)
            spent = 0.0 if m.get("no_stock") else dur / 3600.0 * rate
            startup_s = float(m.get("boot_seconds") or 0.0) + float(m.get("prepare_seconds") or 0.0)
            startup_usd = 0.0 if m.get("no_stock") else startup_s / 3600.0 * rate
            total_spent += spent
            startup_waste += startup_usd
            is_active = m.get("status") in ("requested", "ready")
            if is_active:
                active_count += 1
                burn_rate += rate
                active_gpus += int(m.get("gpus") or 0)
            if args.get("active_only") and not is_active:
                continue
            if args.get("no_stock") and not m.get("no_stock"):
                continue
            items.append(
                {
                    "run": detail["run"],
                    "study": detail["study"],
                    "duration_seconds": round(dur, 1),
                    "spent_usd": round(spent, 4),
                    "startup_usd": round(startup_usd, 4),
                    **m,
                }
            )
    return {
        "summary": {
            "active_count": active_count,
            "total_count": len(items),
            "total_spent_usd": round(total_spent, 4),
            "burn_rate_usd_hr": round(burn_rate, 4),
            "startup_waste_usd": round(startup_waste, 4),
            "active_gpus": active_gpus,
            "avg_gpu_percent": None,
        },
        "total": len(items),
        "limit": int(args.get("limit", 100)),
        "offset": int(args.get("offset", 0)),
        "items": items,
    }


def _compat_logs(backend: UIBackend, args: Mapping[str, Any]) -> Any:
    res = backend.call("logs", args)
    if (args.get("tail") is not None or args.get("offset") is not None) and "log_lines" not in res:
        flat: list[dict[str, Any]] = []
        for item in res.get("lines") or ():
            for line_text in str(item.get("text") or "").splitlines():
                flat.append(
                    {
                        "job": item.get("job", ""),
                        "attempt": item.get("attempt", 1),
                        "text": line_text,
                    }
                )
        total = len(flat)
        tail = max(1, min(int(args.get("tail") or 500), 5000))
        offset = args.get("offset")
        start = max(0, min(int(offset), total)) if offset is not None else max(0, total - tail)
        end = min(total, start + tail) if offset is not None else total
        res["total_lines"] = total
        res["start_line"] = start
        res["end_line"] = end
        res["has_older"] = start > 0
        res["has_newer"] = end < total
        res["truncated_bytes"] = False
        res["log_lines"] = [
            {"line": idx, **row} for idx, row in enumerate(flat[start:end], start=start + 1)
        ]
    return res


def _dispatch_backend_op(backend: UIBackend, op: str, args: Mapping[str, Any]) -> Any:
    """Dispatch a read-only op with graceful fallback for older running coordinator daemons."""
    if op == "runs":
        return _compat_runs(backend, args)
    if op == "logs":
        return _compat_logs(backend, args)
    try:
        return backend.call(op, args)
    except (RefusedError, CoordinatorError) as exc:
        if not _is_unknown_op(exc):
            raise
        if op == "overview":
            return _compat_overview(backend, args)
        if op == "job_detail":
            return _compat_job_detail(backend, args)
        if op == "machines":
            return _compat_machines(backend, args)
        raise


def _paginate_catalog(workspace: Path, args: Mapping[str, Any]) -> dict[str, Any]:
    rows = catalog.collect_catalog(workspace)
    all_tags = sorted({tag for row in rows for tag in (row.get("tags") or ())})
    tag_filter = (args.get("tag") or "").strip().lower()
    status_filter = (args.get("status") or "").strip().lower()
    q_filter = (args.get("q") or "").strip().lower()
    filtered = []
    for row in rows:
        if tag_filter and tag_filter not in [t.lower() for t in (row.get("tags") or ())]:
            continue
        if status_filter and str(row.get("status") or "").lower() != status_filter:
            continue
        if q_filter and not (
            q_filter in str(row.get("study") or "").lower()
            or q_filter in str(row.get("name") or "").lower()
            or any(q_filter in t.lower() for t in (row.get("tags") or ()))
        ):
            continue
        filtered.append(row)
    limit = max(1, min(int(args.get("limit", 50)), 200))
    offset = max(0, int(args.get("offset", 0)))
    return {
        "items": filtered[offset : offset + limit],
        "total": len(filtered),
        "limit": limit,
        "offset": offset,
        "all_tags": all_tags,
    }


@dataclass
class UIServer:
    """Running localhost dashboard HTTP server."""

    httpd: ThreadingHTTPServer
    host: str
    port: int
    bootstrap_code: str
    session_token: str
    _thread: threading.Thread

    @property
    def base_url(self) -> str:
        """Plain localhost base URL."""
        return f"http://{self.host}:{self.port}"

    @property
    def auth_url(self) -> str:
        """One-time login URL that sets the HttpOnly session cookie and redirects to `/`."""
        return f"{self.base_url}/auth?code={self.bootstrap_code}"

    def close(self) -> None:
        """Stop only this UI server without touching any coordinator or active run."""
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)


class _UIError(Exception):
    def __init__(self, status: int, kind: str, message: str) -> None:
        self.status, self.kind, self.message = status, kind, message


def _safe_next(raw: str | None) -> str:
    if not raw or not raw.startswith("/") or raw.startswith("//"):
        return "/"
    return raw


def _missing_dist_html() -> bytes:
    body = (
        "<!doctype html><html><head><meta charset='utf-8'><title>sendit ui</title></head>"
        "<body style='font-family:system-ui,sans-serif;padding:2rem;max-width:40rem'>"
        "<h1>Dashboard bundle not built</h1>"
        "<p>Run <code>sh scripts/build_ui.sh</code> to compile <code>frontend/</code> "
        "into <code>src/sendit/adapters/ui/dist/</code>, then reload.</p>"
        "</body></html>"
    )
    return body.encode("utf-8")


class _UIHandler(BaseHTTPRequestHandler):
    backend: UIBackend
    dist_dir: Path
    session_token: str
    auth_lock: threading.Lock
    bootstrap_state: dict[str, str | None]
    allowed_origins: frozenset[str]

    protocol_version = "HTTP/1.1"
    server_version = "sendit-ui"
    sys_version = ""
    timeout = 60

    def log_message(self, format: str, *args: Any) -> None:
        """Keep request URLs and query parameters out of stderr logs."""

    def do_GET(self) -> None:
        """Serve auth bootstrap, read-only files/logs, static assets, or SPA index.html."""
        self._run(self._get)

    def do_POST(self) -> None:
        """Execute one whitelisted read-only operation."""
        self._run(self._post)

    def _run(self, fn: Callable[[], None]) -> None:
        self._unread = int(self.headers.get("Content-Length") or 0)
        try:
            fn()
        except _UIError as exc:
            self._send_json(exc.status, {"error": {"kind": exc.kind, "message": exc.message}})
        except ForbiddenError as exc:
            self._send_json(403, {"error": {"kind": "forbidden", "message": str(exc)}})
        except CoordinatorUnreachableError as exc:
            self._send_json(503, {"error": {"kind": "unreachable", "message": str(exc)}})
        except (RefusedError, CoordinatorError, ValueError, FileNotFoundError) as exc:
            self._send_json(400, {"error": {"kind": "refused", "message": str(exc)}})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            _log.exception("UI request failed")
            self._send_json(
                500, {"error": {"kind": "internal", "message": f"{type(exc).__name__}: {exc}"}}
            )

    def _security_headers(self) -> None:
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        if self._unread:
            self.close_connection = True
        self.send_response(status)
        self._security_headers()
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _require_cookie(self) -> None:
        raw = self.headers.get("Cookie", "")
        cookie = SimpleCookie()
        cookie.load(raw)
        morsel = cookie.get("sendit_ui")
        if morsel is None or not secrets.compare_digest(morsel.value, self.session_token):
            raise _UIError(401, "unauthorized", "open the one-time /auth link printed by `sendit ui`")

    def _check_csrf(self) -> None:
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.allowed_origins:
            raise _UIError(403, "forbidden", f"cross-origin request refused ({origin})")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        if fetch_site is not None and fetch_site not in ("same-origin", "none"):
            raise _UIError(403, "forbidden", f"cross-site request refused ({fetch_site})")

    def _handle_auth(self, query: dict[str, list[str]]) -> None:
        code = (query.get("code") or [""])[0]
        next_path = _safe_next((query.get("next") or ["/"])[0])
        with self.auth_lock:
            expected = self.bootstrap_state.get("code")
            if not expected or not code or not secrets.compare_digest(code, expected):
                raise _UIError(403, "forbidden", "invalid or already-used login code")
            self.bootstrap_state["code"] = None
        self.send_response(303)
        self._security_headers()
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Set-Cookie",
            f"sendit_ui={self.session_token}; Path=/; HttpOnly; SameSite=Strict",
        )
        self.send_header("Location", next_path)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _handle_file(self, path: str, query: dict[str, list[str]]) -> None:
        self._require_cookie()
        parts = [unquote(p) for p in path.removeprefix("/ui/file/").split("/") if p]
        if len(parts) != 2 or len(parts[1]) != 64:
            raise _UIError(404, "missing", "expected /ui/file/<run_id>/<sha256>")
        run_id, sha256 = parts
        try:
            listing = self.backend.call("files", {"run": run_id})
        except (RefusedError, CoordinatorError) as exc:
            text = str(exc)
            if "hidden" in text.lower():
                raise _UIError(403, "hidden", text) from exc
            raise
        matched = next(
            (item for item in listing.get("files", ()) if item.get("sha256") == sha256),
            None,
        )
        if matched is None:
            raise _UIError(404, "missing", "file is not part of this run")
        if not matched.get("stored"):
            raise _UIError(404, "missing", "file is no longer in the store")
        preview = (query.get("preview") or ["0"])[0] in ("1", "true", "yes")
        if preview:
            size = int(matched.get("size") or 0)
            if size > _MAX_PREVIEW_BYTES:
                raise _UIError(
                    413,
                    "too_large",
                    f"file is {size} bytes (> 2 MiB preview limit); use Download instead",
                )
            raw = self.backend.read_blob(sha256)
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _UIError(
                    415, "binary", "binary file cannot be previewed inline; use Download"
                ) from exc
            self._send_json(
                200,
                {
                    "path": matched["path"],
                    "size": size,
                    "sha256": sha256,
                    "content": text,
                },
            )
            return
        filename = PurePosixPath(str(matched["path"])).name or sha256[:12]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "blob"
            self.backend.fetch_blob(sha256, dest)
            size = dest.stat().st_size
            self.send_response(200)
            self._security_headers()
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with dest.open("rb") as handle:
                while chunk := handle.read(_CHUNK):
                    self.wfile.write(chunk)

    def _handle_log_download(self, path: str) -> None:
        self._require_cookie()
        parts = [unquote(p) for p in path.removeprefix("/ui/log/").split("/") if p]
        if len(parts) != 2:
            raise _UIError(404, "missing", "expected /ui/log/<run_id>/<job_key>")
        run_id, job_key = parts
        found = self.backend.call("logs", {"run": run_id, "job": job_key})
        text = "".join(item.get("text", "") for item in found.get("lines", ()))
        safe_name = PurePosixPath(job_key).name or "job"
        self._send_bytes(
            200,
            text.encode("utf-8"),
            "text/plain; charset=utf-8",
            extra_headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="{safe_name}.log"',
            },
        )

    def _serve_spa(self, raw_path: str) -> None:
        dist = self.dist_dir.resolve()
        if not (dist / "index.html").is_file():
            self._send_bytes(503, _missing_dist_html(), "text/html; charset=utf-8")
            return
        rel = raw_path.lstrip("/")
        if rel:
            candidate = (dist / rel).resolve()
            if (
                dist in candidate.parents
                and candidate.is_file()
                and not candidate.name.startswith(".")
            ):
                ctype = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
                cache = "public, max-age=31536000, immutable" if rel.startswith("assets/") else "no-cache"
                self._send_bytes(
                    200, candidate.read_bytes(), ctype, extra_headers={"Cache-Control": cache}
                )
                return
        index_bytes = (dist / "index.html").read_bytes()
        self._send_bytes(
            200,
            index_bytes,
            "text/html; charset=utf-8",
            extra_headers={"Cache-Control": "no-cache"},
        )

    def _get(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path or "/"
        query = parse_qs(parsed.query)
        if path == "/healthz":
            self._send_json(200, {"ok": True, "read_only": True})
            return
        if path == "/auth":
            self._handle_auth(query)
            return
        if path.startswith("/ui/file/"):
            self._handle_file(path, query)
            return
        if path.startswith("/ui/log/"):
            self._handle_log_download(path)
            return
        if path.startswith("/ui/"):
            raise _UIError(404, "missing", "unknown UI API route")
        self._serve_spa(path)

    def _post(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/ui/op":
            raise _UIError(404, "missing", "unknown endpoint")
        self._require_cookie()
        self._check_csrf()
        if self._unread > _MAX_BODY:
            raise _UIError(413, "too_large", "request body exceeds 1 MiB")
        raw = self.rfile.read(self._unread)
        self._unread = 0
        try:
            body = json.loads(raw or b"{}")
        except ValueError as exc:
            raise _UIError(400, "bad_json", f"invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise _UIError(400, "bad_json", "expected a JSON object")
        op = str(body.get("op") or "").strip()
        if op not in ALLOWED_OPS:
            raise _UIError(
                403,
                "forbidden",
                f"operation {op!r} is not allowed in the read-only dashboard",
            )
        raw_args = body.get("args") or {}
        if not isinstance(raw_args, dict):
            raise _UIError(400, "bad_args", "args must be a JSON object")
        # Hard-enforce confirm anti-peeking: never allow peek=True from the browser.
        args = dict(raw_args)
        args.pop("peek", None)
        if op == "list":
            result = self.backend.list_catalog(args)
        elif op == "versions":
            study = str(args.get("study") or "").strip()
            if not study:
                raise _UIError(400, "bad_args", "versions requires 'study'")
            result = self.backend.inspect_versions(study)
        else:
            result = _dispatch_backend_op(self.backend, op, args)
        self._send_json(200, {"ok": True, "value": result})


def start_ui_server(
    backend: UIBackend,
    *,
    port: int = 8484,
    strict_port: bool = False,
    dist_dir: Path | None = None,
) -> UIServer:
    """Bind a strictly read-only localhost UI server on `127.0.0.1` and start serving."""
    host = "127.0.0.1"
    bootstrap_code = secrets.token_urlsafe(24)
    session_token = secrets.token_urlsafe(32)
    dist = dist_dir or DEFAULT_DIST

    httpd: ThreadingHTTPServer | None = None
    chosen_port = port
    attempts = [port] if strict_port else list(range(port, port + 32))
    last_err: OSError | None = None
    for candidate in attempts:
        try:
            class Handler(_UIHandler):
                pass

            Handler.backend = backend
            Handler.dist_dir = dist
            Handler.session_token = session_token
            Handler.auth_lock = threading.Lock()
            Handler.bootstrap_state = {"code": bootstrap_code}
            Handler.allowed_origins = frozenset(
                {f"http://127.0.0.1:{candidate}", f"http://localhost:{candidate}"}
            )
            httpd = ThreadingHTTPServer((host, candidate), Handler)
            chosen_port = httpd.server_address[1]
            Handler.allowed_origins = frozenset(
                {f"http://127.0.0.1:{chosen_port}", f"http://localhost:{chosen_port}"}
            )
            break
        except OSError as exc:
            last_err = exc
            if exc.errno != errno.EADDRINUSE or strict_port:
                raise
    if httpd is None:
        assert last_err is not None
        raise last_err
    httpd.daemon_threads = True
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.01},
        name="sendit-ui",
        daemon=True,
    )
    thread.start()
    return UIServer(
        httpd=httpd,
        host=host,
        port=chosen_port,
        bootstrap_code=bootstrap_code,
        session_token=session_token,
        _thread=thread,
    )
