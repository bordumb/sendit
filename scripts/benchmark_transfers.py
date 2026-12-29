"""Time verified file relays over a real local Rust helper and simulated reply latency.

Run after cargo build --release --manifest-path agent/Cargo.toml. The delay is
applied from each parsed GET reply's arrival, so outstanding replies age together.
This models extra round-trip time without adding a bandwidth or loss model.
The direct S3 client uses a local HTTP file server. The shared-folder baseline
and serial PUT are also separate local comparisons.
"""

import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any

from sendit.adapters.agent.binary import agent_binary
from sendit.adapters.agent.link import PIECE, CommandLink, receive_file, send_file
from sendit.adapters.aws.signing import Keys
from sendit.adapters.storage.local import LocalBlobStore
from sendit.adapters.storage.s3 import S3BlobStore


class _DelayedLink(CommandLink):
    def __init__(self, command: tuple[str, ...], window: int, delay: float) -> None:
        self.delay = delay
        self.arrivals: dict[int, float] = {}
        super().__init__(command, epoch=1, since=0, get_window=window)

    def _receive(self, message: dict[str, Any]) -> None:
        if self.delay and "reply" in message:
            self.arrivals[message["reply"]] = time.monotonic()
        super()._receive(message)

    def _answer(self, op: str, number: int, timeout: float) -> Any:
        value = super()._answer(op, number, timeout)
        if self.delay and op == "get":
            time.sleep(max(0.0, self.arrivals.pop(number) + self.delay - time.monotonic()))
        return value


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _sample(folder: Path, sha: str, mode: str, window: int, delay_ms: int) -> None:
    source, dest = folder / "source", folder / "download"
    command = (str(agent_binary()), "connect", "--dir", str(folder))
    store: LocalBlobStore | S3BlobStore = LocalBlobStore(folder / "shared")
    if mode == "s3":
        store = S3BlobStore(
            "s3://shared", lambda: Keys("fake", "fake"), endpoint=os.environ["BENCHMARK_HTTP"]
        )
    with contextlib.closing(_DelayedLink(command, window, delay_ms / 1000)) as link:
        failure = None
        start, cpu = time.perf_counter(), time.process_time()
        try:
            if mode == "put":
                send_file(link, sha, source)
            elif mode in ("shared", "s3"):
                store.fetch(sha, dest)
            else:
                receive_file(link, sha, dest)
            elapsed = time.perf_counter() - start
            cpu_used = time.process_time() - cpu
            if _digest(folder / "blobs" / sha if mode == "put" else dest) != sha:
                raise ValueError("file mismatch")
        except (OSError, ValueError) as exc:
            failure = str(exc)
            elapsed = time.perf_counter() - start
            cpu_used = time.process_time() - cpu
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            json.dumps(
                {
                    "mode": mode,
                    "window": window,
                    "delay_ms": delay_ms,
                    "seconds": round(elapsed, 4),
                    "cpu_seconds": round(cpu_used, 4),
                    "peak_rss_mib": round(rss / (2**20 if sys.platform == "darwin" else 1024), 2),
                    "bytes": source.stat().st_size
                    if mode in ("shared", "s3")
                    else link.transfer.raw,
                    "encoded_bytes": source.stat().st_size
                    if mode in ("shared", "s3")
                    else link.transfer.encoded,
                    "binary_chunks": link.transfer.binary_chunks,
                    "compressed_chunks": link.transfer.compressed_chunks,
                    "failure": failure,
                }
            )
        )


def _run(folder: Path, mib: int, delay_ms: int, pairs: int) -> None:
    source = folder / "source"
    rng = random.Random(1)
    with source.open("wb") as output:
        for _ in range(mib):
            output.write(rng.randbytes(PIECE))
    sha = LocalBlobStore(folder / "shared").put_file(source).sha256
    binary = folder / "sendit-agent"
    shutil.copy2(agent_binary(), binary)
    os.environ["SENDIT_AGENT"] = str(binary)
    started = subprocess.check_output([binary, "start", "--dir", folder, "--lease", "1800"])
    try:
        os.link(source, folder / "blobs" / sha)
        rows = []
        modes = [("put", 1, 0), ("shared", 1, 0), ("s3", 1, 0)]
        modes.extend(("get", w, d) for d in (0, delay_ms) for w in (1, 2, 4, 8))
        for i in range(pairs):
            for mode, window, delay in modes if i % 2 == 0 else reversed(modes):
                row = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            __file__,
                            "--sample",
                            folder,
                            sha,
                            mode,
                            str(window),
                            str(delay),
                        ]
                    )
                )
                rows.append(row)
                print(json.dumps({"pair": i + 1, **row}), flush=True)
        print(
            json.dumps(
                {
                    "base_revision": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    "agent": json.loads(subprocess.check_output([binary, "version"])),
                    "binary_sha256": _digest(binary),
                    "uv_lock": _digest(Path("uv.lock")),
                    "cargo_lock": _digest(Path("agent/Cargo.lock")),
                    "link_sha256": _digest(Path("src/sendit/adapters/agent/link.py")),
                    "platform": platform.platform(),
                    "cpus": os.cpu_count(),
                    "python": platform.python_version(),
                    "seed": 1,
                    "fixture_sha256": sha,
                    "chunk_bytes": PIECE,
                    "cost_usd": 0,
                    "cache": "warm source, new connection",
                    "provider": "local",
                    "image": None,
                    "vram": None,
                    "threads": "one coordinator reader, one writer; no compute workers",
                    "resources": "coordinator process only, RSS includes interpreter and imports",
                    "failures": sum(r["failure"] is not None for r in rows),
                }
            )
        )
        for mode, window, delay in modes:
            samples = [
                r
                for r in rows
                if (r["mode"], r["window"], r["delay_ms"]) == (mode, window, delay)
                and not r["failure"]
            ]
            if samples:
                summary = {}
                for field in ("seconds", "cpu_seconds", "peak_rss_mib"):
                    numbers = [r[field] for r in samples]
                    summary[field] = [min(numbers), statistics.median(numbers), max(numbers)]
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "window": window,
                            "delay_ms": delay,
                            "min_median_max": summary,
                        }
                    )
                )
        if any(r["failure"] for r in rows):
            raise SystemExit(1)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(json.loads(started)["pid"], signal.SIGTERM)


def main() -> None:
    """Run matched pairs in alternating order, with a new coordinator per sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=238)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--delay-ms", type=int, default=50)
    parser.add_argument("--sample", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sample:
        folder, sha, mode, window, delay = args.sample
        _sample(Path(folder), sha, mode, int(window), int(delay))
    else:
        Path("agent/target").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path("agent/target")) as temporary:
            temporary = str(Path(temporary).resolve())
            handler = partial(SimpleHTTPRequestHandler, directory=temporary)
            with HTTPServer(("127.0.0.1", 0), handler) as server:
                os.environ["BENCHMARK_HTTP"] = f"http://127.0.0.1:{server.server_port}"
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    _run(Path(temporary), args.mib, args.delay_ms, args.pairs)
                finally:
                    server.shutdown()


if __name__ == "__main__":
    main()
