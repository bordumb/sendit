"""Run independent trusted local checks from a JSON or TOML file (POSIX)."""

import argparse
import asyncio
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import tomllib
from contextlib import suppress
from pathlib import Path


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    """Prevent JSON duplicate keys from silently dropping a check."""
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate config key")
    return data


def parse_config(raw: bytes, suffix: str) -> tuple[int, int, dict[str, list[str]]]:
    """Validate the entire batch before creating output or starting processes."""
    if suffix == ".json":
        data = json.loads(raw, object_pairs_hook=unique_keys)
    elif suffix == ".toml":
        data = tomllib.loads(raw.decode())
    else:
        raise ValueError("expected a .json or .toml file")
    if not isinstance(data, dict) or data.keys() - {"workers", "timeout", "checks"}:
        raise ValueError("expected only workers, timeout and checks")
    workers = data.get("workers", 2)
    timeout = data.get("timeout", 300)
    checks = data.get("checks")
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer from 1 to 8")
    if type(timeout) is not int or not 1 <= timeout <= 86400:
        raise ValueError("timeout must be an integer from 1 to 86400 seconds")
    if not isinstance(checks, dict) or not checks:
        raise ValueError("provide at least one named check")
    names = set()
    for name, argv in checks.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", name) or name.lower() in names:
            raise ValueError(f"invalid or conflicting check name {name!r}")
        names.add(name.lower())
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(x, str) and "\0" not in x for x in argv)
            or not argv[0].strip()
        ):
            raise ValueError(f"{name} requires an argv array with an executable")
    return workers, timeout, checks


async def run_one(argv: list[str], log: Path, timeout: int, origin: float) -> dict:
    """Capture both streams directly to disk and kill the group on timeout or cancellation."""
    start = time.monotonic()
    with log.open("xb") as stream:
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            stream.write(f"Failed to start: {exc}\n".encode(errors="replace"))
            status, code = "launch_failed", None
        else:
            try:
                code = await asyncio.wait_for(proc.wait(), timeout)
                status = "passed" if code == 0 else "failed"
            except TimeoutError:
                status, code = "timed_out", None
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
    return dict(
        status=status,
        exit_code=code,
        log=log.name,
        start_s=start - origin,
        elapsed_s=time.monotonic() - start,
    )


async def run(config: Path, out: Path) -> bool:
    """Run all independent checks, preserving failed attempts in a fresh directory."""
    raw = config.read_bytes()
    workers, timeout, checks = parse_config(raw, config.suffix)
    out.mkdir(mode=0o700, parents=True)
    slots = asyncio.Semaphore(workers)
    start = time.monotonic()

    async def check(name: str) -> dict:
        async with slots:
            return await run_one(checks[name], out / f"{name}.log", timeout, start)

    results = await asyncio.gather(*(check(name) for name in checks))
    passed = all(result["status"] == "passed" for result in results)
    summary = dict(
        status="passed" if passed else "failed",
        config_sha256=hashlib.sha256(raw).hexdigest(),
        workers=workers,
        timeout=timeout,
        elapsed_s=time.monotonic() - start,
        checks=dict(zip(checks, results, strict=True)),
    )
    path = out / "summary.json"
    with path.open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)
    print(summary["status"], path)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        raise SystemExit(0 if asyncio.run(run(args.config, args.out)) else 1)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
