"""Collect trusted local checks for review. Never grant launch clearance."""

import argparse
import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

if __package__:
    from . import run_checks
else:
    import run_checks


@dataclass
class Plan:
    """Validated local commands and their immutable evidence bindings."""

    workers: int
    timeout: int
    checks: dict[str, list[str]]
    needs: dict[str, list[str]]
    outputs: dict[str, list[str]]
    inputs: dict[str, str]
    config_sha256: str


def load(config: Path) -> Plan:
    """Check all names, dependencies and output ownership before any command starts."""
    return parse(config.read_bytes())


def parse(raw: bytes) -> Plan:
    """Validate an in-memory manifest, including during read-only practice inspection."""
    data = json.loads(raw, object_pairs_hook=run_checks.unique_keys)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    inputs = data.pop("inputs", None)
    needs = data.pop("needs", {})
    outputs = data.pop("outputs", {})
    workers, timeout, checks = run_checks.parse_config(json.dumps(data).encode(), ".json")
    # Catch accidental CLI reuse, including through env or uv. Commands still require review.
    for argv in checks.values():
        if any(Path(arg).name in {"sendit", "runpodctl"} for arg in argv):
            raise ValueError("keep Sendit and provider commands outside local validation")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("pin at least one input by SHA-256")
    for mapping in (needs, outputs):
        if not isinstance(mapping, dict) or mapping.keys() - checks.keys():
            raise ValueError("expected known check names in needs and outputs")
        for names in mapping.values():
            if (
                not isinstance(names, list)
                or not all(isinstance(n, str) and n for n in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("expected distinct names in needs and outputs")
    graph = {name: needs.get(name, []) for name in checks}
    if any(dep not in checks for parents in graph.values() for dep in parents):
        raise ValueError("unknown prerequisite")
    ordered = {name: checks[name] for name in TopologicalSorter(graph).static_order()}
    reserved = {Path(f"{name.lower()}.log") for name in checks} | {Path("packet.json")}
    for files in outputs.values():
        for filename in files:
            path = Path(filename.lower())
            if (
                path.is_absolute()
                or ".." in path.parts
                or not path.parts
                or "\0" in filename
                or path in reserved
                or reserved.intersection(path.parents)
                or any(path in other.parents for other in reserved)
            ):
                raise ValueError(f"invalid or conflicting output {filename!r}")
            reserved.add(path)
    return Plan(workers, timeout, ordered, graph, outputs, inputs, hashlib.sha256(raw).hexdigest())


def digest(path: Path) -> str:
    """Hash one regular file without loading an entire archive into memory."""
    if not path.is_file():
        raise ValueError(f"missing file {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def products(plan: Plan, out: Path, name: str) -> dict[str, str]:
    """Bind the log and each promised product to its producer."""
    result = {}
    for filename in [f"{name}.log", *plan.outputs.get(name, [])]:
        path = out / filename
        if path.resolve() != path:
            raise ValueError(f"unexpected output link {path}")
        result[filename] = digest(path)
    return result


def validate(config: Path, plan: Plan, out: Path, checks: dict) -> None:
    """Reject stale inputs, edited commands and altered evidence."""
    if digest(config) != plan.config_sha256:
        raise ValueError("configuration changed")
    for filename, expected in plan.inputs.items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"input digest mismatch: {filename}")
    for name, row in checks.items():
        if row["status"] == "passed" and products(plan, out, name) != row["sha256"]:
            raise ValueError(f"changed evidence for {name}")


def verify(config: Path, plan: Plan, out: Path) -> None:
    """Recheck a completed local packet without executing commands."""
    packet = json.loads(
        (out / "packet.json").read_bytes(), object_pairs_hook=run_checks.unique_keys
    )
    checks = packet["checks"]
    if (
        packet["status"] != "passed"
        or packet["review"] != "unassessed"
        or packet["config_sha256"] != plan.config_sha256
        or packet["inputs"] != plan.inputs
        or checks.keys() != plan.checks.keys()
        or any(
            row["status"] != "passed"
            or row["exit_code"] != 0
            or row["log"] != f"{name}.log"
            or row["needs"] != plan.needs[name]
            for name, row in checks.items()
        )
    ):
        raise ValueError("incomplete or mismatched local packet")
    validate(config, plan, out, checks)


async def run(config: Path, plan: Plan, out: Path) -> bool:
    """Release each dependent as soon as all its prerequisites succeed."""
    start = time.monotonic()
    validate(config, plan, out, {})
    out.mkdir(mode=0o700, parents=True)
    slots = asyncio.Semaphore(plan.workers)
    tasks = {}
    results = {}

    async def check(name: str) -> dict:
        parents = plan.needs[name]
        for parent in parents:
            if (await tasks[parent])["status"] != "passed":
                return dict(status="blocked", prerequisite=parent)
        async with slots:
            row = {}
            try:
                validate(config, plan, out, results)
                for filename in plan.outputs.get(name, []):
                    path = out / filename
                    if path.exists() or path.resolve() != path:
                        raise ValueError(f"output already present or linked: {path}")
                argv = [arg.replace("{out}", str(out)) for arg in plan.checks[name]]
                row = await run_checks.run_one(argv, out / f"{name}.log", plan.timeout, start)
                if row["status"] == "passed":
                    row["sha256"] = products(plan, out, name)
            except (OSError, ValueError) as exc:
                row.update(status="invalid", error=str(exc))
            results[name] = row
            return row

    for name in plan.checks:
        tasks[name] = asyncio.create_task(check(name))
    await asyncio.gather(*tasks.values())
    checks = {name: dict(needs=plan.needs[name], **task.result()) for name, task in tasks.items()}
    passed = all(row["status"] == "passed" for row in checks.values())
    packet: dict = dict(
        review="unassessed",
        config=str(config),
        config_sha256=plan.config_sha256,
        inputs=plan.inputs,
        workers=plan.workers,
        timeout=plan.timeout,
        checks=checks,
    )
    try:
        validate(config, plan, out, checks)
    except (OSError, ValueError) as exc:
        passed = False
        packet["error"] = str(exc)
    packet.update(status="passed" if passed else "failed", elapsed_s=time.monotonic() - start)
    with (out / "packet.json").open("x") as stream:
        print(json.dumps(packet, indent=2), file=stream)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="only recheck an existing packet")
    args = parser.parse_args()
    try:
        folder = args.out.resolve()
        if ".sendit" in (p.lower() for p in folder.parts) or args.out.is_symlink():
            raise ValueError("unsafe output directory")
        manifest = load(args.config)
        if args.verify:
            verify(args.config, manifest, folder)
            success = True
        else:
            success = asyncio.run(run(args.config, manifest, folder))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print("local checks", "passed" if success else "failed", folder / "packet.json")
    raise SystemExit(0 if success else 1)
