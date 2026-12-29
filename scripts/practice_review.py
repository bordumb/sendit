"""Run one local practice, export the named run and collect its scientific checks."""

import argparse
import json
import re
import subprocess
import time
import tomllib
from pathlib import Path

if __package__:
    from . import practice_packet as packet
else:
    import practice_packet as packet


def record(path, data):
    """Write a fresh record without clobbering prior evidence."""
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)


def capture(cli, path, *args):
    """Keep the CLI receipt and diagnostics even on failure."""
    with path.open("xb") as output, path.with_suffix(".log").open("xb") as log:
        subprocess.run([cli, *args, "--json"], stdout=output, stderr=log, check=True)
    return packet.read_json(path)


def collect(template: Path, out: Path, *, cli="sendit", verify=False):
    """Retain every attempt. Never refresh evidence, retry or launch a cloud job."""
    start = time.monotonic()
    if out.absolute() != out.resolve() or not out.resolve().is_relative_to(Path.cwd() / "exports"):
        raise ValueError("use an unlinked path under exports")
    if out.resolve() == Path.cwd() / "exports" or ".sendit" in (s.lower() for s in out.parts):
        raise ValueError("expected a new review directory")
    out = out.absolute().relative_to(Path.cwd())
    before = out / "source.json"
    status, files, export = out / "practice.json", out / "files.json", out / "artifacts"
    review = out / "evidence"
    if not verify:
        original = packet.snapshot(template)
        study = tomllib.loads(Path("study.toml").read_text())
        if (
            study["study"]["name"] != Path.cwd().name
            or len(study["stages"]) != 1
            or len(study["practice"]["seeds"]) != 1
            or not study["stages"][0].get("outputs")
        ):
            raise ValueError("expected one local practice seed, stage and declared outputs")
        out.mkdir(mode=0o700, parents=True)
        record(before, original)
        cfg = packet.read_json(template)
        cfg.pop("pin")
        draft = out / "preflight.json"
        record(draft, dict(cfg, inputs=original))
        packet.launch.load(draft)
        result = capture(cli, status, "run", "--practice")
        practice = time.monotonic()
        if (
            result["outcome"] != "done"
            or result["study"] != Path.cwd().name
            or result["target"]["backend"] != "local"
            or result["mode"] != "practice"
            or result["active"] is not False
            or not re.fullmatch(r"r[0-9]+-[a-zA-Z0-9]+", result["run"])
            or packet.snapshot(template) != original
        ):
            raise ValueError("failed or mismatched practice, or source changed")
        capture(cli, files, "files", result["run"], "--out", str(export))
        exported = time.monotonic()
    original = packet.read_json(packet.local(before))
    if (
        packet.snapshot(template) != original
        or Path(packet.read_json(packet.local(files))["out"]).absolute() != export.absolute()
    ):
        raise ValueError("unexpected source changes or artifact directory")
    packet.execute(template, status, files, review, verify=verify)
    bound = packet.read_json(review / "bound.json")["inputs"]
    if packet.snapshot(template) != original or any(bound[k] != v for k, v in original.items()):
        raise ValueError("inputs changed during validation")
    if not verify:
        record(
            out / "times.json",
            dict(
                preflight_and_practice_s=practice - start,
                export_s=exported - practice,
                checks_s=time.monotonic() - exported,
                elapsed_s=time.monotonic() - start,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cli", default="sendit", help="path to the trusted sendit executable")
    parser.add_argument("--verify", action="store_true", help="only inspect a previous attempt")
    try:
        collect(**vars(parser.parse_args()))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))
