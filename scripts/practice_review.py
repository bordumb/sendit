"""Run one local practice, export the named run and collect its scientific checks."""

import argparse
import json
import re
import subprocess
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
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


def attempt_path(path: Path) -> Path:
    """Keep distinct attempts under the study's exports directory."""
    root = Path.cwd() / "exports"
    if path.absolute() != path.resolve() or not path.resolve().is_relative_to(root):
        raise ValueError("use an unlinked path under exports")
    if path.resolve() == root or ".sendit" in (s.lower() for s in path.parts):
        raise ValueError("expected a new review directory")
    return path.absolute().relative_to(Path.cwd())


def practice_id(template, study, original, verifiers):
    """Use Sendit's own code, data and environment identities for opt-in rechecks."""
    from sendit.application.bundling import collect_sources
    from sendit.application.compiler import Compiler, Selection, gather_facts
    from sendit.domain.study import Mode, StudyDocument

    doc = StudyDocument.parse(study)
    lock = doc.environment.lock
    if not lock or not doc.code or any(d.sealed for d in doc.datasets):
        raise ValueError("verifier_only needs locked, bundled code and unsealed inputs")
    protected = {str(packet.local(template)), "study.toml", str(Path(lock))}
    if Path(lock).name == "uv.lock":
        project = str(Path(lock).with_name("pyproject.toml"))
        if project not in original:
            raise ValueError("pin the pyproject.toml for uv.lock")
        protected.add(project)
    if (
        not isinstance(verifiers, list)
        or not verifiers
        or any(not isinstance(p, str) or p not in original for p in verifiers)
        or len(set(verifiers)) != len(verifiers)
        or protected.intersection(verifiers)
    ):
        raise ValueError("verifier_only requires distinct pinned verifier paths")
    files = collect_sources(
        Path(doc.code.root), doc.stages[0].include or doc.code.include, doc.code.allow_data
    )
    training = {file.path for file in files}
    training.update(
        Path(p).resolve()
        for dataset in doc.datasets
        for p in (dataset.path, dataset.inputs, dataset.labels)
        if p
    )
    if training.intersection(Path(p).resolve() for p in verifiers):
        raise ValueError("verifier_only overlaps bundled training code or data")
    facts = gather_facts(doc, Path.cwd())
    (job,) = Compiler(doc, facts).jobs(Selection(mode=Mode.PRACTICE))
    return job.id


def phases(cfg, original, cpus):
    """Take independent offline commands out of the post-export validation graph."""
    groups = {k: cfg.pop(k) for k in ("precheck", "fixture") if k in cfg}
    review = packet.launch.parse(json.dumps(dict(cfg, inputs=original)).encode())
    plans = {}
    for phase, checks in groups.items():
        slots = review.workers
        if phase == "fixture" and slots > cpus:
            slots -= cpus
        plan = dict(workers=slots, timeout=review.timeout, inputs=original, checks=checks)
        packet.launch.parse(json.dumps(plan).encode())
        if any("{practice}" in arg or "{seed}" in arg for argv in checks.values() for arg in argv):
            raise ValueError("offline commands cannot reference a practice or seed placeholder")
        plans[phase] = plan
    return plans, review.workers


def practice_inputs(template, base, job_id, *, include_phases=True):
    """Rebuild the complete export binding and reject drift in Sendit's job identity."""
    status, files = base / "practice.json", base / "files.json"
    if (
        Path(packet.read_json(packet.local(files))["out"]).absolute()
        != (base / "artifacts").absolute()
    ):
        raise ValueError("unexpected artifact directory")
    pinned = packet.build(template, status, files)
    if job_id and packet.read_json(status)["job_list"][0]["id"] != job_id:
        raise ValueError("practice job ID differs from current code, data or environment")
    pinned.pop("verifier_only", None)
    for phase in ("precheck", "fixture"):
        if phase in pinned:
            pinned.pop(phase)
            if not include_phases:
                continue
            receipt = packet.local(base / phase / "review/packet.json")
            pinned["inputs"][str(receipt)] = packet.launch.digest(receipt)
    return pinned


def compare(template, base, current, verifiers, job_id, original_template):
    """Allow only predeclared verifier edits against a completed original export."""
    before = packet.read_json(packet.local(base / "source.json"))
    changed = sorted(k for k in current.keys() | before.keys() if before.get(k) != current.get(k))
    print("Changed inputs:", json.dumps(changed))
    if not verifiers:
        raise ValueError("recheck requires verifier_only in the new template")
    if original_template is None and (
        current.keys() != before.keys() or set(changed) - set(verifiers)
    ):
        raise ValueError("fresh practice required: changes outside verifier_only")
    previous = packet.local(base / "evidence/bound.json")
    original = packet.read_json(previous)
    pinned = practice_inputs(template, base, job_id, include_phases=original_template is None)
    if original_template is not None:
        # An earlier template granted no exceptions. Verify it and retain every check.
        if {"precheck", "fixture", "verifier_only"}.intersection(
            packet.read_json(packet.local(original_template))
        ):
            raise ValueError("use --original-template only for older templates")
        collect(original_template, base, verify=True)
        for field in ("checks", "needs", "outputs"):
            for name, value in original.get(field, {}).items():
                if pinned.get(field, {}).get(name) != value:
                    raise ValueError(f"preserve original {field} for {name}")
        if any(pinned["inputs"].get(k, v) != v for k, v in original["inputs"].items()):
            raise ValueError("conflicting original and current inputs")
        pinned["inputs"].update(original["inputs"])
    else:
        expected = dict(pinned, inputs=pinned["inputs"] | before)
        if original != expected:
            raise ValueError("changed practice receipts, artifacts or review configuration")
    receipt = packet.local(base / "evidence/review/packet.json")
    metadata = packet.read_json(receipt)
    digest = packet.launch.digest(previous)
    if metadata["config_sha256"] != digest or metadata["inputs"] != original["inputs"]:
        raise ValueError("practice binding differs from original packet")
    pinned["inputs"][str(previous)] = digest
    pinned["inputs"][str(receipt)] = packet.launch.digest(receipt)
    return pinned


def run_local(cli, template, original, out):
    """Export only the successful local practice started by this invocation."""
    result = capture(cli, out / "practice.json", "run", "--practice")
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
    capture(cli, out / "files.json", "files", result["run"], "--out", str(out / "artifacts"))
    return practice, time.monotonic()


def collect(
    template: Path,
    out: Path,
    *,
    cli="sendit",
    verify=False,
    recheck=None,
    explain=False,
    original_template=None,
):
    """Retain every attempt. Never refresh evidence, retry or launch a cloud job."""
    start = time.monotonic()
    out = attempt_path(out)
    base = attempt_path(recheck) if recheck is not None else out
    if recheck is not None and (out.is_relative_to(base) or base.is_relative_to(out)):
        raise ValueError("keep rechecks separate from the original practice")
    if explain and (verify or recheck is not None):
        raise ValueError("use --explain alone against the original practice")
    if original_template is not None and not (explain or recheck is not None):
        raise ValueError("use --original-template with --explain or --recheck")
    original = packet.snapshot(template)
    study = tomllib.loads(Path("study.toml").read_text())
    if (
        study["study"]["name"] != Path.cwd().name
        or len(study["stages"]) != 1
        or len(study["practice"]["seeds"]) != 1
        or not study["stages"][0].get("outputs")
    ):
        raise ValueError("expected one local practice seed, stage and declared outputs")
    cfg = packet.read_json(template)
    cfg.pop("pin")
    cpus = study["stages"][0].get("resources", {}).get("cpus", 1)
    if type(cpus) is not int or cpus < 1:
        raise ValueError("expected a positive CPU count")
    verifiers, job_id = [], None
    if "verifier_only" in cfg:
        verifiers = cfg.pop("verifier_only")
        job_id = practice_id(template, study, original, verifiers)
    plans, workers = phases(cfg, original, cpus)
    reuse = None
    if explain or recheck is not None:
        reuse = compare(template, base, original, verifiers, job_id, original_template)
        print(
            "Recheck all commands:",
            *(name for plan in plans.values() for name in plan["checks"]),
            *cfg["checks"],
        )
        if explain:
            return

    def offline(name, *, inspect=False):
        if name in plans:
            packet.check_bound(plans[name], out / name, verify=inspect)

    before = out / "source.json"
    if not verify:
        out.mkdir(mode=0o700, parents=True)
        record(before, original)
        draft = out / "preflight.json"
        record(draft, dict(cfg, inputs=original))
        offline("precheck")
        if packet.snapshot(template) != original:
            raise ValueError("source changed during precheck")
        ready = time.monotonic()
        if "fixture" in plans and not reuse and workers > cpus:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fixture = pool.submit(offline, "fixture")
                practice, exported = run_local(cli, template, original, out)
                fixture.result()
        else:
            offline("fixture")
            if packet.snapshot(template) != original:
                raise ValueError("source changed during fixture")
            if reuse:
                practice = exported = time.monotonic()
            else:
                practice, exported = run_local(cli, template, original, out)

    if packet.read_json(packet.local(before)) != original or packet.snapshot(template) != original:
        raise ValueError("unexpected source changes")
    pinned = reuse or practice_inputs(template, base, job_id)
    if any(pinned["inputs"].get(k) != value for k, value in original.items()):
        raise ValueError("source changed before validation")
    if reuse:
        for name in plans:
            path = packet.local(out / name / "review/packet.json")
            pinned["inputs"][str(path)] = packet.launch.digest(path)
    packet.check_bound(pinned, out / "evidence", verify=verify)
    for name in plans:
        offline(name, inspect=True)
    if original_template is not None:
        collect(original_template, base, verify=True)
    if job_id and practice_id(template, study, original, verifiers) != job_id:
        raise ValueError("job inputs changed during verification")
    final = practice_inputs(template, base, job_id, include_phases=original_template is None)
    if (
        packet.snapshot(template) != original
        or not final["inputs"].items() <= pinned["inputs"].items()
    ):
        raise ValueError("inputs changed during validation")
    if not verify:
        end = time.monotonic()
        record(
            out / "times.json",
            dict(
                preflight_and_practice_s=practice - start,
                precheck_end_s=ready - start,
                export_s=exported - practice,
                checks_s=end - exported,
                elapsed_s=end - start,
                practice_from=str(base),
            ),
        )
    print(f"Local evidence verified at {out}. Scientific review remains unassessed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cli", default="sendit", help="path to the trusted sendit executable")
    parser.add_argument("--recheck", type=Path, help="reuse an eligible original practice")
    parser.add_argument(
        "--original-template",
        type=Path,
        help="verify a prior unchanged template and extend its checks",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="inspect recheck eligibility without executing commands",
    )
    parser.add_argument("--verify", action="store_true", help="only inspect a previous attempt")
    try:
        collect(**vars(parser.parse_args()))
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))
