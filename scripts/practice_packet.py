"""Pin a fresh single-job practice against its study, then run local review checks."""

import argparse
import asyncio
import json
import tomllib
from pathlib import Path

if __package__:
    from . import prepare_launch as launch
else:
    import prepare_launch as launch


def read_json(path: Path) -> dict:
    """Refuse ambiguous documents."""
    obj = json.loads(path.read_bytes(), object_pairs_hook=launch.run_checks.unique_keys)
    if not isinstance(obj, dict):
        raise ValueError(f"expected an object in {path}")
    return obj


def local(path: Path) -> Path:
    """Accept regular files inside the study without indirection."""
    path = path.absolute()
    if (
        ".sendit" in [p.lower() for p in path.parts]
        or not path.is_relative_to(Path.cwd())
        or path != path.resolve()
        or not path.is_file()
    ):
        raise ValueError(f"missing, linked or external study input {path}")
    return path.relative_to(Path.cwd())


def snapshot(template: Path) -> dict[str, str]:
    """Bind scientific inputs before local work begins."""
    template = local(template)
    cfg = read_json(template)
    study = local(Path("study.toml"))
    document = tomllib.loads(study.read_text())
    deps = cfg.pop("pin")
    if not isinstance(deps, list) or not deps or not all(isinstance(d, str) and d for d in deps):
        raise ValueError("list every additional input or study-relative file pattern in pin")
    if "inputs" in cfg:
        raise ValueError("do not overwrite an existing binding")
    pinned = {study, template}
    if lock := document.get("environment", {}).get("lock"):
        path = local(Path(lock))
        pinned.add(path)
    for pattern in deps:
        if (
            Path(pattern).is_absolute()
            or ".." in Path(pattern).parts
            or ".sendit" in pattern.lower()
        ):
            raise ValueError(f"unexpected input pattern {pattern}")
        matches = [local(p) for p in Path().glob(pattern) if p.is_file()]
        if not matches:
            raise ValueError(f"no files for {pattern}")
        pinned.update(matches)
    return {str(p): launch.digest(p) for p in sorted(pinned)}


def build(template: Path, status: Path, files: Path) -> dict:
    """Bind the local status, export identity and full set of declared files."""
    template, status, files = map(local, (template, status, files))
    study = local(Path("study.toml"))
    document = tomllib.loads(study.read_text())
    cfg, result, export = map(read_json, (template, status, files))
    if (
        result["study"] != document["study"]["name"]
        or result["study"] != Path.cwd().name
        or result["run"] != export["run"]
        or not isinstance(result["run"], str)
        or not result["run"]
        or result["mode"] != "practice"
        or result["purpose"] != "run"
        or result["target"]["backend"] != "local"
        or result["active"] is not False
        or result["outcome"] != "done"
        or result["spent_usd"] != 0
        or result["reused"] != 0
        or result["jobs"] != {"total": 1, "done": 1}
    ):
        raise ValueError("need a matching completed local practice and export")
    (job,) = result["job_list"]
    (stage,) = document["stages"]
    if (
        job["status"] != "done"
        or job["attempt"] != 1
        or type(job["attempt"]) is not int
        or job["resumed_from"] is not None
        or job["reused"] is not False
        or type(job["seed"]) is not int
        or [job["seed"]] != document["practice"]["seeds"]
        or job["stage"] != stage["name"]
    ):
        raise ValueError("expected one fresh first-attempt job with declared seed and stage")
    folder = Path(export["out"]).absolute()
    paths = [local(Path(name)) for name in export["copied"]]
    declared = {folder / item["path"] for item in stage["outputs"]}
    full = {p.absolute() for p in paths}
    if (
        not declared
        or not declared <= full
        or len(full) != len(paths)
        or not all(p.is_relative_to(folder) for p in full)
        or folder == Path.cwd()
        or not folder.is_relative_to(Path.cwd())
    ):
        raise ValueError("incomplete or inconsistent practice export")
    if (
        any(p.is_symlink() for p in folder.rglob("*"))
        or {p for p in folder.rglob("*") if p.is_file()} != full
    ):
        raise ValueError("unexpected files in practice export")
    if folder / "record.json" in full and read_json(folder / "record.json") != job["values"]:
        raise ValueError("exported metrics disagree with job")
    source = snapshot(template)
    cfg.pop("pin")
    if document.get("environment", {}).get("lock"):
        env = result["environment"]
        if (
            source[str(Path(document["environment"]["lock"]))] != env["lock_sha256"]
            or env["python"] != document["environment"]["python"]
        ):
            raise ValueError("installed dependencies or Python differ from the study")
    cfg["inputs"] = source | {str(p): launch.digest(p) for p in (status, files, *paths)}
    for name, argv in cfg["checks"].items():
        if not isinstance(argv, list) or not all(isinstance(s, str) for s in argv):
            raise ValueError("expected argv arrays")
        cfg["checks"][name] = [
            arg.replace("{practice}", str(folder.relative_to(Path.cwd()))).replace(
                "{seed}", str(job["seed"])
            )
            for arg in argv
        ]
    return cfg


def execute(template: Path, status: Path, files: Path, out: Path, *, verify: bool = False) -> None:
    """Never refresh an existing snapshot to make a mismatch pass."""
    if (
        out.absolute() != out.resolve()
        or not out.resolve().is_relative_to(Path.cwd())
        or ".sendit" in [p.lower() for p in out.parts]
    ):
        raise ValueError("use a fresh local output path")
    pinned = build(template, status, files)
    check_bound(pinned, out, verify=verify)
    if pinned != build(template, status, files):
        raise ValueError("practice inputs, checks or source file set changed")
    print(
        f"Local evidence verified at {out.resolve() / 'review'}. Scientific review remains unassessed."
    )


def check_bound(pinned: dict, out: Path, *, verify: bool) -> None:
    """Execute or verify one phase against its original manifest."""
    config = out / "bound.json"
    folder = (out / "review").absolute()
    if not verify:
        out.mkdir(parents=True, mode=0o700)
        with config.open("x") as stream:
            json.dump(pinned, stream, indent=2, sort_keys=False)
        if not asyncio.run(launch.run(config, launch.load(config), folder)):
            raise ValueError(f"checks failed, see {folder}")
    if read_json(local(config)) != pinned:
        raise ValueError("practice inputs, checks or source file set changed")
    launch.verify(config, launch.load(config), folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("template", "status", "files", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", action="store_true")
    try:
        execute(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
