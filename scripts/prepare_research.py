"""Build or verify a deterministic packet for outcome-blind parallel implementation."""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROLES = ("model", "verifier", "scorer", "analysis")
LISTS = ("contrasts", "acceptance_tests", "stop_conditions", "prior_evidence", "blind_files")


def _unique(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _strings(values: list, field: str, *, required: bool = True) -> None:
    if (
        not isinstance(values, list)
        or (required and not values)
        or any(not isinstance(s, str) or not s.strip() or not s.isprintable() for s in values)
    ):
        raise ValueError(f"{field} requires nonblank, single-line strings")


def _object(value: dict, field: str, keys: set | None = None) -> None:
    if not isinstance(value, dict) or not value or (keys and value.keys() != keys):
        raise ValueError(f"invalid {field}" + (f", expected {sorted(keys)}" if keys else ""))
    _strings(list(value), field)


def _relative(name: str) -> Path:
    parts = name.split("/")
    if any(
        not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part)
        or part.lower() in {"exports", "results", "artifacts", "data"}
        for part in parts
    ):
        raise ValueError(f"unsafe path {name!r}")
    return Path(name)


def validate(c: dict) -> None:
    """Check completeness and ownership before opening any approved inputs."""
    _object(c, "contract", {"question", "interface", "roles", "next_options", *LISTS})
    _strings([c["question"]], "question")
    for key in LISTS:
        _strings(c[key], key, required=key not in {"blind_files", "prior_evidence"})
    _object(c["interface"], "interface")
    for name, spec in c["interface"].items():
        _object(spec, name, {"dtype", "axes"})
        _strings([spec["dtype"]], "dtype")
        _strings(spec["axes"], "axes", required=False)
    _object(c["next_options"], "next_options")
    _strings(list(c["next_options"].values()), "next_options")
    _object(c["roles"], "roles", set(ROLES))
    owned = set()
    for role, work in c["roles"].items():
        _object(work, role, {"task", "files"})
        _strings([work["task"]], "task")
        _strings(work["files"], "files")
        for name in work["files"]:
            path = _relative(name.lower())
            if any(path.is_relative_to(p) or p.is_relative_to(path) for p in owned):
                raise ValueError(f"conflicting file assignment {name}")
            owned.add(path)
    seen = {s.lower() for s in c["prior_evidence"]}
    for name in c["blind_files"]:
        _relative(name)
        if name.lower() in seen:
            raise ValueError(f"ambiguous blind input {name}")
        seen.add(name.lower())


def check_fixture(interface: dict, arrays: dict, sizes: dict) -> None:
    """Compare fixture metadata against explicit dimensions without reading values."""
    _object(interface, "interface")
    expected_axes = set()
    for name, spec in interface.items():
        _object(spec, name, {"dtype", "axes"})
        _strings([spec["dtype"]], "dtype")
        _strings(spec["axes"], "axes", required=False)
        expected_axes.update(spec["axes"])
    if set(sizes) != expected_axes or any(type(n) is not int or n < 0 for n in sizes.values()):
        raise ValueError("provide a nonnegative integer size for every declared axis")
    if set(arrays) != set(interface):
        raise ValueError("fixture names disagree with the contract")
    for name, spec in interface.items():
        array = arrays[name]
        shape = tuple(sizes[axis] for axis in spec["axes"])
        if tuple(array.shape) != shape or str(array.dtype) != spec["dtype"]:
            raise ValueError(
                f"{name} expected {spec['dtype']} {shape} along {spec['axes']}, "
                f"got {array.dtype} {array.shape}"
            )


def _brief(c: dict, fingerprint: str) -> str:
    lines = ["# Proposed study", "", c["question"], "", f"Input SHA-256 `{fingerprint}`"]
    lines.extend(["", "## Array interface in axis order"])
    for name, spec in c["interface"].items():
        lines.append(f"- `{name}`  `{spec['dtype']}`  [{', '.join(spec['axes'])}]")
    for key in LISTS:
        title = key.replace("_", " ").capitalize()
        if key == "prior_evidence":
            title += " (citations only, do not open)"
        lines.extend(["", "## " + title, *["- " + item for item in c[key] or ["None"]]])
    lines.extend(["", "## Conditional options (leave open)"])
    lines.extend(f"- {when} → {action}" for when, action in c["next_options"].items())
    lines.extend(["", "## File ownership"])
    for role, work in c["roles"].items():
        lines.append(f"- {role}  " + ", ".join(work["files"]))
    return "\n".join(lines) + "\n"


def _json(data: dict) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def render(source: Path) -> dict[str, bytes]:
    """Read the explicit contract and approved regular files only."""
    if source.is_symlink() or not source.is_file():
        raise ValueError("expected a regular contract file")
    raw = source.read_bytes()
    c = json.loads(raw, object_pairs_hook=_unique)
    validate(c)
    refs = {}
    for name in c["blind_files"]:
        path = source.parent / name
        if path.resolve() != source.parent.resolve() / name or not path.is_file():
            raise ValueError(f"missing or linked blind input {name}")
        with path.open("rb") as stream:
            refs[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    inputs = dict(contract_sha256=hashlib.sha256(raw).hexdigest(), blind_sha256=refs)
    fingerprint = hashlib.sha256(_json(inputs)).hexdigest()
    files = {"contract.json": raw, "brief.md": _brief(c, fingerprint).encode()}
    for role, work in c["roles"].items():
        paths = "\n".join(f"- `{path}`" for path in work["files"])
        files[role + ".md"] = f"""# {role.capitalize()}

Read brief.md and contract.json for input SHA-256 `{fingerprint}`.
Use the coordinator's designated study workspace. Edit only these relative paths.

{paths}

{work["task"]}

Use only approved blind inputs and excluded fixtures. Keep checks independent.
Do not inspect results, select a branch, change the contract, start jobs or spend money.
Report conflicts, failed tests and untested assumptions to the coordinator before integration.
""".encode()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["manifest.json"] = _json(dict(**inputs, input_sha256=fingerprint, files_sha256=hashes))
    return files


def prepare(source: Path, out: Path, *, verify: bool = False) -> Path:
    """Write once, or reproduce and compare the packet without editing it."""
    packet = out / "packet"
    for path in (source, packet):
        if ".sendit" in [s.lower() for s in path.resolve().parts]:
            raise ValueError("reserved history path")
    files = render(source)
    if verify:
        if packet.is_symlink() or {p.name for p in packet.iterdir()} != files.keys():
            raise ValueError("packet file set changed")
        for name, data in files.items():
            path = packet / name
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise ValueError(f"inputs or packet changed at {name}")
    else:
        packet.mkdir(mode=0o700, parents=True)
        for name, data in files.items():
            with (packet / name).open("xb") as stream:
                stream.write(data)
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true", help="check an existing packet read-only")
    args = parser.parse_args()
    try:
        print(prepare(args.contract, args.out, verify=args.verify))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
