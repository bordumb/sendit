"""Packing this copy of sendit, so a host runs exactly the version its client has."""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from ..agent.binary import agent_binary, triple

_ROOT = Path(__file__).parents[2]
_NEEDED = ("pydantic", "rich", "typer")
# Makes the unpacked code importable from any folder.
_LINK = (
    "import site, sys; "
    'open(site.getsitepackages()[0] + "/sendit.pth", "w").write(sys.argv[1] + "\\n")'
)


@dataclass(frozen=True)
class Package:
    """One archive with the `sendit` folder in it."""

    data: bytes
    sha256: str

    @property
    def requirements(self) -> tuple[str, ...]:
        """The exact versions of what it needs."""
        return tuple(f"{name}=={version(name)}" for name in _NEEDED)


def build_package(system: str, machine: str) -> Package:
    """Pack the code and the agent for the host's own processor.

    Raises:
        AgentMissingError: If that agent was never built.
    """
    own = agent_binary(system, machine)
    files = {
        f"sendit/{path.relative_to(_ROOT).as_posix()}": path
        for path in _ROOT.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")
    }
    files[f"sendit/adapters/agent/bin/sendit-agent-{triple(system, machine)}"] = own
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o755 if "/bin/" in name else 0o644
            archive.addfile(item, io.BytesIO(data))
    # The same code gives the same bytes, so an unchanged version is never sent twice.
    packed = gzip.compress(raw.getvalue(), 6, mtime=0)
    return Package(packed, hashlib.sha256(packed).hexdigest())


def unpack_script(folder: str, archive: str, package: Package) -> str:
    """Return shell commands that turn an archive into `<folder>/app/<hash>`, once."""
    app = f"{folder}/app/{package.sha256[:16]}"
    needs = " ".join(package.requirements)
    return (
        f'[ -e "{app}/ready" ] || {{ rm -rf "{app}" && mkdir -p "{app}" && '
        f'tar -xzf {archive} -C "{app}" && '
        f'uv venv -q --python ">=3.12,<3.14" "{app}/venv" && '
        f'uv pip install -q --python "{app}/venv/bin/python" {needs} && '
        f'"{app}/venv/bin/python" -c \'{_LINK}\' "{app}" && '
        f'touch "{app}/ready"; }}'
    )
