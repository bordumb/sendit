"""Stands in for `ssh`: each machine is a folder, which its commands see as home."""

SSH = """#!/bin/bash
# Options come first, then the machine, then the command.
while [ $# -gt 2 ]; do shift; done
name="${{1#*@}}"
home="{root}/$name"
[ -d "$home" ] || {{ echo "connect to host $name: connection refused" >&2; exit 255; }}
exec env -i HOME="$home" PATH="{path}" UV_CACHE_DIR="{cache}" TMPDIR="${{TMPDIR:-/tmp}}" \\
  UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_DIR="{pythons}" bash -c "$2"
"""


def make_ssh(root, machines, monkeypatch=None):
    import os
    import subprocess

    def ask(*words):
        return subprocess.run(["uv", *words], capture_output=True, text=True).stdout.strip()

    for name in machines:
        (root / name).mkdir(parents=True)
    script = root / "ssh"
    text = SSH.format(
        root=root, path=os.environ["PATH"], cache=ask("cache", "dir"), pythons=ask("python", "dir")
    )
    script.write_text(text)
    script.chmod(0o755)
    return script
