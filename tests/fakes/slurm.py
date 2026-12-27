"""A pretend Slurm: the four commands we use, keeping the queue in a folder."""

import os
import stat
import sys

TOOL = """#!{python}
import json, os, pathlib, signal, subprocess, sys, time
root = pathlib.Path({root!r})
me = pathlib.Path(sys.argv[0]).name
words = sys.argv[1:]
with (root / "calls").open("a") as out:
    out.write(json.dumps([me, *words]) + "\\n")


def jobs():
    found = {{}}
    for path in sorted(root.glob("job-*")):
        job = json.loads(path.read_text())
        if job["state"] == "RUNNING":
            try:
                os.kill(job["pid"], 0)
            except ProcessLookupError:
                path.unlink()
                continue
        found[path.name[4:]] = job
    return found


if me == "sbatch":
    options = dict(w[2:].split("=", 1) if "=" in w else (w[2:], "") for w in words)
    script = sys.stdin.read()
    if "gpu:none" in options.get("gpus-per-node", ""):
        sys.exit("sbatch: error: Invalid generic resource (gres) specification")
    if (root / "full").exists():
        sys.exit("sbatch: error: QOSMaxSubmitJobPerUserLimit")
    number = str(1000 + len((root / "calls").read_text().splitlines()))
    job = {{"name": options["job-name"], "options": options, "state": "PENDING", "pid": 0}}
    if not (root / "busy").exists():
        file = root / f"script-{{number}}"
        file.write_text(script)
        started = subprocess.Popen(
            ["bash", str(file)], start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=(root / "errors").open("a"),
        )
        job |= {{"state": "RUNNING", "pid": started.pid}}
    (root / f"job-{{number}}").write_text(json.dumps(job))
    print(number + ";cluster")
elif me == "squeue":
    wanted = words[words.index("-n") + 1] if "-n" in words else None
    layout = words[words.index("-o") + 1]
    for number, job in jobs().items():
        if wanted in (None, job["name"]):
            waiting = job["state"] == "PENDING"
            values = {{"%j": job["name"], "%i": number, "%T": job["state"],
                      "%N": "" if waiting else "127.0.0.1", "%r": "Resources" if waiting else "None"}}
            line = layout
            for name, value in values.items():
                line = line.replace(name, value)
            print(line)
elif me == "scancel":
    job = jobs().get(words[-1])
    if job:
        if job["pid"]:
            os.killpg(job["pid"], signal.SIGTERM)
        (root / f"job-{{words[-1]}}").unlink(missing_ok=True)
elif me == "srun":
    number = next(w for w in words if w.startswith("--jobid=")).split("=")[1]
    if number not in jobs():
        sys.exit("srun: error: Invalid job id specified")
    command = [w for w in words if not w.startswith("--")]
    os.execvp(command[0], command)
"""


class FakeSlurm:
    def __init__(self, root, monkeypatch):
        self.root = root / "slurm"
        tools = root / "slurm-tools"
        for folder in (self.root, tools):
            folder.mkdir(parents=True)
        for name in ("sbatch", "squeue", "scancel", "srun"):
            path = tools / name
            path.write_text(TOOL.format(python=sys.executable, root=str(self.root)))
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")

    def jobs(self):
        import json

        return [json.loads(path.read_text()) for path in self.root.glob("job-*")]
