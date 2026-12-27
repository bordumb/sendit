"""A pretend `kubectl` with a cluster in a folder. Each pod is a folder with a real agent."""

import json
import sys

from fakes.aws import stop_agent

from sendit.adapters.agent.binary import agent_binary

TOOL = """#!{python}
import json, os, pathlib, signal, subprocess, sys
root = pathlib.Path({root!r})
words = sys.argv[1:]
with (root / "calls").open("a") as out:
    out.write(json.dumps(words) + "\\n")
if words[:2] == ["config", "current-context"]:
    print("test-cluster")
    sys.exit()
assert words[:4] == ["--context", "test-cluster", "--namespace", "default"], words
words = words[4:]
jobs = {{p.name: json.loads((p / "job.json").read_text()) for p in sorted(root.glob("sendit-*"))}}
gone = lambda name: (root / name / ".sendit/leave").exists()
if words[0] == "create":
    job = json.load(sys.stdin)
    name = job["metadata"]["name"]
    if (root / "quota").exists():
        sys.exit("Error from server (Forbidden): exceeded quota: gpus")
    if name in jobs:
        sys.exit(f'Error from server (AlreadyExists): jobs.batch "{{name}}" already exists')
    (root / name).mkdir()
    (root / name / "job.json").write_text(json.dumps(job))
elif words[0] == "get":
    items = []
    for name, job in jobs.items():
        if words[1] == "jobs":
            done = [{{"type": "Complete", "status": "True"}}] if gone(name) else []
            items.append({{**job, "status": {{"conditions": done}}}})
        else:
            status = {{"phase": "Succeeded" if gone(name) else "Running", "podIP": "127.0.0.1"}}
            if (root / "bad-image").exists():
                why = {{"reason": "ImagePullBackOff", "message": "Back-off pulling image"}}
                status = {{"phase": "Pending", "containerStatuses": [{{"state": {{"waiting": why}}}}]}}
            labels = job["spec"]["template"]["metadata"]["labels"]
            items.append({{"metadata": {{"name": name + "-x7", "labels": labels}}, "status": status}})
    print(json.dumps({{"items": items}}))
elif words[0] == "delete":
    for name in words[2:]:
        if name in jobs:
            for folder in (root / name).glob(".sendit/nodes/*"):
                stop = [{agent!r}, "status", "--dir", str(folder)]
                found = subprocess.run(stop, capture_output=True, text=True)
                if found.returncode == 0:
                    os.kill(json.loads(found.stdout)["pid"], signal.SIGKILL)
            (root / name).rename(root / f"deleted-{{name}}")
elif words[0] == "exec":
    assert words[1] == "-i" and words[3:6] == ["-c", "main", "--"]
    home = root / words[2].removesuffix("-x7")
    os.environ["HOME"] = str(home)
    os.execvp(words[6], words[6:])
"""


class FakeCluster:
    def __init__(self, root):
        self.root = root / "cluster"
        self.root.mkdir(parents=True)
        self.kubectl = root / "kubectl"
        self.kubectl.write_text(
            TOOL.format(python=sys.executable, root=str(self.root), agent=str(agent_binary()))
        )
        self.kubectl.chmod(0o755)

    def jobs(self):
        return [json.loads((p / "job.json").read_text()) for p in self.root.glob("sendit-*")]

    def close(self):
        for folder in self.root.glob("*/.sendit/nodes/*"):
            stop_agent(folder)
