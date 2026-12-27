"""Trackers and AI agents, connected to a real coordinator."""

import csv
import json
import subprocess
import sys
import types

import pytest
from fakes.mlflow import FakeMlflow
from fakes.runpod import FakeRunpod
from lab import Lab
from test_commands import here  # noqa: F401

from sendit.adapters.api.client import CoordinatorError
from sendit.adapters.cli.app import run
from sendit.adapters.client import Client
from sendit.adapters.http import JsonApi
from sendit.adapters.mcp import TOOLS, McpServer
from sendit.adapters.trackers.registry import open_tracker
from sendit.ports.trackers import Point, TrackedJob, TrackedRun, TrackerError


@pytest.fixture
def mlflow(monkeypatch):
    fake = FakeMlflow()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake.url)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "tracker-token")
    yield fake
    fake.server.shutdown()


def test_a_run_is_copied_to_files_and_mlflow_once(here, mlflow, capsys):  # noqa: F811
    assert run(["run"]) == 0
    assert run(["export"]) == 0
    folder = next((here.root / "exports").iterdir())
    rows = list(csv.DictReader((folder / "jobs.csv").open()))
    trained = next(row for row in rows if row["job"] == "seed-1-train")
    assert trained["value.value"] == "11" and trained["param.bonus"] == "1"
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").open()]
    assert {line["values"]["loss"] for line in lines} == {0.5, 1 / 3}
    capsys.readouterr()
    for _ in range(2):
        assert run(["export", "--to", "mlflow", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["jobs"] == 4
    assert len(mlflow.runs) == 4 and set(mlflow.experiments) == {"tiny"}
    sent = mlflow.live()["seed-1-train"]
    assert sent["status"] == "FINISHED" and sent["params"]["bonus"] == "1"
    assert {(m["key"], m["value"], m["step"]) for m in sent["metrics"]} == {
        ("loss", 0.5, 1),
        ("result.value", 11, 0),
    }
    assert set(mlflow.headers) == {"Bearer tracker-token"}
    assert run(["export", "--to", "nothing"]) == 2


def big_run(points=2500, params=150):
    line = [Point(n, 100.0 + n, {"loss/total (mean)": 1.0 / (n + 1)}) for n in range(points)]
    job = TrackedJob(
        "j" * 64, "big", "done", {f"p{n}": n for n in range(params)},
        {"nan": float("nan"), "ok": 1.0}, line, {"sendit.run": "r1", "sendit.job": "j" * 64},
        1.0, 2.0,
    )  # fmt: skip
    return TrackedRun("r1", "big", "explore", "done", (job,))


def test_mlflow_limits_are_respected_and_half_sent_runs_are_replaced(mlflow):
    tracker = open_tracker("mlflow", {})
    tracker._api = JsonApi(f"{mlflow.url}/api/2.0/mlflow", {}, patience=0.01)
    mlflow.refuse = "runs_update"
    with pytest.raises(TrackerError, match="broken"):
        tracker.send(big_run())
    mlflow.refuse = ""
    tracker.send(big_run())
    (sent,) = mlflow.live().values()
    assert len(mlflow.runs) == 2 and len(sent["params"]) == 150
    assert len(sent["metrics"]) == 2501
    assert {m["key"] for m in sent["metrics"]} == {"loss/total _mean_", "result.ok"}


def test_wandb_gets_every_step_and_the_same_id_each_time(monkeypatch):
    with pytest.raises(TrackerError, match="wandb package"):
        monkeypatch.setitem(sys.modules, "wandb", None)
        open_tracker("wandb", {})
    runs = {}

    class Line:
        def __init__(self, **options):
            self.options, self.logged, self.summary = options, [], {}
            runs[options["id"]] = self
            self.url = "https://wandb.example/x"

        def log(self, values, step):
            self.logged.append((step, values))

        def finish(self, exit_code):
            self.exit_code = exit_code

    class Api:
        def run(self, path):
            if path.split("/")[-1] not in runs:
                raise errors.CommError("not found")
            return runs[path.split("/")[-1]]

    errors = types.SimpleNamespace(CommError=type("CommError", (Exception,), {}))
    opened = []
    stub = types.SimpleNamespace(
        init=lambda **o: opened.append(o) or Line(**o), Api=Api, errors=errors
    )
    monkeypatch.setitem(sys.modules, "wandb", stub)
    for _ in range(2):
        assert "wandb.example" in open_tracker("wandb", {}).send(big_run(points=3)) or runs
    assert len(opened) == 1
    (line,) = runs.values()
    assert len(line.logged) == 3 and line.exit_code == 0
    assert line.summary["result.ok"] == 1.0


def test_hidden_confirm_scores_are_never_copied(tmp_path):
    from sendit.application.tracking import tracked
    from sendit.domain.ledger import Entry

    entry = Entry.model_construct(seq=1, data={"hidden": True})
    with pytest.raises(ValueError, match="hidden"):
        tracked([entry])


# MCP


class Agent:
    """Talks to `sendit mcp` the way an AI agent's program does."""

    def __init__(self, root, *words):
        code = "from sendit.adapters.cli.app import main; main()"
        self.process = subprocess.Popen(
            [sys.executable, "-c", code, "mcp", str(root), *words],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=root,
        )  # fmt: skip
        self.number = 0
        hello = self.ask("initialize", protocolVersion="2025-06-18", capabilities={})
        assert hello["serverInfo"]["name"] == "sendit"
        self.say({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools = {tool["name"] for tool in self.ask("tools/list")["tools"]}

    def say(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def ask(self, method, **params):
        self.number += 1
        self.say({"jsonrpc": "2.0", "id": self.number, "method": method, "params": params})
        answer = json.loads(self.process.stdout.readline())
        assert answer["id"] == self.number
        return answer.get("result", answer.get("error"))

    def use(self, tool, **args):
        found = self.ask("tools/call", name=tool, arguments=args)
        text = found["content"][0]["text"]
        return text if found.get("isError") else json.loads(text)

    def close(self):
        self.process.stdin.close()
        assert self.process.wait(20) == 0


def test_an_agent_can_only_read_by_default(here, capsys):  # noqa: F811
    assert run(["run"]) == 0
    agent = Agent(here.root)
    assert "status" in agent.tools and not agent.tools & {"run", "cancel"}
    assert agent.use("status")["outcome"] == "done"
    assert len(agent.use("plan")["done"]) == 4
    assert "there is no tool" in agent.ask("tools/call", name="run")["message"]
    agent.close()
    capsys.readouterr()
    assert run(["coordinator", "token", "list", "--json"]) == 0
    # The token is gone with the agent.
    assert "agent" not in {item["kind"] for item in json.loads(capsys.readouterr().out)}


def test_an_agent_runs_a_search_within_its_limits(here, tmp_path, monkeypatch):  # noqa: F811
    cloud = FakeRunpod(tmp_path / "cloud", stock={1: 9}, price=0.5)
    monkeypatch.setenv("PRETEND_KEY", "test-key")
    (here.root / "sendit.toml").write_text(
        '[providers.runpod]\ncredential = "env:PRETEND_KEY"\n'
        f'options = {{ endpoint = "{cloud.url}", ssh = "{cloud.ssh}" }}\n'
    )
    here.study.write_text(
        here.study.read_text()
        + '\n[search]\nmethod = "evolve"\nmetric = "total"\nbetter = "higher"\ntrials = 6\n'
        "at_once = 3\nspace = { bonus = { low = 0, high = 50, whole = true } }\n"
    )
    (here.root / "targets").mkdir()
    (here.root / "targets/cloud.toml").write_text(
        'backend = "runpod"\nnodes = 1\n[node]\ngpu = "RTX4090"\ngpus = 1\n'
        '[lease]\nlength = "1h"\nmax_budget_usd = 5.0\nmax_hourly_usd_per_node = 1.0\n'
    )
    agent = Agent(here.root, "--allow-run")
    started = agent.use("run", search=True, request_id="one")
    assert agent.use("run", search=True, request_id="one")["run"] == started["run"]
    while agent.use("status")["active"]:
        pass
    found = agent.use("trials")["trials"]
    assert len(found) == 6 and found[0]["value"] == max(item["value"] for item in found)
    # It may spend nothing, whatever it asks for.
    assert "max_usd" in agent.use("run", target="cloud")
    assert "Its limit is $0.00" in agent.use("run", target="cloud", max_usd=5)
    assert not cloud.pods
    assert "must be inside" in agent.use("plan", study="../other/study.toml")
    agent.close()
    cloud.close()


def test_an_agent_cannot_approve_or_open_sealed_data(tmp_path):
    lab = Lab(tmp_path / "lab")
    try:
        lab.tune()
        lab.seal()
        lab.client.draft(lab.study)
        client = lab.connect("robot", kind="agent")
        server = McpServer(lambda: Client(client.settings.project), allow_run=True)
        assert not {"approve", "seal", "unseal"} & {tool.name for tool in TOOLS}
        call = {"name": "run", "arguments": {"study": "study.toml", "confirm": True}}
        answer = server.answer({"id": 1, "method": "tools/call", "params": call})
        assert answer["result"]["isError"]
        plan = lab.client.draft(lab.study)["id"]
        with pytest.raises(CoordinatorError, match="may not approve"):
            client.call("approve", study="memory", plan=plan)
        assert server.answer({"id": 2, "method": "nope"})["error"]["code"] == -32601
        assert server.answer({"method": "notifications/x"}) is None
        assert server.answer([])["error"]["code"] == -32600
    finally:
        lab.close()
