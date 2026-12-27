"""A pretend AWS: EC2, prices and schedules. Each instance is a folder with a real agent."""

import json
import os
import re
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from xml.sax.saxutils import escape

from fakes.shell import make_ssh

from sendit.adapters.agent.binary import agent_binary

SUDO = """#!/bin/sh
[ "$1 $2" = "shutdown -h" ] && touch "$HOME/.off"
"""


def xml(name, value):
    if isinstance(value, list):
        return f"<{name}>{''.join(xml('item', v) for v in value)}</{name}>"
    if isinstance(value, dict):
        return f"<{name}>{''.join(xml(k, v) for k, v in value.items())}</{name}>"
    return f"<{name}>{escape(str(value))}</{name}>"


class FakeAws:
    def __init__(self, root, monkeypatch, *, stock=99, price=1.2, zones=None):
        root.mkdir(parents=True)
        self.root, self.stock, self.price, self.zones = root, stock, price, zones or {}
        self.instances, self.tokens, self.schedules, self.groups = {}, {}, {}, {}
        self.calls, self.failures = [], []
        self.lock = threading.Lock()
        tools = root / "tools"
        tools.mkdir()
        (tools / "sudo").write_text(SUDO)
        (tools / "sudo").chmod(0o755)
        monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
        self.ssh = make_ssh(root, [])
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
                with fake.lock:
                    status, text = fake.answer(self, body)
                self.send_response(status)
                self.send_header("Content-Length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())

            do_GET = do_POST = do_DELETE = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def answer(self, request, body):
        self.refresh()
        login = request.headers.get("Authorization", "")
        found = re.search(r"Credential=([^/]+)/\d{8}/([^/]+)/([^/]+)/aws4_request", login)
        if not found or found[1] != "TEST":
            return 401, "<Response><Errors><Error><Code>AuthFailure</Code>" \
                "<Message>no</Message></Error></Errors></Response>"  # fmt: skip
        service = found[3]
        if service == "pricing":
            assert request.headers["X-Amz-Target"] == "AWSPriceListService.GetProducts"
            dimension = {"d": {"pricePerUnit": {"USD": f"{self.price:.10f}"}}}
            item = {"terms": {"OnDemand": {"t": {"priceDimensions": dimension}}}}
            return 200, json.dumps({"PriceList": [json.dumps(item)]})
        if service == "scheduler":
            name = request.path.removeprefix("/schedules/")
            if request.command == "DELETE":
                if self.schedules.pop(name, None) is None:
                    return 404, json.dumps(
                        {"__type": "ResourceNotFoundException", "Message": "none"}
                    )
                return 200, "{}"
            self.schedules[name] = json.loads(body)
            return 200, json.dumps({"ScheduleArn": "arn"})
        fields = {name: values[0] for name, values in parse_qs(body).items()}
        action = fields["Action"]
        self.calls.append((action, fields))
        if self.failures and self.failures[0][0] == action:
            _, status, code = self.failures.pop(0)
            return self.refuse(status, code)
        result = getattr(self, action)(fields)
        if isinstance(result, tuple):
            return self.refuse(*result)
        inner = "".join(xml(name, value) for name, value in result.items())
        space = "http://ec2.amazonaws.com/doc/2016-11-15/"
        return 200, f'<{action}Response xmlns="{space}">{inner}</{action}Response>'

    @staticmethod
    def refuse(status, code):
        inner = f"<Code>{code}</Code><Message>AWS said {code}</Message>"
        return status, f"<Response><Errors><Error>{inner}</Error></Errors></Response>"

    def RunInstances(self, fields):
        token = fields["ClientToken"]
        if token not in self.tokens:
            if self.zones.get(fields.get("SubnetId"), self.stock) <= 0:
                return 500, "InsufficientInstanceCapacity"
            self.stock -= 1
            number = f"i-{len(self.instances):04d}"
            address = f"203.0.113.{len(self.instances) + 1}"
            (self.root / address).mkdir()
            tags = [
                {"key": fields[f"TagSpecification.1.Tag.{n}.Key"],
                 "value": fields[f"TagSpecification.1.Tag.{n}.Value"]}
                for n in range(1, 5)
            ]  # fmt: skip
            self.instances[number] = {
                "instanceId": number,
                "instanceState": {"name": "running"},
                "privateIpAddress": "127.0.0.1",
                "ipAddress": address,
                "tagSet": tags,
            }
            self.tokens[token] = number
        return {"instancesSet": [self.instances[self.tokens[token]]]}

    def DescribeInstances(self, fields):
        names = [v for k, v in fields.items() if k.startswith("Filter.1.Value.")]
        states = [v for k, v in fields.items() if k.startswith("Filter.2.Value.")]
        found = []
        for item in self.instances.values():
            name = next(t["value"] for t in item["tagSet"] if t["key"] == "Name")
            fits = any(re.fullmatch(re.escape(n).replace(r"\*", ".*"), name) for n in names)
            if fits and item["instanceState"]["name"] in states:
                found.append(item)
        start = int(fields.get("NextToken", 0))
        more = {"nextToken": start + 1} if start + 1 < len(found) else {}
        return {"reservationSet": [{"instancesSet": found[start : start + 1]}], **more}

    def TerminateInstances(self, fields):
        for name, value in fields.items():
            if name.startswith("InstanceId."):
                self.end(self.instances[value])
        return {}

    def DescribeSpotPriceHistory(self, fields):
        rows = [{"spotPrice": "0.400000"}, {"spotPrice": "0.500000"}]
        return {"spotPriceHistorySet": rows}

    def DescribeSecurityGroups(self, fields):
        return {"securityGroupInfo": [{"groupId": g} for g in self.groups]}

    def CreateSecurityGroup(self, fields):
        self.groups["sg-1"] = []
        return {"groupId": "sg-1"}

    def AuthorizeSecurityGroupIngress(self, fields):
        rule = {k: v for k, v in fields.items() if k.startswith("IpPermissions")}
        if rule in self.groups[fields["GroupId"]]:
            return 400, "InvalidPermission.Duplicate"
        self.groups[fields["GroupId"]].append(rule)
        return {}

    def refresh(self):
        for item in self.running():
            if (self.root / item["ipAddress"] / ".off").exists():
                self.end(item)

    def end(self, item):
        item["instanceState"]["name"] = "terminated"
        for folder in (self.root / item["ipAddress"] / ".sendit/nodes").glob("*"):
            stop_agent(folder)

    def running(self):
        return [i for i in self.instances.values() if i["instanceState"]["name"] == "running"]

    def close(self):
        for item in self.running():
            self.end(item)
        self.server.shutdown()


def stop_agent(folder):
    command = [agent_binary(), "status", "--dir", folder]
    found = subprocess.run(command, capture_output=True, text=True)
    if found.returncode == 0:
        os.kill(json.loads(found.stdout)["pid"], signal.SIGTERM)
