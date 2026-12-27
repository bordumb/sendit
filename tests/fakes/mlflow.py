"""A pretend MLflow server with its documented limits."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


class FakeMlflow:
    def __init__(self):
        self.experiments, self.runs, self.refuse = {}, {}, ""
        self.headers = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle_any(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size)) if size else {}
                parts = urlsplit(self.path)
                fake.headers.append(self.headers.get("Authorization"))
                name = parts.path.removeprefix("/api/2.0/mlflow/").replace("/", "_")
                name = name.replace("-", "_")
                query = {k: v[0] for k, v in parse_qs(parts.query).items()}
                if fake.refuse == name:
                    status, answer = 500, {"error_code": "INTERNAL_ERROR", "message": "broken"}
                else:
                    status, answer = getattr(fake, name)({**query, **body})
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def experiments_get_by_name(self, body):
        found = self.experiments.get(body["experiment_name"])
        if found is None:
            return 404, {"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "none"}
        return 200, {"experiment": {"experiment_id": found}}

    def experiments_create(self, body):
        self.experiments[body["name"]] = str(len(self.experiments) + 1)
        return 200, {"experiment_id": self.experiments[body["name"]]}

    def runs_search(self, body):
        wanted = dict(re.findall(r"tags\.`([^`]+)` = '([^']+)'", body["filter"]))
        assert len(wanted) == 2
        found = [
            {"info": {"run_id": key}, "data": {"tags": self._tags(run)}}
            for key, run in self.runs.items()
            if not run["deleted"] and wanted.items() <= run["tags"].items()
        ]
        return 200, {"runs": found} if found else {}

    @staticmethod
    def _tags(run):
        return [{"key": k, "value": v} for k, v in run["tags"].items()]

    def runs_create(self, body):
        key = f"m{len(self.runs)}"
        tags = {tag["key"]: tag["value"] for tag in body["tags"]}
        self.runs[key] = {"name": body["run_name"], "tags": tags, "params": {}, "metrics": [],
                          "deleted": False, "status": "RUNNING"}  # fmt: skip
        return 200, {"run": {"info": {"run_id": key}}}

    def runs_log_batch(self, body):
        params, metrics = body.get("params", []), body.get("metrics", [])
        if len(params) > 100 or len(metrics) > 1000:
            return 400, {"error_code": "INVALID_PARAMETER_VALUE", "message": "too many"}
        run = self.runs[body["run_id"]]
        run["params"] |= {p["key"]: p["value"] for p in params}
        run["metrics"] += metrics
        return 200, {}

    def runs_update(self, body):
        self.runs[body["run_id"]]["status"] = body["status"]
        return 200, {}

    def runs_set_tag(self, body):
        self.runs[body["run_id"]]["tags"][body["key"]] = body["value"]
        return 200, {}

    def runs_delete(self, body):
        self.runs[body["run_id"]]["deleted"] = True
        return 200, {}

    def live(self):
        return {run["name"]: run for run in self.runs.values() if not run["deleted"]}
