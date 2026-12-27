"""MLflow, through its REST API, so its package is not needed."""

from __future__ import annotations

import base64
import json
import math
import os
import re
from collections.abc import Iterator, Sequence
from typing import Any

from ...ports.trackers import TrackedJob, TrackedRun, TrackerError
from ..http import ApiError, JsonApi

_STATUS = {"done": "FINISHED", "failed": "FAILED", "running": "RUNNING", "waiting": "SCHEDULED"}
# MLflow takes at most this many of each in one request.
_METRICS = 1000
_PARAMS = 100


class Mlflow:
    """Sends each job as one MLflow run, in an experiment named after the study."""

    def __init__(
        self, url: str | None = None, experiment: str | None = None, *, patience: float = 1.0
    ) -> None:
        """Find the server and its login the way MLflow's own tools do.

        Raises:
            TrackerError: If no address is known.
        """
        url = url or os.environ.get("MLFLOW_TRACKING_URI")
        if not url or not url.startswith("http"):
            raise TrackerError("set MLFLOW_TRACKING_URI, or give --option url=https://…")
        headers = {}
        if token := os.environ.get("MLFLOW_TRACKING_TOKEN"):
            headers["Authorization"] = f"Bearer {token}"
        elif user := os.environ.get("MLFLOW_TRACKING_USERNAME"):
            pair = f"{user}:{os.environ.get('MLFLOW_TRACKING_PASSWORD', '')}"
            headers["Authorization"] = f"Basic {base64.b64encode(pair.encode()).decode()}"
        self._url = url.rstrip("/")
        self._api = JsonApi(f"{self._url}/api/2.0/mlflow", headers, patience=patience)
        self._experiment = experiment

    def send(self, run: TrackedRun) -> str:
        """Send jobs that are not there yet."""
        try:
            where = self._find_experiment(self._experiment or run.study)
            for job in run.jobs:
                self._send(where, run, job)
        except ApiError as exc:
            raise TrackerError(f"MLflow: {exc}") from exc
        return f"{self._url}/#/experiments/{where}"

    def _find_experiment(self, name: str) -> str:
        query = {"experiment_name": name}
        try:
            found = self._api.call("GET", "/experiments/get-by-name", query=query)
            return found["experiment"]["experiment_id"]
        except ApiError as exc:
            if exc.status != 404:
                raise
        return self._api.call("POST", "/experiments/create", {"name": name})["experiment_id"]

    def _send(self, experiment: str, run: TrackedRun, job: TrackedJob) -> None:
        look = {
            "experiment_ids": [experiment],
            "filter": f"tags.`sendit.run` = '{run.run}' and tags.`sendit.job` = '{job.id}'",
        }
        for old in self._api.call("POST", "/runs/search", look, safe=True).get("runs", []):
            tags = {tag["key"]: tag["value"] for tag in old["data"].get("tags", [])}
            if tags.get("sendit.sent") == job.status:
                return
            # An earlier copy stopped half way or is out of date, so it is made again.
            self._api.call("POST", "/runs/delete", {"run_id": old["info"]["run_id"]})
        start = round((job.started or job.ended or 0) * 1000)
        body = {
            "experiment_id": experiment,
            "run_name": job.key,
            "start_time": start,
            "tags": [{"key": k, "value": v} for k, v in job.tags.items()],
        }
        made = self._api.call("POST", "/runs/create", body)["run"]["info"]["run_id"]
        params = [{"key": _name(k), "value": _text(v)} for k, v in job.params.items()]
        for part in _parts(params, _PARAMS):
            self._api.call("POST", "/runs/log-batch", {"run_id": made, "params": part})
        for part in _parts(self._metrics(job), _METRICS):
            self._api.call("POST", "/runs/log-batch", {"run_id": made, "metrics": part})
        end = {"run_id": made, "status": _STATUS.get(job.status, "KILLED")}
        if job.ended is not None:
            end["end_time"] = round(job.ended * 1000)
        self._api.call("POST", "/runs/update", end)
        # Written last, so a copy that stopped half way is recognised.
        self._api.call(
            "POST", "/runs/set-tag", {"run_id": made, "key": "sendit.sent", "value": job.status}
        )

    @staticmethod
    def _metrics(job: TrackedJob) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {"key": _name(name), "value": value, "timestamp": round(p.time * 1000), "step": p.step}
            for p in job.points
            for name, value in p.values.items()
        ]
        end = round((job.ended or 0) * 1000)
        final = (("result." + name, value) for name, value in job.values.items())
        rows += [{"key": _name(n), "value": v, "timestamp": end, "step": 0} for n, v in final]
        return [row for row in rows if math.isfinite(row["value"])]


def _parts(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    return (items[start : start + size] for start in range(0, len(items), size))


def _name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", text)[:250]


def _text(value: Any) -> str:
    return (value if isinstance(value, str) else json.dumps(value))[:6000]
