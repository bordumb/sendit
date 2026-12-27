"""Weights & Biases, through its own package, which has to be installed."""

from __future__ import annotations

import importlib
from typing import Any

from ...ports.trackers import TrackedRun, TrackerError


class Wandb:
    """Sends each job as one W&B run, grouped by our run."""

    def __init__(self, project: str | None = None, entity: str | None = None) -> None:
        """Load the package. It finds the login by itself.

        Raises:
            TrackerError: If the package is missing.
        """
        try:
            self._wandb: Any = importlib.import_module("wandb")
        except ImportError as exc:
            raise TrackerError("this needs the wandb package. Run: uv pip install wandb") from exc
        self._project, self._entity = project, entity

    def send(self, run: TrackedRun) -> str:
        """Send every job. The same job always gets the same W&B run ID."""
        project, where = self._project or run.study, ""
        api = self._wandb.Api()
        for job in run.jobs:
            name = f"{run.run}-{job.id[:16]}"
            path = "/".join(filter(None, (self._entity, project, name)))
            if self._sent(api, path) == job.status:
                continue
            line = self._wandb.init(
                project=project,
                entity=self._entity,
                id=name,
                name=job.key,
                group=run.run,
                config=dict(job.params),
                tags=[run.mode, *([job.tags["arm"]] if "arm" in job.tags else [])],
                # A half-sent copy starts over instead of getting every step twice.
                resume="never" if self._sent(api, path) is None else None,
                reinit=True,
            )
            for point in job.points:
                line.log(dict(point.values), step=point.step)
            line.summary.update({f"result.{key}": value for key, value in job.values.items()})
            line.summary.update({**job.tags, "sendit.sent": job.status})
            where = getattr(line, "url", "") or where
            line.finish(exit_code=0 if job.status == "done" else 1)
        return where or f"W&B project {project}"

    def _sent(self, api: Any, path: str) -> str | None:
        """Return the status of the copy that is there, or nothing."""
        try:
            return str(api.run(path).summary.get("sendit.sent", "unfinished"))
        except (ValueError, self._wandb.errors.CommError):
            return None
