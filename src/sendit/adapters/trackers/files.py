"""Plain files that any tool can read."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from ...ports.trackers import TrackedRun
from ..files import write_atomic


class Files:
    """Writes `jobs.csv` with one row per job, and `metrics.jsonl` with every logged number."""

    def __init__(self, folder: str = "exports") -> None:
        """Remember where to write."""
        self._folder = Path(folder)

    def send(self, run: TrackedRun) -> str:
        """Write both files, replacing an earlier copy of the same run."""
        folder = self._folder / run.run
        folder.mkdir(parents=True, exist_ok=True)
        params = sorted({name for job in run.jobs for name in job.params})
        values = sorted({name for job in run.jobs for name in job.values})
        out = io.StringIO()
        table = csv.writer(out)
        head = ["job", "id", "status", "arm"]
        # A setting and a result can share a name, so each says which it is.
        table.writerow([*head, *(f"param.{n}" for n in params), *(f"value.{n}" for n in values)])
        for job in run.jobs:
            row: list[object] = [job.key, job.id, job.status, job.tags.get("arm", "")]
            row += [_text(job.params.get(name)) for name in params]
            table.writerow([*row, *(job.values.get(name, "") for name in values)])
        write_atomic(folder / "jobs.csv", out.getvalue().encode())
        lines = [
            json.dumps({"job": job.key, "step": p.step, "time": p.time, **{"values": p.values}})
            for job in run.jobs
            for p in job.points
        ]
        write_atomic(folder / "metrics.jsonl", "".join(f"{line}\n" for line in lines).encode())
        return str(folder)


def _text(value: object) -> object:
    return json.dumps(value) if isinstance(value, dict | list) else "" if value is None else value
