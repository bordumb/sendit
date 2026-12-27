"""Read-only coordinator response builders for runs, status, logs, entries, and trials."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..domain.ledger import EntryType
from ..domain.wire import PROTOCOL
from .searching import trial_table
from .views import run_detail, run_summary, scores_hidden, visible_live, visible_text

if TYPE_CHECKING:
    from ..domain.access import Grant
    from ..domain.target import Target
    from ..ports.ledger import LedgerPort
    from .state import RunState

__all__ = [
    "entries_view",
    "hello_view",
    "logs_view",
    "runs_view",
    "status_view",
    "trials_view",
]

_TELLING = (
    EntryType.JOB_DONE,
    EntryType.JOB_REUSED,
    EntryType.RANK_DONE,
    EntryType.METRICS,
    EntryType.NONDETERMINISM,
)


def hello_view(
    *,
    api_version: int,
    owner: str,
    who: Grant,
    targets: Mapping[str, Target],
    store_folder: Path | None,
    warnings: Sequence[str],
    about: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the coordinator handshake payload describing capabilities and caller permissions."""
    return {
        "api": api_version,
        "agent_protocol": PROTOCOL,
        "owner": owner,
        "you": who.model_dump(mode="json", exclude={"token"}),
        "powers": sorted(power.value for power in who.powers),
        "targets": {name: t.model_dump(mode="json") for name, t in targets.items()},
        "store_folder": str(store_folder) if store_folder else None,
        "warnings": list(warnings),
        **about,
    }


def runs_view(
    runs: Sequence[RunState],
    *,
    now: float,
    limit: int,
    note_for: Callable[[str], str],
) -> list[dict[str, Any]]:
    """Build summary entries for the newest runs up to `limit`."""
    newest = list(reversed(runs))[:limit]
    return [run_summary(run, now, note_for(run.id)) for run in newest]


def status_view(run: RunState, *, now: float, note: str) -> dict[str, Any]:
    """Build the detailed status payload for one run."""
    return run_detail(run, now, note)


def logs_view(
    run: RunState,
    rows: Sequence[tuple[int, str, int, str]],
    *,
    job_id: str | None,
    after: int,
) -> dict[str, Any]:
    """Build the filtered log lines and live events payload for a run or job."""
    keys = {state.job.id: state for state in run.jobs.values()}
    return {
        "run": run.id,
        "after": rows[-1][0] if rows else after,
        "active": run.active,
        "lines": [
            {
                "job": keys[job].job.key if job in keys else job[:12],
                "attempt": attempt,
                "text": visible_text(run, keys.get(job), text),
            }
            for _, job, attempt, text in rows
        ],
        "events": [
            {"job": state.job.key, **ev}
            for state in run.jobs.values()
            if job_id is None or state.job.id == job_id
            for ev in visible_live(run, state).get("events", ())
        ],
    }


def entries_view(
    ledger: LedgerPort,
    runs: Iterable[RunState],
    *,
    study: str | None = None,
    run_id: str | None = None,
    after: int = 0,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Build ledger entries while redacting score-bearing events for active confirm runs."""
    hidden = {run.id for run in runs if scores_hidden(run)}
    found: list[dict[str, Any]] = []
    for entry in ledger.entries(study=study, run=run_id, after=after):
        raw = entry.model_dump(mode="json")
        if entry.run in hidden and entry.type in _TELLING:
            raw["data"] = {"hidden": True}
        found.append(raw)
        if len(found) >= limit:
            break
    return found


def trials_view(run: RunState) -> dict[str, Any]:
    """Build the ranked trial table payload for a run."""
    return {"run": run.id, "active": run.active, "trials": trial_table(run)}
