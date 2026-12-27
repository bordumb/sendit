"""Copying finished work to an experiment tracker. The ledger stays the real record."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Point:
    """Numbers a job logged at one step."""

    step: int
    time: float
    values: Mapping[str, float]


@dataclass(frozen=True)
class TrackedJob:
    """One job as a tracker sees it."""

    id: str
    key: str
    status: str
    params: Mapping[str, Any]
    values: Mapping[str, float]
    points: Sequence[Point]
    tags: Mapping[str, str]
    started: float | None = None
    ended: float | None = None


@dataclass(frozen=True)
class TrackedRun:
    """One run with all of its jobs, failed ones included."""

    run: str
    study: str
    mode: str
    outcome: str
    jobs: Sequence[TrackedJob] = field(default_factory=tuple)


class TrackerError(RuntimeError):
    """The tracker refused, or is not installed."""


class TrackerPort(Protocol):
    """Sends a run somewhere. Sending the same run twice must not create copies."""

    def send(self, run: TrackedRun) -> str:
        """Send every job, and say where to look.

        Raises:
            TrackerError: If something could not be sent.
        """
        ...
