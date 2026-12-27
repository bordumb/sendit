"""Frozen plans: what was decided before the results, and how to tell when it changed."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import Field

from ..domain.jobs import BlobRef, Job, JobKind, Software
from ..domain.ledger import Actor
from ..domain.primitives import DomainModel, Sha256, canonical_digest, plain, tuples
from ..domain.study import StudyDocument
from .compiler import AUDIT_STAGE, DataPieces, Facts, repeat_job
from .submission import EnvironmentBuild

ID_LENGTH = 12
# These parts of a study file cannot change what a confirm run computes or claims.
_FREE = ("practice", "controls", "anchor", "audit")


class Pick(DomainModel):
    """The settings one arm uses, and the effort that went into finding them."""

    params: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    trials: int = 0
    gpu_seconds: float = 0.0
    how: str


class Outlook(DomainModel):
    """What a claim's comparison can and cannot detect."""

    claim: str
    pairs: int
    level: float
    noise: float | None = None
    noise_pairs: int = 0
    odds: float | None = None
    recommended: int | None = None
    fewest_possible: int


class FrozenPlan(DomainModel):
    """Everything a confirm run may do, fixed in advance."""

    study: str
    source: StudyDocument
    document: StudyDocument
    seeds: tuple[int, ...]
    jobs: tuple[Job, ...]
    code: dict[Sha256, BlobRef] = Field(default_factory=dict)
    environment: EnvironmentBuild | None = None
    software: dict[str, Software]
    data: dict[str, dict[str, tuple[str, int]]] = Field(default_factory=dict)
    picks: dict[str, Pick] = Field(default_factory=dict)
    outlook: tuple[Outlook, ...] = ()
    amends: str | None = None
    reason: str = ""
    drafted_by: Actor

    @property
    def id(self) -> str:
        """A short name that covers the whole plan."""
        return self.digest()[:ID_LENGTH]

    def digest(self) -> str:
        """Return the hash that a timestamp service signs."""
        return canonical_digest(self.model_dump(mode="json"))

    def changes_since(self, earlier: FrozenPlan) -> list[str]:
        """List what differs from the plan this one replaces."""
        return compare(
            earlier.source, earlier.software, earlier.data, self.source, self.software, self.data
        )

    def same_test(self, earlier: FrozenPlan) -> bool:
        """Whether an amendment left every job and every claim as it was."""
        mine, theirs = ({job.id for job in plan.jobs} for plan in (self, earlier))
        return mine == theirs and self.document.claims == earlier.document.claims


def facts_view(facts: Facts) -> dict[str, Any]:
    """Return file hashes as plain data."""
    return {
        "software": {name: item.model_dump(mode="json") for name, item in facts.software.items()},
        "data": {name: pieces_view(pieces) for name, pieces in facts.data.items()},
    }


def read_facts(raw: Mapping[str, Any]) -> Facts:
    """Read what `facts_view` wrote."""
    data = {name: DataPieces(**tuples(item)) for name, item in raw["data"].items()}
    software = {name: Software.model_validate(tuples(s)) for name, s in raw["software"].items()}
    return Facts(software=software, data=data)


def pieces_view(pieces: Any) -> dict[str, tuple[str, int]]:
    """Return a dataset's hashes as plain data."""
    found = {name: getattr(pieces, name) for name in ("whole", "inputs", "labels")}
    return {name: value for name, value in found.items() if value is not None}


def compare(
    old: StudyDocument,
    old_software: Mapping[str, Software],
    old_data: Mapping[str, Mapping[str, tuple[str, int]]],
    new: StudyDocument,
    new_software: Mapping[str, Software],
    new_data: Mapping[str, Mapping[str, tuple[str, int]]],
) -> list[str]:
    """Describe every difference that could change the result or the claim."""
    found: list[str] = []

    def shown(value: Any) -> str:
        return "nothing" if value is None else json.dumps(plain(value))

    def walk(where: str, a: Any, b: Any) -> None:
        if a == b:
            return
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            for key in sorted({*a, *b}):
                walk(f"{where}.{key}" if where else str(key), a.get(key), b.get(key))
        elif _named(a) and _named(b):
            walk(where, {i["name"]: i for i in a}, {i["name"]: i for i in b})
        else:
            found.append(f"{where}: {shown(a)} → {shown(b)}")

    documents = []
    for document in (old, new):
        raw = document.model_dump(mode="json")
        for name in _FREE:
            raw.pop(name)
        raw["study"].pop("description")
        documents.append(raw)
    walk("", *documents)
    for name in sorted({*old_software, *new_software}):
        a, b = old_software.get(name), new_software.get(name)
        if a is None or b is None or name == AUDIT_STAGE:
            continue
        if a.code != b.code:
            found.append(f"code of {name}: {a.code[:12]} → {b.code[:12]}")
        if a.environment != b.environment:
            found.append(f"environment of {name}: {a.environment[:12]} → {b.environment[:12]}")
    for name in sorted({*old_data} & {*new_data}):
        if {k: v[0] for k, v in old_data[name].items()} != {
            k: v[0] for k, v in new_data[name].items()
        }:
            found.append(f"data {name}: the file changed")
    return found


def _named(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, Mapping) and "name" in item for item in value)
    )


def draw_seeds(
    count: int, used: set[int], draw: Callable[[int], int], keep: Sequence[int] = ()
) -> tuple[int, ...]:
    """Draw seeds nobody has tried, keeping those an earlier version already drew."""
    found = list(keep[:count])
    taken = {*used, *found}
    while len(found) < count:
        seed = draw(1_000_000_000)
        if seed not in taken:
            found.append(seed)
            taken.add(seed)
    return tuple(found)


def repeats(jobs: Sequence[Job], count: int) -> list[Job]:
    """Copy whole partitions, from first stage to score, to measure hidden randomness."""
    groups: dict[tuple[Any, ...], list[Job]] = {}
    for job in jobs:
        if job.arm is not None and job.kind is not JobKind.REPEAT:
            groups.setdefault((job.seed, job.arm), []).append(job)
    # The order depends on the plan alone, so nobody picks which jobs are repeated.
    chosen = sorted(groups, key=lambda key: canonical_digest(list(key)))[:count]
    return [copy for key in chosen for copy in repeat_all(groups[key])]


def repeat_all(jobs: Sequence[Job]) -> list[Job]:
    """Copy linked jobs so that each copy depends on the copies before it."""
    copies: dict[str, Job] = {}
    for job in jobs:
        parents = tuple(
            parent.model_copy(
                update={"job_id": copies[parent.job_id].id, "key": copies[parent.job_id].key}
            )
            if parent.job_id in copies
            else parent
            for parent in job.parents
        )
        copies[job.id] = repeat_job(job.model_copy(update={"parents": parents}))
    return list(copies.values())
