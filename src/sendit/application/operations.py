"""Every request a coordinator answers, whoever asks and however it arrives.

The command line, the web API and the MCP server all go through `Service.call`, so a rule
checked here holds everywhere.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from ..domain.access import Grant, Power
from ..domain.ledger import SYSTEM, EntryType
from ..domain.primitives import tuples
from ..domain.study import Mode
from .coordinator import RefusedError
from .files_view import collect_files_for_states, list_run_files, reusable_jobs
from .gpu_catalog import find_gpu_alternatives, query_offers
from .metrics_view import build_metrics_view
from .reaper import Reaper, provider_key
from .run_views import (
    build_job_detail,
    build_machines,
    build_overview,
    entries_view,
    hello_view,
    logs_view,
    runs_view,
    status_view,
    trials_view,
)
from .submission import Submission

if TYPE_CHECKING:
    from ..domain.target import Target
    from ..ports.nodes import AllocationPort
    from ..ports.statistics import StatisticsPort
    from .coordinator import Coordinator
    from .state import RunState

API_VERSION = 1

type Handler = Callable[[Service, Grant, dict[str, Any]], Any]


class ForbiddenError(PermissionError):
    """The token does not allow this."""


@dataclass(frozen=True)
class Operation:
    """One request: what it needs and what it does."""

    name: str
    power: Power
    handler: Handler
    summary: str


OPERATIONS: dict[str, Operation] = {}


def operation(name: str, power: Power) -> Callable[[Handler], Handler]:
    """Register a request under a name."""

    def register(handler: Handler) -> Handler:
        summary = (handler.__doc__ or "").strip().splitlines()[0]
        OPERATIONS[name] = Operation(name, power, handler, summary)
        return handler

    return register


@dataclass
class Service:
    """Answers requests on behalf of one coordinator."""

    coordinator: Coordinator
    targets: Mapping[str, Target] = field(default_factory=dict)
    others: Callable[[], Mapping[str, AllocationPort]] = dict
    warnings: tuple[str, ...] = ()
    about: dict[str, Any] = field(default_factory=dict)
    stop: Callable[[str], None] = lambda reason: None
    unreachable: Callable[[], Mapping[str, str]] = dict
    copy: Callable[[], int] | None = None
    find_test: Callable[[str], StatisticsPort] | None = None
    refresh_env: Callable[[Mapping[str, str]], list[str]] | None = None
    grants: dict[str, Grant] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Read which tokens exist from the ledger."""
        self.ledger = self.coordinator.tools.ledger
        self.blobs = self.coordinator.tools.blobs
        self.clock = self.coordinator.tools.clock
        self.reaper = Reaper(self.ledger, self.coordinator.settings.owner)
        types = [EntryType.TOKEN_CREATED, EntryType.TOKEN_REVOKED]
        for entry in self.ledger.entries(types=types):
            if entry.type is EntryType.TOKEN_CREATED:
                grant = Grant.model_validate(tuples(entry.data))
                self.grants[grant.token or ""] = grant
            else:
                self.grants.pop(entry.data["token"], None)

    # Who is asking

    def who(self, token: str) -> Grant | None:
        """Return what a token allows, or nothing for an unknown or expired one."""
        grant = self.grants.get(hashlib.sha256(token.encode()).hexdigest())
        if grant is None or (grant.expires is not None and grant.expires < self.clock()):
            return None
        return grant

    def add_grant(self, grant: Grant, by: Grant | None = None, token: str | None = None) -> str:
        """Create a token and return it. It is shown once and never stored."""
        value = token or f"sendit_{secrets.token_urlsafe(32)}"
        digest = hashlib.sha256(value.encode()).hexdigest()
        if digest not in self.grants:
            grant = grant.model_copy(update={"token": digest})
            data = grant.model_dump(mode="json")
            self.ledger.append(EntryType.TOKEN_CREATED, data, actor=by.actor if by else SYSTEM)
            self.grants[digest] = grant
        return value

    def refuse(self, who: Grant, what: str, needs: str, study: str = "") -> ForbiddenError:
        """Write down a refused request and return the error to raise."""
        self.ledger.append(
            EntryType.REFUSED, {"what": what, "needs": needs}, study=study, actor=who.actor
        )
        kind = "an agent" if who.kind == "agent" else "this token"
        return ForbiddenError(f"{kind} may not {what}. It needs the '{needs}' permission")

    def need(self, who: Grant, power: Power, what: str, study: str = "") -> None:
        """Check one permission.

        Raises:
            ForbiddenError: If the token does not have it. The attempt is recorded.
        """
        if power not in who.powers:
            raise self.refuse(who, what, power.value, study)

    def test(self, name: str) -> StatisticsPort:
        """Return a statistical test by the name a claim uses."""
        if self.find_test is None:
            raise RefusedError("this coordinator has no statistics")
        return self.find_test(name)

    # Answering

    def call(self, who: Grant, name: str, args: dict[str, Any]) -> Any:
        """Check permission, then do what was asked.

        Raises:
            RefusedError: If the request is unknown or breaks a rule.
            ForbiddenError: If the token does not allow it.
        """
        found = OPERATIONS.get(name)
        if found is None:
            raise RefusedError(f"this coordinator does not know the request {name!r}")
        self.need(who, found.power, name.replace("_", " "), self._study(args))
        try:
            return found.handler(self, who, args)
        except KeyError as exc:
            raise RefusedError(f"{name} needs {exc.args[0]!r}") from exc
        except ValidationError as exc:
            raise RefusedError(explain(exc)) from exc

    def _study(self, args: Mapping[str, Any]) -> str:
        """Find which study a request is about, so a refusal lands in its history."""
        if isinstance(args.get("study"), str):
            return args["study"]
        run = self.coordinator.runs.get(str(args.get("run", "")))
        return run.document.study.name if run else ""

    def run(self, run_id: str) -> RunState:
        """Return a run by its ID, or the newest one.

        Raises:
            RefusedError: If there is no such run.
        """
        runs = self.coordinator.runs
        if run_id in ("", "latest") and runs:
            return next(reversed(runs.values()))
        if run_id not in runs:
            raise RefusedError(f"there is no run {run_id!r}" if run_id else "there are no runs yet")
        return runs[run_id]

    def providers(self) -> dict[str, AllocationPort]:
        """Return every account this coordinator has used or can reach."""
        found = dict(self.others())
        for run in self.coordinator.runs.values():
            key = provider_key(run.target)
            if key not in found:
                found[key] = self.coordinator.tools.provider(run.target)
        return found

    def committed_usd(self, who: Grant) -> float:
        """Return what a token has spent, plus what its active runs may still spend."""
        total = 0.0
        for run in self.coordinator.runs.values():
            if run.submission.actor.token != who.actor.token:
                continue
            total += _ceiling(run.submission) if run.active else run.spent(self.clock())
        return total

    def need_budget(self, who: Grant, submission: Submission) -> None:
        """Check a token's spending limit against what a run may cost.

        Raises:
            ForbiddenError: If the total could go over. The attempt is recorded.
        """
        if who.max_usd is None:
            return
        total = self.committed_usd(who) + _ceiling(submission)
        if total > who.max_usd + 1e-9:
            what = f"spend ${total:.2f} in total. Its limit is ${who.max_usd:.2f}"
            study = submission.document.study.name
            raise self.refuse(who, what, "higher max_usd", study)


def _ceiling(submission: Submission) -> float:
    lease = submission.target.lease
    if lease is None:
        return 0.0
    return min(lease.max_budget_usd, submission.max_usd or lease.max_budget_usd)


def explain(error: ValidationError) -> str:
    """Turn a list of field errors into short sentences."""
    parts = []
    for item in error.errors()[:5]:
        where = ".".join(str(part) for part in item["loc"])
        text = item["msg"].removeprefix("Value error, ")
        parts.append(f"{where}: {text}" if where else text)
    return "; ".join(parts)


# Looking


@operation("hello", Power.READ)
def _hello(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Say what this coordinator is and what the caller may do."""
    del args
    return hello_view(
        api_version=API_VERSION,
        owner=service.coordinator.settings.owner,
        who=who,
        targets=service.targets,
        store_folder=service.blobs.local_root,
        warnings=service.warnings,
        about=service.about,
    )


@operation("runs", Power.READ)
def _runs(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List runs, newest first, with optional filtering and pagination."""
    del who
    now, coordinator = service.clock(), service.coordinator
    with coordinator.lock:
        return runs_view(
            list(coordinator.runs.values()),
            now=now,
            limit=int(args.get("limit", 20)),
            note_for=coordinator.note,
            study=args.get("study"),
            status=args.get("status"),
            mode=args.get("mode"),
            q=args.get("q"),
            offset=int(args.get("offset", 0)),
            paged=bool(args.get("paged", False)),
        )


@operation("overview", Power.READ)
def _overview(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return lightweight workspace KPIs, active runs, alerts, and paginated cross-run jobs."""
    del who
    now, coordinator = service.clock(), service.coordinator
    with coordinator.lock:
        runs = list(coordinator.runs.values())
        return build_overview(
            runs,
            coordinator.note,
            now,
            status=args.get("status"),
            stage=args.get("stage"),
            study=args.get("study"),
            q=args.get("q"),
            alerts_only=bool(args.get("alerts_only", False)),
            limit=int(args.get("limit", 50)),
            offset=int(args.get("offset", 0)),
        )


@operation("machines", Power.READ)
def _machines(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return paginated fleet history and cost-efficiency totals across runs."""
    del who
    now, coordinator = service.clock(), service.coordinator
    with coordinator.lock:
        runs = list(coordinator.runs.values())
        return build_machines(
            runs,
            now,
            active_only=bool(args.get("active_only", False)),
            no_stock=bool(args.get("no_stock", False)),
            limit=int(args.get("limit", 100)),
            offset=int(args.get("offset", 0)),
        )


@operation("status", Power.READ)
def _status(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Show one run with its jobs and machines."""
    del who
    with service.coordinator.lock:
        run = service.run(args.get("run", ""))
        view = status_view(run, now=service.clock(), note=service.coordinator.note(run.id))
    names = run.document.secrets.names if run.active else ()
    known = service.coordinator.tools.vault.get(run.id, names)
    return {**view, "missing_secrets": [name for name in names if name not in known]}


@operation("logs", Power.READ)
def _logs(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return log text after a position, or a bounded tail/offset page for one job or run."""
    del who
    run = service.run(args.get("run", ""))
    job_id = find_job(run, args["job"]) if args.get("job") else None
    after = args.get("after", 0)
    rows = service.ledger.read_log(run.id, job_id, after)
    return logs_view(
        run,
        rows,
        job_id=job_id,
        after=after,
        tail=args.get("tail"),
        offset=args.get("offset"),
        max_bytes=int(args.get("max_bytes", 262_144)),
    )


@operation("metrics", Power.READ)
def _metrics_op(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Inspect live or finished metric series, respecting confirm anti-peeking."""
    del who
    wanted_metrics = set(args.get("metrics") or ())
    wanted_group = args.get("group")
    wanted_arm = args.get("arm")
    wanted_seed = args.get("seed")
    full = bool(args.get("full", False))
    max_points = int(args["max_points"]) if args.get("max_points") is not None else None
    now = service.clock()
    with service.coordinator.lock:
        run = service.run(args.get("run", ""))
        only_job = find_job(run, args["job"]) if args.get("job") else None
        hidden = run_hides(run)
        states = [
            state
            for state in run.jobs.values()
            if (only_job is None or state.job.id == only_job)
            and (wanted_arm is None or state.job.arm == wanted_arm)
            and (wanted_seed is None or state.job.seed == wanted_seed)
        ]

    return build_metrics_view(
        run,
        states,
        blobs=service.blobs,
        ledger=service.ledger,
        now=now,
        hidden=hidden,
        wanted_metrics=wanted_metrics,
        wanted_group=wanted_group,
        full=full,
        max_points=max_points,
    )


def find_job(run: RunState, text: str) -> str:
    """Find a job by its key or the start of its ID.

    Raises:
        RefusedError: If none or several match.
    """
    exact = [s.job.id for s in run.jobs.values() if text in (s.job.key, s.job.id)]
    near = exact or [s.job.id for s in run.jobs.values() if s.job.id.startswith(text)]
    if len(near) != 1:
        raise RefusedError(f"{'several jobs match' if near else 'there is no job'} {text!r}")
    return near[0]


@operation("entries", Power.READ)
def _entries(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return ledger entries, the permanent record behind every report."""
    del who
    return entries_view(
        service.ledger,
        service.coordinator.runs.values(),
        study=args.get("study"),
        run_id=args.get("run"),
        after=args.get("after", 0),
        limit=args.get("limit", 1000),
    )


def run_hides(run: RunState) -> bool:
    """Whether a run's scores must not be shown yet."""
    return run.mode is Mode.CONFIRM and run.active and not run.peeked


@operation("trials", Power.READ)
def _trials(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List a search's trials, best first."""
    del who
    with service.coordinator.lock:
        run = service.run(args.get("run", ""))
        return trials_view(run)


# Files


@operation("missing", Power.RUN)
def _missing(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Say which files the store does not have."""
    del who
    return [name for name in args["names"] if not service.blobs.has(name)]


@operation("upload", Power.RUN)
def _upload(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Give a short-lived link to upload one file, if the store has links."""
    del who
    if args["size"] > service.blobs.largest_file:
        limit = service.blobs.largest_file // 1024**3
        raise RefusedError(f"the store takes files up to {limit} GB")
    return {"link": service.blobs.upload_link(args["sha256"], args["size"])}


@operation("download", Power.READ)
def _download(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Give a short-lived link to download one file, if the store has links."""
    del who
    if not service.blobs.has(args["sha256"]):
        raise RefusedError("the store does not have this file")
    return {"link": service.blobs.download_link(args["sha256"])}


@operation("reusable", Power.READ)
def _reusable(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Say which jobs already have a saved result."""
    del who
    return reusable_jobs(service.blobs, args["mode"], args["ids"])


# Running


@operation("offers", Power.READ)
def _offers(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Look up price, stock and safety timers for a target."""
    del who
    return query_offers(args["target"], service.coordinator.tools.provider)


@operation("gpu_alternatives", Power.READ)
def _gpu_alternatives(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Find cheaper, currently in-stock GPUs on the same provider that fit a VRAM/CUDA floor."""
    del who
    max_hourly_usd = args.get("max_hourly_usd")
    alternatives = find_gpu_alternatives(
        args["target"],
        service.coordinator.tools.provider,
        min_vram_gb=float(args.get("min_vram_gb") or 0.0),
        max_hourly_usd=float(max_hourly_usd) if max_hourly_usd is not None else None,
        min_cuda_raw=args.get("min_cuda"),
    )
    return {"alternatives": alternatives}


@operation("submit", Power.RUN)
def _submit(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Start a run. The same request ID always gives the same run."""
    submission = Submission.model_validate(tuples(args["submission"]))
    submission = submission.model_copy(update={"actor": who.actor})
    study = submission.document.study.name
    known = {run.submission.request_id: run.id for run in service.coordinator.runs.values()}
    if submission.request_id in known:
        return {"run": known[submission.request_id], "new": False}
    if submission.mode is Mode.CONFIRM:
        service.need(who, Power.CONFIRM, "start a confirm run", study)
    given = args.get("secrets") or {}
    if missing := [name for name in submission.document.secrets.names if name not in given]:
        raise RefusedError(f"the study needs these secrets: {', '.join(missing)}")
    for check in SUBMIT_CHECKS:
        submission = check(service, who, submission)
    service.need_budget(who, submission)
    run_id = service.coordinator.submit(submission, given)
    return {"run": run_id, "new": True}


SUBMIT_CHECKS: list[Callable[[Service, Grant, Submission], Submission]] = []


@operation("secrets", Power.RUN)
def _secrets(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Send a run's secret values again after the coordinator restarted."""
    del who
    run = service.run(args["run"])
    names = set(run.document.secrets.names)
    values = {name: value for name, value in args["values"].items() if name in names}
    service.coordinator.give_secrets(run.id, values)
    return {"given": sorted(values)}


@operation("cancel", Power.RUN)
def _cancel(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Stop a run, or some of its jobs. Finished results stay."""
    run = service.run(args["run"])
    jobs = [find_job(run, text) for text in args.get("jobs", [])]
    if run.active:
        reason = args.get("reason") or f"cancelled by {who.name}"
        service.coordinator.cancel(run.id, jobs, reason, who.actor)
    return {"run": run.id, "active": run.active}


@operation("check_connections", Power.READ)
def _check_connections(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Try the store and every configured provider, and name what fails."""
    del who, args
    found: list[dict[str, Any]] = []

    def attempt(name: str, work: Callable[[], str]) -> None:
        try:
            found.append({"name": name, "ok": True, "detail": work()})
        except Exception as exc:
            found.append({"name": name, "ok": False, "detail": str(exc) or type(exc).__name__})

    def store() -> str:
        mark = secrets.token_hex(8)
        name, blobs = f"doctor/{mark}", service.blobs
        blobs.put_record(name, b"1", only_if_absent=True)
        if blobs.put_record(name, b"2", only_if_absent=True) or blobs.get_record(name) != b"1":
            raise RefusedError(
                "this store ignores 'If-None-Match', so two coordinators could overwrite "
                "each other's results. Use a store that supports conditional writes"
            )
        return "reads, writes and keeps the first write"

    attempt("store", store)
    prefix = f"sendit-{service.coordinator.settings.owner}-"
    for name, provider in service.providers().items():
        attempt(name, lambda p=provider: f"{len(p.list_owned(prefix))} machines of ours running")
    for name, problem in service.unreachable().items():
        found.append({"name": name, "ok": False, "detail": problem})
    return found


@operation("strays", Power.READ)
def _strays(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List machines that are running for no reason."""
    del who, args
    providers = service.providers()
    strays, problems = service.reaper.look(providers, _snapshot(service))
    return {"strays": [stray.view() for stray in strays], "problems": problems}


@operation("reap", Power.RUN)
def _reap(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Release machines that are running for no reason."""
    wanted = set(args["names"])
    providers = service.providers()
    strays, problems = service.reaper.look(providers, _snapshot(service))
    chosen = [stray for stray in strays if stray.report.name in wanted]
    released = service.reaper.release(providers, chosen, who.actor)
    return {"released": [stray.view() for stray in released], "problems": problems}


def _snapshot(service: Service) -> list[RunState]:
    with service.coordinator.lock:
        return list(service.coordinator.runs.values())


@operation("files", Power.READ)
def _files(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List saved output files, result records, and checkpoints for a run (read-only)."""
    del who
    with service.coordinator.lock:
        run = service.run(args.get("run", ""))
        if run_hides(run):
            raise RefusedError(
                f"run {run.id} is still going, and its scores and outputs stay hidden until every "
                "job finishes. Look early with: sendit status --peek"
            )
        only_job = find_job(run, args["job"]) if args.get("job") else None
        states = [
            state
            for state in run.jobs.values()
            if only_job is None or state.job.id == only_job
        ]

    return list_run_files(run, states, service.blobs)


@operation("job_detail", Power.READ)
def _job_detail(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Return full inspector detail for a single job, respecting confirm anti-peeking."""
    max_points = max(10, min(int(args.get("max_points", 500)), 2000))
    now = service.clock()
    with service.coordinator.lock:
        run = service.run(args.get("run", ""))
        job_id = find_job(run, args["job"])
        state = run.jobs[job_id]
        hidden = run_hides(run)
        note = service.coordinator.note(run.id)

    metrics_payload = _metrics_op(
        service,
        who,
        {"run": run.id, "job": state.job.id, "full": True, "max_points": max_points},
    )
    files = [] if hidden else collect_files_for_states([state], service.blobs)
    return build_job_detail(
        run,
        state,
        now,
        note,
        series=metrics_payload["series"],
        files=files,
        files_hidden=hidden,
    )


@operation("refresh_env", Power.ADMIN)
def _refresh_env(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Refresh allowed provider/store env vars in memory on a local coordinator."""
    del who
    if service.refresh_env is None:
        return {"updated": []}
    values = args.get("values")
    if not isinstance(values, dict):
        raise RefusedError("refresh_env needs a dict of values")
    return {"updated": service.refresh_env(values)}


@operation("stop_if_idle", Power.ADMIN)
def _stop_if_idle(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Stop this coordinator unless a run still needs it."""
    del who, args
    idle = not any(run.active for run in service.coordinator.runs.values())
    if idle:
        service.stop("asked to stop")
    return {"stopping": idle}


@operation("hand_over", Power.ADMIN)
def _hand_over(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Copy everything to the store and stop, so another coordinator can continue."""
    del who, args
    if service.copy is None:
        raise RefusedError(
            "this coordinator keeps its ledger only on its own disk. Add a [store] to "
            "sendit.toml, so another one can continue from there"
        )
    entries = service.copy()
    service.stop("another coordinator takes over")
    return {"entries": entries}


@operation("stop", Power.ADMIN)
def _stop(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Stop this coordinator. Active runs keep it alive unless `force` is set."""
    del who
    active = [run.id for run in service.coordinator.runs.values() if run.active]
    if active and not args.get("force"):
        raise RefusedError(
            f"these runs still need a coordinator: {', '.join(active)}. Finish or cancel them "
            "first, or move the coordinator"
        )
    if service.copy is not None:
        service.copy()
    service.stop("asked to stop")
    return {"active": active}


# Tokens


@operation("token_create", Power.ADMIN)
def _token_create(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Create a token for a person, a program or an AI agent."""
    grant = Grant.model_validate(tuples(args["grant"]))
    return {"token": service.add_grant(grant, by=who), "name": grant.name}


@operation("token_list", Power.ADMIN)
def _token_list(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """List tokens by name, without their values."""
    del who, args
    return [
        {
            **grant.model_dump(mode="json", exclude={"token"}),
            "id": digest[:12],
            "committed_usd": round(service.committed_usd(grant), 2),
        }
        for digest, grant in service.grants.items()
    ]


@operation("token_revoke", Power.ADMIN)
def _token_revoke(service: Service, who: Grant, args: dict[str, Any]) -> Any:
    """Stop a token from working, now."""
    found = [digest for digest in service.grants if digest.startswith(args["id"])]
    if len(found) != 1:
        raise RefusedError(f"no single token has the ID {args['id']!r}")
    service.ledger.append(EntryType.TOKEN_REVOKED, {"token": found[0]}, actor=who.actor)
    name = service.grants.pop(found[0]).name
    return {"revoked": name}
