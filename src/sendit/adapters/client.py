"""What a person or program does with a study: look at the plan, run it, watch it.

This is also the Python interface: `from sendit import Client`.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from ..application.compiler import DataPieces, Selection
from ..application.forecast import Forecast, forecast
from ..application.planning import build_submission
from ..application.submission import Submission
from ..domain.jobs import Job
from ..domain.ledger import Actor
from ..domain.placement import NodeShape
from ..domain.primitives import format_duration, tuples
from ..domain.study import Mode, StudyDocument
from ..domain.target import Target
from .config import ConfigError, Settings, load_settings, load_study, load_target
from .connect import Connection, connect
from .images import find_digest, pinned


class NotReadyError(ValueError):
    """The plan has problems that must be fixed before it can run."""

    def __init__(self, problems: list[str]) -> None:
        """Keep every problem, not only the first."""
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Study:
    """A study file and the folder its paths start from."""

    path: Path
    root: Path
    document: StudyDocument

    @classmethod
    def load(cls, path: Path | str) -> Self:
        """Read a study file."""
        path = Path(path).resolve()
        return cls(path, path.parent, load_study(path))


@dataclass
class Report:
    """What a run would do, before anything is spent."""

    submission: Submission
    done: list[str]
    forecast: Forecast
    offers: dict[str, Any]
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def paid(self) -> bool:
        """Whether this target costs money."""
        return self.offers["protections"]["paid"]

    @property
    def ceiling_usd(self) -> float:
        """The most this run can cost."""
        lease = self.submission.target.lease
        if lease is None:
            return 0.0
        cap = min(lease.max_budget_usd, self.submission.max_usd or lease.max_budget_usd)
        if lease.renew:
            return cap
        once = self.forecast.machines * lease.hourly(self.forecast.gpus) * lease.length / 3600
        return min(cap, once)

    def lines(self) -> list[tuple[str, str]]:
        """Return the plan as short labelled lines."""
        plan, target, lease = self.submission.plan, self.submission.target, None
        lease = target.lease
        found: list[tuple[str, str]] = [("Study", self.submission.document.study.name)]
        found.append(("Mode", self.submission.mode.value))
        node, cast = target.node, self.forecast
        gpus = f"{cast.gpus} {node.gpu or 'GPU'}" if cast.gpus else node.size or "CPU only"
        size = f" ({node.gpu_memory_gb:g} GB)" if cast.gpus and node.gpu_memory_gb else ""
        where = "this computer" if target.backend == "local" else target.backend.capitalize()
        found.append(("Machines", f"{cast.machines} × {gpus}{size} on {where}"))
        if target.total_gpus:
            found.append(("Shapes", self._shapes()))
        stages: dict[str, int] = {}
        for job in plan.jobs:
            stages[job.stage] = stages.get(job.stage, 0) + 1
        parts = ", ".join(f"{count} {name}" for name, count in stages.items())
        found.append(("Jobs", f"{len(plan.jobs)} total: {parts}"))
        left = len(plan.jobs) - len(self.done)
        found.append(("Reuse", f"{len(self.done)} already done, {left} to run"))
        if left and not cast.impossible:
            packing = f"{cast.at_once} at once"
            if cast.per_gpu > 1:
                packing = f"up to {cast.per_gpu} jobs per GPU, {packing}"
            found.append(("Packing", packing))
            text = f"up to {format_duration(cast.seconds)} if every job hits its timeout"
            found.append(("Time", f"{text} (simulated, before retries)"))
        if lease is not None:
            spare = lease.length - cast.seconds
            text = format_duration(lease.length)
            text += ", renews within the budget" if lease.renew else ""
            if not lease.renew and spare >= 0 and left:
                text += f", leaving {format_duration(spare)} spare"
            found.append(("Lease", text))
            budget = f"ceiling ${self.ceiling_usd:.2f} of ${lease.max_budget_usd:.2f} budget"
            found.append(("Cost", budget))
        found.append(("Checkpoints", self._checkpoints()))
        data = {ref.sha256: ref for job in plan.jobs for ref in job.datasets}
        if data:
            sealed = sum(ref.sealed for ref in data.values())
            text = f"{len(data)} files, all match their SHA-256"
            found.append(("Data", text + (f" ({sealed} sealed)" if sealed else "")))
        guard = self.offers["protections"]
        if guard["paid"]:
            timer = "yes" if guard["provider_timer"] else "NO"
            text = f"teardown yes · agent clock yes · provider timer {timer} · reaper yes"
            found.append(("Protections", text))
        return found

    def _shapes(self) -> str:
        parts = []
        for offer in self.offers["offers"]:
            count = (self.submission.target.total_gpus or 0) // max(1, offer["gpus"])
            price = offer["hourly_usd"]
            text = f"{count}×{offer['gpus']} stock {offer['stock']}"
            parts.append(text + (f" ${price * count:.2f}/h" if price is not None else ""))
        return " · ".join(parts) or ", ".join(self.submission.target.shapes)

    def _checkpoints(self) -> str:
        every: dict[str, str] = {}
        for stage in self.submission.document.stages:
            wait = stage.checkpoint_every
            every[stage.name] = f"every {format_duration(wait)}" if wait else ""
        saving = [f"{name} {text}" for name, text in every.items() if text]
        restart = [name for name, text in every.items() if not text]
        text = ", ".join(saving)
        if restart:
            rest = " and ".join(filter(None, [", ".join(restart[:-1]), restart[-1]]))
            verb = "restarts" if len(restart) == 1 else "restart"
            text = ". ".join(filter(None, [text, f"{rest} {verb} from zero"]))
        return text

    def view(self) -> dict[str, Any]:
        """Return the plan as plain data."""
        return {
            "study": self.submission.document.study.name,
            "mode": self.submission.mode.value,
            "jobs": [{"key": j.key, "id": j.id, "stage": j.stage} for j in self._jobs()],
            "done": self.done,
            "machines": self.forecast.machines,
            "gpus_per_machine": self.forecast.gpus,
            "at_once": self.forecast.at_once,
            "seconds": self.forecast.seconds,
            "ceiling_usd": round(self.ceiling_usd, 4),
            "offers": self.offers["offers"],
            "protections": self.offers["protections"],
            "problems": self.problems,
            "warnings": self.warnings,
        }

    def _jobs(self) -> tuple[Job, ...]:
        return self.submission.plan.jobs


class Client:
    """A project's line to its coordinator."""

    def __init__(self, folder: Path | str = ".", settings: Settings | None = None) -> None:
        """Read the settings. Nothing is started until it is needed."""
        self.settings = settings or load_settings(Path(folder))
        self._connection: Connection | None = None

    @property
    def connection(self) -> Connection:
        """The coordinator, connected on first use."""
        if self._connection is None:
            self._connection = connect(self.settings)
        return self._connection

    def call(self, operation: str, **args: Any) -> Any:
        """Ask the coordinator for one operation."""
        return self.connection.api.call(operation, **args)

    def close(self) -> None:
        """Hang up. Runs carry on."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> Self:
        """Use the client in a `with` block."""
        return self

    def __exit__(self, *_: object) -> None:
        """Hang up at the end of the block."""
        self.close()

    # Planning

    def target(self, name: Path | str | None) -> Target:
        """Find a target by file, by name in `targets/`, or among the coordinator's own.

        Raises:
            ConfigError: If there is none.
        """
        if name is None:
            return Target(backend="local")
        near = self.settings.project / "targets" / f"{name}.toml"
        for path in (Path(name), near):
            if path.suffix == ".toml" and path.is_file():
                return load_target(path)
        if str(name) == "local":
            return Target(backend="local")
        known = self.connection.hello["targets"]
        if str(name) in known:
            return Target.parse(known[str(name)])
        raise ConfigError(f"there is no target {str(name)!r}. Looked for {name} and {near}")

    def plan(
        self,
        study: Study,
        target: Target,
        selection: Selection,
        *,
        max_usd: float | None = None,
        request_id: str | None = None,
        **more: Any,
    ) -> Report:
        """Work out what a run would do. Spends nothing."""
        submission = build_submission(
            study.document,
            study.root,
            target,
            selection,
            blobs=self.connection.files,
            python=self.python(target),
            actor=Actor(name=self.connection.hello["you"]["name"]),
            request_id=request_id or uuid.uuid4().hex,
            max_usd=max_usd,
            sealed=self.sealed(study.document),
            **more,
        )
        return self.report(submission)

    def report(self, submission: Submission) -> Report:
        """Check a submission against stock, prices, time and budget."""
        target, jobs = submission.target, submission.plan.jobs
        fresh = submission.purpose == "smoke"
        ids = [job.id for job in jobs]
        done = [] if fresh else self.call("reusable", ids=ids, mode=submission.mode.value)
        offers = self.call("offers", target=target.model_dump(mode="json"))
        size, here = self._size(target, offers)
        cast = forecast(jobs, target, done=set(done), gpus=size, here=here)
        report = Report(submission, done, cast, offers)
        self._judge(report)
        return report

    @staticmethod
    def _size(target: Target, offers: Mapping[str, Any]) -> tuple[int, NodeShape | None]:
        """Pick the size the coordinator would rent first."""
        for offer in offers["offers"]:
            if offer["shape"] is not None:
                shape = NodeShape.model_validate(offer["shape"])
                return shape.gpus, shape
        in_stock = [o["gpus"] for o in offers["offers"] if o["stock"] != "none"]
        return next((s for s in target.sizes if s in in_stock), target.sizes[0]), None

    def _judge(self, report: Report) -> None:
        submission, cast = report.submission, report.forecast
        target, lease = submission.target, submission.target.lease
        problems, warnings = report.problems, report.warnings
        if cast.impossible:
            names = ", ".join(cast.impossible[:3])
            more = f" and {len(cast.impossible) - 3} more" if len(cast.impossible) > 3 else ""
            problems.append(f"these jobs cannot fit on any machine: {names}{more}")
        if report.paid and lease is None:
            problems.append("this target costs money, so it needs a [lease] with a budget")
        if lease is not None and not lease.renew and cast.seconds > lease.length:
            problems.append(
                f"jobs may need {format_duration(cast.seconds)}, but the lease ends after "
                f"{format_duration(lease.length)} and cannot renew. Lengthen the lease, set "
                "renew = true, add machines or lower the timeouts"
            )
        image = submission.document.environment.image
        if image and not pinned(image) and submission.mode is not Mode.PRACTICE:
            exact = find_digest(image)
            fix = f'Use image = "{exact}"' if exact else "Name it by digest: image@sha256:…"
            problems.append(f"the image tag {image} can change under you. {fix}")
        if report.offers["problem"]:
            warnings.append(f"could not look up prices: {report.offers['problem']}")
        stock = [offer["stock"] for offer in report.offers["offers"]]
        if stock and all(level == "none" for level in stock):
            wait = format_duration(target.wait_for_stock)
            warnings.append(f"nothing is in stock right now. The run would wait up to {wait}")
        prices = {o["gpus"]: o["hourly_usd"] for o in report.offers["offers"]}
        for gpus, price in prices.items():
            limit = lease.hourly(gpus) if lease else None
            if price is not None and limit is not None and price > limit + 1e-9:
                warnings.append(
                    f"a machine with {gpus} GPUs costs ${price:.2f} an hour, over your "
                    f"${limit:.2f} limit"
                )
        if report.paid and self.connection.local:
            warnings.append(
                "the coordinator is on this computer: scheduling pauses if it sleeps. "
                "Machines keep working and still stop on time"
            )
        warnings += self.connection.hello["warnings"]

    def plan_confirm(self, study: Study, target: Target, **options: Any) -> Report:
        """Plan the frozen confirm run."""
        raise ConfigError(f"{study.path.name} has no frozen plan. Run: sendit freeze")

    def plan_tuning(self, study: Study, target: Target, **options: Any) -> Report:
        """Plan equal tuning for every arm."""
        raise ConfigError(f"{study.path.name} has no [tuning] table")

    def sealed(self, document: StudyDocument) -> dict[str, DataPieces]:
        """Ask the coordinator about this study's sealed data."""
        names = [data.name for data in document.datasets if data.sealed]
        if not names:
            return {}
        found = self.call("sealed", study=document.study.name, names=names)
        return {name: DataPieces(**tuples(pieces)) for name, pieces in found.items()}

    def python(self, target: Target) -> tuple[str, ...]:
        """Choose the Python that runs the experiment."""
        if chosen := target.options.get("python"):
            return (chosen,) if isinstance(chosen, str) else tuple(chosen)
        if target.backend != "local":
            return ("python3",)
        for folder in (os.environ.get("VIRTUAL_ENV"), self.settings.project / ".venv"):
            if folder and (path := Path(folder) / "bin/python").exists():
                return (str(path),)
        return (sys.executable,)

    # Running

    def submit(self, submission: Submission, secrets: Mapping[str, str] | None = None) -> str:
        """Start a run and return its ID."""
        values = self.secrets(submission.document) if secrets is None else dict(secrets)
        answer = self.call("submit", submission=submission.model_dump(mode="json"), secrets=values)
        return answer["run"]

    @staticmethod
    def secrets(document: StudyDocument) -> dict[str, str]:
        """Collect the study's secrets from the environment.

        Raises:
            ConfigError: If one is not set.
        """
        names = document.secrets.names
        if missing := [name for name in names if name not in os.environ]:
            raise ConfigError(f"the study needs these environment variables: {', '.join(missing)}")
        return {name: os.environ[name] for name in names}

    def status(self, run: str = "") -> dict[str, Any]:
        """Return everything about a run. The newest run is the default."""
        return self.call("status", run=run)

    def newest(self, request_id: str) -> str:
        """Find the run a request started."""
        for run in self.call("runs", limit=200):
            if run["request_id"] == request_id:
                return run["run"]
        raise ConfigError(f"no run was started by request {request_id}")

    def resend_secrets(self, status: Mapping[str, Any]) -> None:
        """Give a restarted coordinator the secrets it forgot, where this computer has them."""
        values = {n: os.environ[n] for n in status["missing_secrets"] if n in os.environ}
        if values:
            self.call("secrets", run=status["run"], values=values)

    def follow(
        self,
        run: str,
        *,
        job: str | None = None,
        say: Callable[[dict[str, Any]], None] = lambda line: None,
        pause: float = 0.5,
    ) -> Iterator[dict[str, Any]]:
        """Yield the run's status until it ends, passing log lines to `say`."""
        after = 0
        while True:
            status = self.status(run)
            while True:
                page = self.call("logs", run=status["run"], job=job, after=after)
                for line in page["lines"]:
                    say(line)
                if page["after"] == after:
                    break
                after = page["after"]
            self.resend_secrets(status)
            yield status
            if not status["active"]:
                return
            time.sleep(pause)

    def wait(self, run: str, timeout: float | None = None) -> dict[str, Any]:
        """Block until a run ends and return its status.

        Raises:
            TimeoutError: If it takes longer than `timeout` seconds.
        """
        ends = None if timeout is None else time.monotonic() + timeout
        for status in self.follow(run):
            if not status["active"]:
                return status
            if ends is not None and time.monotonic() > ends:
                raise TimeoutError(f"run {run} is still going after {timeout}s")
        raise AssertionError("unreachable")
