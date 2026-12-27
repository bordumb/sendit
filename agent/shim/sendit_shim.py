"""Runs one experiment function for sendit-agent.

Standard library only, Python 3.9 and later. It talks to the agent over a local socket,
so anything the experiment prints is only ever a log line.
"""

import importlib
import inspect
import json
import math
import os
import signal
import socket
import sys
import threading
import traceback

MAX_RESULT_BYTES = 1024 * 1024
_MEMORY_SIGNS = ("out of memory", "resource_exhausted", "cuda_error_out_of_memory")
_MACHINE_SIGNS = (
    "no cuda gpus are available",
    "cuda unknown error",
    "cuda driver initialization failed",
    "cuda_error_no_device",
    "uncorrectable ecc error",
    "no space left on device",
    "gpu is lost",
    "fallen off the bus",
)


def plain(value, where="result"):
    """Turn NumPy, JAX and Torch scalars and arrays into ordinary JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return float(value)
    if isinstance(value, dict):
        return {str(key): plain(item, "%s.%s" % (where, key)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, "%s[%d]" % (where, i)) for i, item in enumerate(value)]
    for name in ("tolist", "item"):
        convert = getattr(value, name, None)
        if callable(convert):
            return plain(convert(), where)
    raise TypeError("%s holds a %s, which is not JSON data" % (where, type(value).__name__))


def find_not_finite(value, where="result"):
    """Return the place of the first NaN or infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        return where
    if isinstance(value, dict):
        items = [("%s.%s" % (where, key), item) for key, item in value.items()]
    elif isinstance(value, list):
        items = [("%s[%d]" % (where, i), item) for i, item in enumerate(value)]
    else:
        return None
    for place, item in items:
        found = find_not_finite(item, place)
        if found:
            return found
    return None


def classify(error):
    """Tell memory and machine problems apart from errors in the experiment."""
    text = ("%s: %s" % (type(error).__name__, error)).lower()
    if any(sign in text for sign in _MEMORY_SIGNS):
        return "gpu_memory"
    if any(sign in text for sign in _MACHINE_SIGNS):
        return "node_fault"
    return "user_error"


class Agent:
    """The connection to sendit-agent."""

    def __init__(self, path):
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.connect(path)
        self._reader = self._socket.makefile("r", encoding="utf-8")
        self._lock = threading.Lock()
        self._saved = threading.Event()
        self._save_error = None
        self.due = threading.Event()

    def send(self, **message):
        data = json.dumps(message, allow_nan=False).encode("utf-8") + b"\n"
        with self._lock:
            self._socket.sendall(data)

    def receive(self):
        line = self._reader.readline()
        return json.loads(line) if line else None

    def listen(self):
        """Handle messages in the background. If the agent dies, this job stops too."""
        while True:
            try:
                message = self.receive()
            except (OSError, ValueError):
                message = None
            if message is None:
                os.killpg(os.getpgrp(), signal.SIGKILL)
                os._exit(1)
            if message["type"] == "checkpoint_due":
                self.due.set()
            elif message["type"] == "checkpoint_saved":
                self._save_error = message.get("error")
                self._saved.set()

    def save(self, path, step):
        self._saved.clear()
        self.send(type="checkpoint", path=os.path.abspath(os.fspath(path)), step=int(step))
        self._saved.wait()
        if self._save_error:
            raise OSError("checkpoint was not saved: %s" % self._save_error)


def build_context(order, agent, rank):
    main = rank["rank"] == 0

    def log(values, step=None):
        if not main:
            return
        cleaned = {}
        for name, value in dict(values).items():
            value = plain(value, "log.%s" % name)
            if isinstance(value, float) and not math.isfinite(value):
                value = str(value)
            cleaned[str(name)] = value
        agent.send(type="metric", step=None if step is None else int(step), values=cleaned)

    def checkpoint_due():
        return agent.due.is_set()

    def save_checkpoint(path, step=0):
        agent.due.clear()
        if main:
            agent.save(path, step)

    context = {
        name: order[name]
        for name in (
            "params",
            "seed",
            "seeds",
            "axes",
            "arm",
            "stage",
            "task",
            "mode",
            "datasets",
            "inputs",
            "records",
            "scratch_dir",
            "resume_from",
            "resume_step",
        )
    }
    context.update(
        log=log,
        checkpoint_due=checkpoint_due,
        save_checkpoint=save_checkpoint,
        distributed=rank,
    )
    return context


def rank_details(order):
    """Combine the agent's plan with what torchrun sets for each process."""
    plan = order["ranks"]
    if "TORCHELASTIC_RUN_ID" in os.environ or order["launcher"] == "torchrun":
        rank = int(os.environ.get("RANK", plan["node_rank"]))
        local = int(os.environ.get("LOCAL_RANK", 0))
        world = int(os.environ.get("WORLD_SIZE", plan["nodes"] * plan["processes_per_node"]))
    else:
        rank, local, world = plan["node_rank"], 0, plan["nodes"]
    return {
        "rank": rank,
        "local_rank": local,
        "world_size": world,
        "node_rank": plan["node_rank"],
        "nodes": plan["nodes"],
        "address": plan["address"],
        "port": plan["port"],
    }


def load(reference):
    module, _, name = reference.partition(":")
    found = importlib.import_module(module)
    for part in name.split("."):
        found = getattr(found, part)
    return found


def refuse_forbidden(order):
    """An audit may not even have the experiment's frameworks installed."""
    if order["stage"] != "audit":
        return
    import importlib.util

    names = order["params"].get("forbidden_modules", ())
    found = [name for name in names if importlib.util.find_spec(name) is not None]
    if found:
        raise ImportError(
            "the audit environment has %s installed, which the audit must not use. "
            "Set audit.lock to a lock file without it" % ", ".join(found)
        )


def main():
    agent = Agent(os.environ["SENDIT_SOCKET"])
    agent.send(type="hello", pid=os.getpid(), python=sys.version.split()[0])
    order = agent.receive()
    if order is None:
        return 1
    rank = rank_details(order)
    threading.Thread(target=agent.listen, daemon=True).start()
    if order.get("code_dir"):
        sys.path.insert(0, order["code_dir"])
    os.chdir(order["scratch_dir"])
    try:
        refuse_forbidden(order)
        function = load(order["entrypoint"])
        context = build_context(order, agent, rank)
        result = function(context)
        if inspect.iscoroutine(result):
            import asyncio

            result = asyncio.run(result)
        result = plain({} if result is None else result)
        problem = None
        if not isinstance(result, dict):
            problem = "the function must return a dict, not %s" % type(result).__name__
        else:
            place = find_not_finite(result)
            if place:
                problem = "%s is not a finite number" % place
        if problem is None:
            size = len(json.dumps(result).encode("utf-8"))
            if size > MAX_RESULT_BYTES:
                problem = (
                    "the result is %d bytes and the limit is %d. "
                    "Write large results to a declared output file" % (size, MAX_RESULT_BYTES)
                )
        if rank["rank"] == 0:
            if problem:
                agent.send(type="error", kind="invalid_output", message=problem, traceback="")
                return 1
            agent.send(type="result", result=result)
        return 0
    except BaseException as error:  # The agent must hear about every way of failing.
        text = traceback.format_exc()
        print(text, file=sys.stderr, flush=True)
        agent.send(
            type="error",
            kind=classify(error),
            message=("%s: %s" % (type(error).__name__, error))[:4000],
            traceback=text[-20000:],
        )
        return 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    code = main()
    # Skip interpreter shutdown, which can hang in GPU libraries after the work is done.
    os._exit(code)
