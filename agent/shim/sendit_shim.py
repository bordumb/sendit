"""Runs one experiment function for sendit-agent.

Standard library only, Python 3.9 and later. It talks to the agent over a local socket,
so anything the experiment prints is only ever a log line.
"""

import errno
import hashlib
import importlib
import inspect
import json
import math
import os
import pickle
import shutil
import signal
import socket
import sys
import threading
import time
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
    if "disk_full" in text or "no space left on device" in text or getattr(error, "errno", None) == errno.ENOSPC:
        return "disk_full"
    if any(sign in text for sign in _MEMORY_SIGNS):
        return "gpu_memory"
    if any(sign in text for sign in _MACHINE_SIGNS):
        return "node_fault"
    return "user_error"


def _has_non_finite(value):
    """Return True if value (nested dicts/lists/floats/NumPy/tensors) contains NaN or Inf."""
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_non_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_non_finite(v) for v in value)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(value, np_mod.ndarray):
        if value.dtype.kind in ("f", "c"):
            return bool(not np_mod.all(np_mod.isfinite(value)))
        return False
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        try:
            return _has_non_finite(value.item())
        except Exception:
            return False
    if np_mod is not None and hasattr(value, "__array__"):
        try:
            arr = np_mod.asarray(value)
            if arr.dtype.kind in ("f", "c"):
                return bool(not np_mod.all(np_mod.isfinite(arr)))
        except Exception:
            return False
    return False


def _sha256_path(path):
    digest = hashlib.sha256()
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            if name == "meta.json":
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, path).encode("utf-8")
            digest.update(rel + b"\0")
            with open(full, "rb") as handle:
                while True:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
    return digest.hexdigest()


class CheckpointHelper:
    """High-level atomic checkpoint helper exposed as `ctx['checkpoint']`."""

    def __init__(self, order, checkpoint_due_fn, save_fn):
        self._scratch = order["scratch_dir"]
        self._resume_from = order.get("resume_from")
        self._due = checkpoint_due_fn
        self._save_cb = save_fn
        self.resumed = bool(self._resume_from)
        self.step = int(order.get("resume_step") or 0)
        self.phase = str(order.get("resume_phase") or "")
        self.meta = self._read_meta(self._resume_from) if self._resume_from else None
        if isinstance(self.meta, dict):
            if "step" in self.meta:
                self.step = int(self.meta["step"])
            if self.meta.get("phase"):
                self.phase = str(self.meta["phase"])

    @staticmethod
    def _read_meta(path):
        if not path or not os.path.isdir(path):
            return None
        meta_path = os.path.join(path, "meta.json")
        if not os.path.isfile(meta_path):
            return None
        try:
            with open(meta_path, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return None

    def load(self, load_fn=None):
        """Load the restored checkpoint state, or return None on a fresh attempt."""
        src = self._resume_from
        if not src or not os.path.exists(src):
            return None
        if load_fn is not None:
            return load_fn(src)
        if os.path.isdir(src):
            npz_path = os.path.join(src, "state.npz")
            pkl_path = os.path.join(src, "state.pkl")
            json_path = os.path.join(src, "state.json")
            if os.path.isfile(npz_path):
                import numpy as np

                with np.load(npz_path, allow_pickle=False) as dat:
                    return {k: dat[k] for k in dat.files}
            if os.path.isfile(pkl_path):
                with open(pkl_path, "rb") as handle:
                    return pickle.load(handle)
            if os.path.isfile(json_path):
                with open(json_path, encoding="utf-8") as handle:
                    return json.load(handle)
            return None
        try:
            with open(src, encoding="utf-8") as handle:
                return json.load(handle)
        except (UnicodeDecodeError, ValueError):
            with open(src, "rb") as handle:
                return pickle.load(handle)

    def save(self, step, state=None, *, phase="", fmt="auto", save_fn=None, allow_non_finite=False):
        """Atomically stage, verify, and upload a checkpoint. Returns False if refused by NaN guard."""
        if state is not None and not allow_non_finite and _has_non_finite(state):
            print(
                "Warning: refusing to save checkpoint at step %s: state contains non-finite values"
                % step,
                file=sys.stderr,
                flush=True,
            )
            return False
        step_i = int(step)
        phase_s = str(phase or "")
        tmp_dir = os.path.join(self._scratch, "checkpoint.tmp.%d.%d" % (os.getpid(), step_i))
        target_dir = os.path.join(self._scratch, "checkpoint_latest")
        backup_dir = os.path.join(self._scratch, "checkpoint.prev.%d" % os.getpid())
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            os.makedirs(tmp_dir, exist_ok=True)
            chosen_fmt = fmt
            if save_fn is not None:
                save_fn(tmp_dir)
                chosen_fmt = "dir"
            elif fmt == "npz":
                import numpy as np

                np.savez(os.path.join(tmp_dir, "state.npz"), **dict(state or {}))
            elif fmt == "json":
                with open(os.path.join(tmp_dir, "state.json"), "w", encoding="utf-8") as handle:
                    json.dump(state, handle, allow_nan=False)
            else:
                chosen_fmt = "pickle+json"
                with open(os.path.join(tmp_dir, "state.pkl"), "wb") as handle:
                    pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
            meta = {
                "step": step_i,
                "phase": phase_s,
                "schema_version": 1,
                "created_at": time.time(),
                "format": chosen_fmt,
                "payload_sha256": _sha256_path(tmp_dir),
            }
            with open(os.path.join(tmp_dir, "meta.json"), "w", encoding="utf-8") as handle:
                json.dump(meta, handle, allow_nan=False)
            shutil.rmtree(backup_dir, ignore_errors=True)
            if os.path.exists(target_dir):
                os.replace(target_dir, backup_dir)
            try:
                os.replace(tmp_dir, target_dir)
            except OSError:
                if os.path.exists(backup_dir) and not os.path.exists(target_dir):
                    os.replace(backup_dir, target_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
            self._save_cb(target_dir, step=step_i, phase=phase_s)
            self.step = step_i
            self.phase = phase_s
            self.meta = meta
            return True
        except OSError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if exc.errno == errno.ENOSPC:
                raise OSError("DISK_FULL: no space left on device while staging checkpoint") from exc
            raise
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def maybe_save(
        self, step, state=None, *, phase="", fmt="auto", save_fn=None, allow_non_finite=False
    ):
        """Save a checkpoint iff `checkpoint_due(step=step)` is True. Zero I/O otherwise."""
        if not self._due(step=step):
            return False
        return self.save(
            step,
            state,
            phase=phase,
            fmt=fmt,
            save_fn=save_fn,
            allow_non_finite=allow_non_finite,
        )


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
        self.stopping = threading.Event()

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
            elif message["type"] == "stopping":
                self.stopping.set()
                if message.get("checkpoint"):
                    self.due.set()
            elif message["type"] == "checkpoint_saved":
                self._save_error = message.get("error")
                self._saved.set()

    def save(self, path, step, phase="", stop_after=False):
        self._saved.clear()
        self.send(
            type="checkpoint",
            path=os.path.abspath(os.fspath(path)),
            step=int(step),
            phase=str(phase or ""),
            stop_after=bool(stop_after),
        )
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

    every_steps = order.get("checkpoint_every_steps")
    stop_at = order.get("checkpoint_stop_at")
    last_saved = [int(order.get("resume_step") or 0)]

    def checkpoint_due(step=None):
        if agent.due.is_set():
            return True
        if step is not None:
            step_i = int(step)
            if stop_at is not None and step_i >= int(stop_at):
                return True
            if every_steps is not None and step_i > 0 and (step_i - last_saved[0]) >= int(every_steps):
                return True
        return False

    def stopping():
        return agent.stopping.is_set()

    def save_checkpoint(path, step=0, phase=""):
        step_i = int(step)
        last_saved[0] = step_i
        agent.due.clear()
        hit_test_stop = stop_at is not None and step_i >= int(stop_at)
        if hit_test_stop:
            agent.stopping.set()
        if main:
            agent.save(path, step_i, phase=phase, stop_after=hit_test_stop)

    helper = CheckpointHelper(order, checkpoint_due, save_checkpoint)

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
        resume_phase=order.get("resume_phase", ""),
        log=log,
        checkpoint_due=checkpoint_due,
        stopping=stopping,
        save_checkpoint=save_checkpoint,
        checkpoint=helper,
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
