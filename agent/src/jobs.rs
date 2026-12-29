//! Running one attempt: fetch files, start Python, watch it, save what it made.

mod staging;

use crate::agent::Agent;
use crate::blobs::hex;
use crate::clock;
use crate::compile::VARIABLES;
use crate::machine;
use crate::seal;
use crate::wire::{BlobSource, EnvironmentSetup, JobOrder, Preparation};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const SHIM: &str = include_str!("../shim/sendit_shim.py");
const POLL: Duration = Duration::from_millis(50);
const LOG_EVENT_LIMIT: usize = 16 << 20;
const KEPT_ENV: [&str; 14] = [
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TZ",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "SSL_CERT_FILE",
];

/// Why an attempt ended without a result.
pub struct Problem {
    pub kind: &'static str,
    pub message: String,
    pub traceback: String,
}

impl Problem {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), traceback: String::new() }
    }
}

fn machine_problem(what: &str) -> impl Fn(io::Error) -> Problem + '_ {
    move |error| Problem::new("node_fault", format!("{what}: {error}"))
}

#[derive(Clone)]
pub struct Stop {
    pub reason: String,
    pub grace: f64,
    pub checkpoint: bool,
}

/// The parts of a running attempt that other threads may touch.
#[derive(Default)]
pub struct Handle {
    pub staging: staging::Scope,
    pub pid: AtomicI32,
    stop: Mutex<Option<Stop>>,
    over_memory: Mutex<Option<String>>,
    peak_gpu_mib: Mutex<f64>,
    /// Readings of how busy the job's GPUs are: how many, and their sum in percent.
    gpu_busy: Mutex<(u32, f64)>,
    pub gpus: Vec<u32>,
    ranks: Mutex<Vec<UnixStream>>,
    vram_limit_mib: Option<f64>,
}

impl Handle {
    pub fn new(order: &JobOrder, epoch: u64) -> Self {
        Self {
            staging: staging::Scope::new(order, epoch),
            vram_limit_mib: order.vram_limit_gb.map(|gb| gb * 1024.0),
            gpus: order.gpus.clone(),
            ..Self::default()
        }
    }

    pub fn stop(&self, stop: Stop) {
        let mut slot = self.stop.lock().unwrap();
        // A second, shorter deadline replaces the first. A longer one does not.
        if slot.as_ref().is_none_or(|old| stop.grace < old.grace) {
            *slot = Some(stop);
        }
    }

    fn stopping(&self) -> Option<Stop> {
        self.stop.lock().unwrap().clone()
    }

    pub fn ask_for_checkpoint(&self) {
        for rank in self.ranks.lock().unwrap().iter_mut() {
            let _ = rank.write_all(b"{\"type\":\"checkpoint_due\"}\n");
        }
    }

    pub fn ask_for_stopping(&self, reason: &str, checkpoint: bool) {
        let msg = json!({ "type": "stopping", "reason": reason, "checkpoint": checkpoint });
        let line = format!("{msg}\n");
        for rank in self.ranks.lock().unwrap().iter_mut() {
            let _ = rank.write_all(line.as_bytes());
        }
    }

    pub fn note_gpu_busy(&self, percent: f64) {
        let mut busy = self.gpu_busy.lock().unwrap();
        *busy = (busy.0 + 1, busy.1 + percent);
    }

    fn mean_busy(&self) -> Option<f64> {
        let (count, sum) = *self.gpu_busy.lock().unwrap();
        (count > 0).then(|| sum / f64::from(count))
    }

    pub fn note_gpu_use(&self, mib: f64) {
        let mut peak = self.peak_gpu_mib.lock().unwrap();
        *peak = peak.max(mib);
        if let Some(limit) = self.vram_limit_mib.filter(|limit| mib > limit * 1.02) {
            self.over_memory.lock().unwrap().get_or_insert(format!(
                "used {:.1} GB of GPU memory after asking for {:.1} GB",
                mib / 1024.0,
                limit / 1024.0
            ));
        }
    }
}

enum Said {
    Hello,
    Metric(Value),
    CheckpointAt(f64, bool),
    Result(Value),
    Error(Problem),
}

struct Work {
    folder: PathBuf,
    scratch: PathBuf,
    code: Option<PathBuf>,
    datasets: Map<String, Value>,
    inputs: Map<String, Value>,
    resume: Option<PathBuf>,
    python: Vec<String>,
    opened: Vec<PathBuf>,
}

/// Run an attempt from start to finish and record exactly one ending.
pub fn run(agent: &Arc<Agent>, order: &JobOrder, handle: &Arc<Handle>) {
    let job = (order.job_id.as_str(), order.attempt);
    let began = clock::steady();
    let log_path = agent.dir.join("logs").join(format!("{}-{}.log", order.job_id, order.attempt));
    let mut waited = 0.0;
    let mut telemetry = Value::Null;
    let mut publication = None;
    let mut metrics_log: Option<BlobSource> = None;
    let outcome = prepare(agent, order).and_then(|work| {
        let result = wait_for_compiler(agent, order, handle, &mut waited).and_then(|leads| {
            supervise(agent, order, handle, &work, &log_path, leads, &mut publication)
        });
        telemetry = crate::telemetry::read(&work.folder, &order.ranks, began, clock::steady());
        if let Some(group) = &order.compile_group {
            let name = (order.job_id.clone(), order.attempt);
            if result.is_ok() {
                agent.compiled.ready(group, &name);
            } else {
                agent.compiled.discard_unfinished();
            }
            agent.compiled.leave(group, &name);
        }
        for path in &work.opened {
            let _ = fs::remove_file(path);
        }
        let metrics_path = work.scratch.join("metrics.jsonl");
        if metrics_path.is_file() && fs::metadata(&metrics_path).is_ok_and(|m| m.len() > 0) {
            metrics_log = agent.blobs.store_path(&metrics_path).ok();
        }
        result
    });
    let log = agent.blobs.store_path(&log_path).ok();
    let usage = json!({
        "seconds": clock::steady() - began,
        "peak_gpu_gb": *handle.peak_gpu_mib.lock().unwrap() / 1024.0,
        "gpu_percent": handle.mean_busy(),
        "gpus": order.gpus.len(),
        "compile_wait": waited,
        "artifact_seconds": publication.map_or(0.0, |(start, end, _)| end - start),
        "artifact_start": publication.map(|(start, _, _)| start - began),
        "artifact_ok": publication.map(|(_, _, ok)| ok),
        "agent_zero": began,
        "staging": *handle.staging.intervals.lock().unwrap(),
        "staging_epoch": handle.staging.active().then_some(handle.staging.epoch),
        "telemetry": telemetry,
    });
    let interrupted = || handle.staging.interrupted(agent, handle);
    if let Some(mlog) = &metrics_log {
        let _ = agent.blobs.publish(mlog, job, &interrupted);
    }
    if outcome.is_ok()
        && let Some(log) = &log
    {
        let _ = agent.blobs.publish(log, job, &interrupted);
    }
    let outcome = outcome.and_then(|value| {
        if handle.staging.active() && interrupted() {
            return Err(Problem::new("cancelled", "staged attempt expired before commit"));
        }
        Ok(value)
    });
    match outcome {
        Ok((result, outputs)) => {
            agent.events.emit(
                "finished",
                Some(job),
                json!({
                    "record": result,
                    "outputs": outputs,
                    "usage": usage,
                    "log": log,
                    "metrics_log": metrics_log,
                }),
            );
        }
        Err(problem) => {
            agent.events.emit(
                "failed",
                Some(job),
                json!({
                    "kind": problem.kind,
                    "message": agent.hide_secrets(&problem.message),
                    "traceback": agent.hide_secrets(&problem.traceback),
                    "usage": usage,
                    "log": log,
                    "metrics_log": metrics_log,
                }),
            );
        }
    }
}

/// Let one job compile a program while the others that need it wait.
fn wait_for_compiler(
    agent: &Agent,
    order: &JobOrder,
    handle: &Handle,
    waited: &mut f64,
) -> Result<bool, Problem> {
    let Some(group) = &order.compile_group else { return Ok(false) };
    let name = (order.job_id.clone(), order.attempt);
    let limit = order.compile_wait as f64;
    let turn = agent.compiled.enter(group, &name, limit, &|| handle.stopping().is_some());
    *waited = turn.waited;
    match handle.stopping() {
        Some(stop) => Err(stopped(&stop)),
        None => Ok(turn.leads),
    }
}

fn prepare(agent: &Agent, order: &JobOrder) -> Result<Work, Problem> {
    let missing: Vec<&str> =
        order.secret_names.iter().filter(|n| !agent.has_secret(n)).map(String::as_str).collect();
    if !missing.is_empty() {
        let text = format!("these secrets have no value: {}", missing.join(", "));
        return Err(Problem::new("preflight", text));
    }
    let transfer = |error: io::Error| Problem::new("transfer", error.to_string());
    let local = machine_problem("could not prepare the job folder");
    let name = format!("{}-{}", &order.job_id[..16], order.attempt);
    let folder = agent.dir.join("work").join(name);
    let _ = fs::remove_dir_all(&folder);
    let scratch = folder.join("scratch");
    fs::create_dir_all(&scratch).map_err(&local)?;
    fs::create_dir_all(agent.dir.join("logs")).map_err(&local)?;
    let code = order.code.as_ref().map(|blob| agent.unpack(blob)).transpose().map_err(transfer)?;
    let (python, _) = agent.python(order.setup.as_ref(), &order.python)?;
    let mut work = Work {
        folder: folder.clone(),
        scratch,
        code,
        datasets: Map::new(),
        inputs: Map::new(),
        resume: None,
        python,
        opened: Vec::new(),
    };
    for data in &order.datasets {
        agent.blobs.ensure(&data.blob).map_err(transfer)?;
        let target = folder.join("data").join(&data.alias).join(safe_name(&data.filename));
        if let Some(key) = &data.key {
            fs::create_dir_all(target.parent().unwrap_or(&folder)).map_err(&local)?;
            let sealed = agent.blobs.open(&data.blob.sha256).map_err(transfer)?;
            work.opened.push(target.clone());
            seal::decrypt(key, sealed, &target)
                .map_err(|e| Problem::new("transfer", e.to_string()))?;
            let (found, _) = crate::blobs::hash_file(&target).map_err(&local)?;
            if found != data.plain_sha256 {
                return Err(Problem::new("transfer", "sealed data does not match its hash"));
            }
            agent.events.emit(
                "data_opened",
                Some((&order.job_id, order.attempt)),
                json!({ "alias": data.alias, "sha256": data.plain_sha256 }),
            );
        } else {
            agent.blobs.place_at(&data.blob, &target).map_err(&local)?;
        }
        work.datasets.insert(data.alias.clone(), json!(target));
    }
    for input in &order.inputs {
        agent.blobs.ensure(&input.blob).map_err(transfer)?;
        let target = folder
            .join("inputs")
            .join(&input.task)
            .join(&input.output)
            .join(safe_name(&input.filename));
        agent.blobs.place_at(&input.blob, &target).map_err(&local)?;
        let files = work.inputs.entry(input.task.clone()).or_insert_with(|| json!({}));
        files[&input.output] = json!(target);
    }
    if let Some(resume) = &order.resume {
        agent.blobs.ensure(&resume.blob).map_err(transfer)?;
        let target = folder.join("resume").join("checkpoint");
        agent.blobs.place_at(&resume.blob, &target).map_err(&local)?;
        work.resume = Some(target);
    }
    Ok(work)
}

fn safe_name(name: &str) -> String {
    let base = Path::new(name).file_name().and_then(|n| n.to_str()).unwrap_or("file");
    base.to_owned()
}

fn command_for(agent: &Agent, order: &JobOrder, work: &Work, shim: &Path) -> Command {
    let mut words: Vec<String> = Vec::new();
    if order.deny_network {
        if cfg!(target_os = "macos") {
            let rules = "(version 1)(allow default)(deny network*)\
                         (allow network* (remote unix-socket))(allow network* (local unix-socket))";
            words.extend(["/usr/bin/sandbox-exec".into(), "-p".into(), rules.into()]);
        } else {
            words.extend(["unshare", "--net", "--map-root-user"].map(String::from));
        }
    }
    words.extend(work.python.iter().cloned());
    if order.launcher == "torchrun" {
        let ranks = &order.ranks;
        words.extend(["-m".into(), "torch.distributed.run".into(), "--max-restarts=0".into()]);
        words.push(format!("--nnodes={}", ranks.nodes));
        words.push(format!("--nproc-per-node={}", ranks.processes_per_node));
        words.push(format!("--node-rank={}", ranks.node_rank));
        words.push(format!("--master-addr={}", ranks.address));
        words.push(format!("--master-port={}", ranks.port));
    }
    words.push(shim.to_string_lossy().into_owned());
    let mut command = Command::new(&words[0]);
    command.args(&words[1..]).env_clear().current_dir(&work.scratch);
    for name in KEPT_ENV {
        if let Ok(value) = std::env::var(name) {
            command.env(name, value);
        }
    }
    command.env("PYTHONUNBUFFERED", "1").env("PYTHONDONTWRITEBYTECODE", "1");
    command.env("PYTHONHASHSEED", "0");
    if let Some(code) = &work.code {
        command.env("PYTHONPATH", code);
    }
    let gpus: Vec<String> = order.gpus.iter().map(u32::to_string).collect();
    command.env("CUDA_VISIBLE_DEVICES", gpus.join(","));
    if let Some(fraction) = order.memory_fraction {
        command.env("XLA_PYTHON_CLIENT_MEM_FRACTION", format!("{fraction:.4}"));
    }
    if !order.gpus.is_empty() {
        // Sealed data can end up inside a compiled program, so such jobs keep their own.
        let shared_cache = order
            .cache_dir
            .as_ref()
            .filter(|_| order.compiler_cache && order.share_compiled)
            .map(|dir| PathBuf::from(dir).join("compilers"))
            .filter(|dir| fs::create_dir_all(dir).is_ok());
        let folder = if let Some(dir) = shared_cache {
            dir
        } else if order.share_compiled {
            agent.compiled.folder.clone()
        } else {
            work.folder.join("compiled")
        };
        for (variable, name) in VARIABLES {
            let _ = fs::create_dir_all(folder.join(name));
            command.env(variable, folder.join(name));
        }
    }
    if order.launcher == "jax" {
        let ranks = &order.ranks;
        command.env("JAX_COORDINATOR_ADDRESS", format!("{}:{}", ranks.address, ranks.port));
        command.env("JAX_NUM_PROCESSES", ranks.nodes.to_string());
        command.env("JAX_PROCESS_ID", ranks.node_rank.to_string());
    }
    command.envs(&order.env);
    command.envs(agent.secrets(&order.secret_names));
    command
}

fn context(order: &JobOrder, work: &Work) -> Value {
    json!({
        "type": "order",
        "entrypoint": order.entrypoint,
        "stage": order.stage,
        "task": order.task,
        "seed": order.seed,
        "seeds": order.seeds,
        "axes": order.axes,
        "params": order.params,
        "arm": order.arm,
        "mode": order.mode,
        "records": order.records,
        "datasets": work.datasets,
        "inputs": work.inputs,
        "code_dir": work.code,
        "scratch_dir": work.scratch,
        "resume_from": work.resume,
        "resume_step": order.resume.as_ref().map_or(0, |r| r.step),
        "resume_phase": order.resume.as_ref().map_or("", |r| r.phase.as_str()),
        "checkpoint_every_steps": order.checkpoint_every_steps,
        "checkpoint_on_preempt": order.checkpoint_on_preempt,
        "checkpoint_stop_at": order.checkpoint_stop_at,
        "launcher": order.launcher,
        "ranks": {
            "node_rank": order.ranks.node_rank,
            "nodes": order.ranks.nodes,
            "processes_per_node": order.ranks.processes_per_node,
            "address": order.ranks.address,
            "port": order.ranks.port,
        },
    })
}

/// Text waiting to be sent as log events.
#[derive(Default)]
struct LogBuffer {
    text: String,
    sent: usize,
}

struct Watcher<'a> {
    agent: &'a Arc<Agent>,
    order: &'a JobOrder,
    logs: Arc<Mutex<LogBuffer>>,
    metrics: Vec<Value>,
    flushed: f64,
}

impl Watcher<'_> {
    fn announce_compiled(&self, seconds: f64, before: usize) {
        let (agent, order) = (self.agent, self.order);
        let name = (order.job_id.clone(), order.attempt);
        if order.compile_group.as_ref().is_some_and(|group| agent.compiled.ready(group, &name)) {
            let added = agent.compiled.look().0.saturating_sub(before);
            let data = json!({ "seconds": seconds, "new_files": added });
            agent.events.emit("compiled", Some((&name.0, name.1)), data);
        }
    }

    fn flush(&mut self, force: bool) {
        let now = clock::steady();
        if !force && now - self.flushed < 0.5 {
            return;
        }
        self.flushed = now;
        let job = Some((self.order.job_id.as_str(), self.order.attempt));
        let text = {
            let mut logs = self.logs.lock().unwrap();
            let text = std::mem::take(&mut logs.text);
            let before = logs.sent;
            logs.sent += text.len();
            if before > LOG_EVENT_LIMIT {
                String::new()
            } else if logs.sent > LOG_EVENT_LIMIT {
                text + "\n[live log stopped here. The full log is saved when the job ends]\n"
            } else {
                text
            }
        };
        if !text.is_empty() {
            self.agent.events.emit("log", job, json!({ "text": self.agent.hide_secrets(&text) }));
        }
        if !self.metrics.is_empty() {
            let points = std::mem::take(&mut self.metrics);
            self.agent.events.emit("metrics", job, json!({ "points": points }));
        }
    }
}

type Outcome = Result<(Value, BTreeMap<String, BlobSource>), Problem>;

fn supervise(
    agent: &Arc<Agent>,
    order: &JobOrder,
    handle: &Arc<Handle>,
    work: &Work,
    log_path: &Path,
    compiles: bool,
    publication: &mut Option<(f64, f64, bool)>,
) -> Outcome {
    let job = (order.job_id.as_str(), order.attempt);
    let local = machine_problem("could not start Python");
    let shim = work.folder.join("sendit_shim.py");
    fs::write(&shim, SHIM).map_err(&local)?;
    let socket = agent.job_socket();
    let listener = UnixListener::bind(&socket).map_err(&local)?;
    listener.set_nonblocking(true).map_err(&local)?;
    let mut command = command_for(agent, order, work, &shim);
    command.env("SENDIT_SOCKET", &socket);
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    // SAFETY: setsid is async-signal-safe and touches no memory.
    unsafe {
        command.pre_exec(
            || {
                if libc::setsid() < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
            },
        )
    };
    let spawned = command.spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&socket);
            return Err(machine_problem(&format!("could not start {:?}", command.get_program()))(
                error,
            ));
        }
    };
    let pid = child.id() as i32;
    handle.pid.store(pid, Ordering::SeqCst);
    agent.events.emit("started", Some(job), json!({ "pid": pid }));

    let logs = Arc::new(Mutex::new(LogBuffer::default()));
    let file = OpenOptions::new().create(true).append(true).open(log_path).map_err(&local)?;
    let file = Arc::new(Mutex::new(file));
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        readers.push(follow(agent.clone(), stdout, logs.clone(), file.clone()));
    }
    if let Some(stderr) = child.stderr.take() {
        readers.push(follow(agent.clone(), stderr, logs.clone(), file));
    }

    let (tell, hear) = channel::<Said>();
    let (upload, uploads) = channel::<(i64, String, BlobSource)>();
    let finishing = Arc::new(AtomicBool::new(false));
    let uploader = {
        let (agent, id, attempt) = (agent.clone(), order.job_id.clone(), order.attempt);
        let finishing = finishing.clone();
        std::thread::spawn(move || send_checkpoints(&agent, (&id, attempt), &uploads, &finishing))
    };
    let mut watcher = Watcher { agent, order, logs, metrics: Vec::new(), flushed: clock::steady() };
    let ended = watch(&mut watcher, handle, &listener, work, pid, &tell, &hear, upload, compiles);
    kill_all(pid);
    let _ = fs::remove_file(&socket);
    handle.ranks.lock().unwrap().clear();
    for reader in readers {
        let _ = reader.join();
    }
    watcher.flush(true);
    // A finished job no longer needs its checkpoints. A failed one resumes from them.
    finishing.store(ended.is_ok(), Ordering::SeqCst);
    drop(tell);
    let staged = handle.staging.finish(ended.is_ok());
    let _ = uploader.join();
    let result = ended?;
    let start = clock::steady();
    let saved = save_outputs(agent, order, work, result, handle, &staged?);
    *publication = Some((start, clock::steady(), saved.is_ok()));
    saved
}

#[allow(clippy::too_many_arguments)]
fn watch(
    watcher: &mut Watcher,
    handle: &Arc<Handle>,
    listener: &UnixListener,
    work: &Work,
    pid: i32,
    tell: &Sender<Said>,
    hear: &Receiver<Said>,
    upload: Sender<(i64, String, BlobSource)>,
    mut compiles: bool,
) -> Result<Value, Problem> {
    let order = watcher.order;
    let began = clock::steady();
    let context = context(order, work);
    let mut checkpoint_at = began;
    let mut greeted = false;
    let mut result = None;
    let mut problem: Option<Problem> = None;
    let mut stopping: Option<(f64, f64, Stop)> = None;
    let programs = if compiles { watcher.agent.compiled.look().0 } else { 0 };
    let mut looked = began;
    loop {
        if let Ok((stream, _)) = listener.accept() {
            let reader = serve_rank(watcher.agent, stream, &context, handle, tell, &upload);
            if let Err(error) = reader {
                problem.get_or_insert(machine_problem("could not talk to Python")(error));
            }
        }
        while let Ok(said) = hear.try_recv() {
            match said {
                Said::Hello => greeted = true,
                Said::Metric(point) => {
                    // The first number means training has begun, so compiling is over.
                    looked = f64::MIN;
                    watcher.metrics.push(point);
                }
                Said::CheckpointAt(at, stop_after) => {
                    checkpoint_at = at;
                    if stop_after && stopping.is_none() {
                        end_politely(pid, 5.0);
                        return Err(Problem::new(
                            "timeout",
                            "checkpoint check: stopped after checkpoint to test resume",
                        ));
                    }
                }
                Said::Result(value) => result = Some(value),
                Said::Error(error) => {
                    // The first error explains the rest.
                    problem.get_or_insert(error);
                }
            }
        }
        watcher.flush(false);
        if compiles && clock::steady() - looked > 2.0 {
            let training = looked == f64::MIN;
            looked = clock::steady();
            if training || watcher.agent.compiled.settled(programs) {
                compiles = false;
                watcher.announce_compiled(looked - began, programs);
            }
        }
        if let Some(text) = handle.over_memory.lock().unwrap().take() {
            return Err(Problem::new("gpu_memory", text));
        }
        if let Some(status) = exit_status(pid) {
            // Give the socket reader a moment to pass on the last message.
            let patience = clock::steady() + 2.0;
            while result.is_none() && problem.is_none() && clock::steady() < patience {
                match hear.recv_timeout(POLL) {
                    Ok(Said::Result(value)) => result = Some(value),
                    Ok(Said::Error(error)) => problem = Some(error),
                    Ok(Said::Metric(point)) => watcher.metrics.push(point),
                    Ok(Said::Hello) => greeted = true,
                    Ok(Said::CheckpointAt(_, _)) => {}
                    Err(_) if order.ranks.node_rank > 0 && status == Exit::Code(0) => break,
                    Err(_) => {}
                }
            }
            if let Some((_, _, stop)) = stopping {
                return Err(stopped(&stop));
            }
            return ending(order, status, greeted, result, problem);
        }
        let now = clock::steady();
        if stopping.is_none()
            && let Some(stop) = handle.stop.lock().unwrap().clone()
        {
            let want_ckpt = stop.checkpoint && order.checkpoint_on_preempt;
            handle.ask_for_stopping(&stop.reason, want_ckpt);
            stopping = Some((now, now + stop.grace, stop));
        }
        if let Some((asked, deadline, stop)) = &stopping {
            let saved = stop.checkpoint && checkpoint_at > *asked;
            if saved || now >= *deadline || !stop.checkpoint {
                end_politely(pid, stop.grace.min(5.0));
                return Err(stopped(stop));
            }
        } else if now - began > order.timeout as f64 {
            end_politely(pid, 5.0);
            return Err(Problem::new("timeout", format!("ran past its {}s limit", order.timeout)));
        } else if let Some(every) = order.checkpoint_every
            && now - checkpoint_at >= every as f64
        {
            handle.ask_for_checkpoint();
            checkpoint_at = now;
        }
        std::thread::sleep(POLL);
    }
}

fn stopped(stop: &Stop) -> Problem {
    let kind = match stop.reason.as_str() {
        "budget" => "budget",
        "node_lost" => "node_lost",
        _ => "cancelled",
    };
    Problem::new(kind, format!("stopped: {}", stop.reason))
}

fn ending(
    order: &JobOrder,
    status: Exit,
    greeted: bool,
    result: Option<Value>,
    problem: Option<Problem>,
) -> Result<Value, Problem> {
    if let Some(problem) = problem {
        return Err(problem);
    }
    match (status, result) {
        (Exit::Code(0), Some(result)) => Ok(result),
        (Exit::Code(0), None) if order.ranks.node_rank > 0 => Ok(Value::Null),
        (_, _) if !greeted => Err(Problem::new(
            "node_fault",
            format!("Python stopped before the experiment started ({status:?})"),
        )),
        (Exit::Signal(9), _) => Err(Problem::new(
            "user_error",
            "killed by the system, usually for using too much memory",
        )),
        (Exit::Signal(n), _) => Err(Problem::new("user_error", format!("crashed with signal {n}"))),
        (Exit::Code(n), _) => {
            Err(Problem::new("user_error", format!("exited with code {n} and no result")))
        }
    }
}

fn serve_rank(
    agent: &Arc<Agent>,
    mut stream: UnixStream,
    context: &Value,
    handle: &Arc<Handle>,
    tell: &Sender<Said>,
    upload: &Sender<(i64, String, BlobSource)>,
) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    writeln!(stream, "{context}")?;
    handle.ranks.lock().unwrap().push(stream.try_clone()?);
    let (agent, tell, upload) = (agent.clone(), tell.clone(), upload.clone());
    let handle = handle.clone();
    let scratch = PathBuf::from(context["scratch_dir"].as_str().unwrap_or(""));
    std::thread::spawn(move || {
        let Ok(input) = stream.try_clone() else { return };
        for line in BufReader::new(input).lines() {
            let Ok(message) = line
                .map_err(|_| ())
                .and_then(|l| serde_json::from_str::<Value>(&l).map_err(|_| ()))
            else {
                return;
            };
            let text = |name: &str| message[name].as_str().unwrap_or("").to_owned();
            let said = match message["type"].as_str().unwrap_or("") {
                "hello" => Said::Hello,
                "metric" => {
                    let mut point = json!({
                        "step": message["step"],
                        "values": message["values"],
                        "time": clock::wall(),
                    });
                    if !message["total"].is_null() {
                        point["total"] = message["total"].clone();
                    }
                    if !message["phase"].is_null() {
                        point["phase"] = message["phase"].clone();
                    }
                    Said::Metric(point)
                }
                "progress" => {
                    let mut point = json!({
                        "step": message["step"],
                        "values": {},
                        "time": clock::wall(),
                    });
                    if !message["total"].is_null() {
                        point["total"] = message["total"].clone();
                    }
                    if !message["phase"].is_null() {
                        point["phase"] = message["phase"].clone();
                    }
                    Said::Metric(point)
                }
                "event" => Said::Metric(json!({
                    "event": { "name": text("name"), "data": message["data"] },
                    "values": {},
                    "time": clock::wall(),
                })),
                "declare_output" | "stage_output" => {
                    let status = handle.staging.request(&agent, &handle, &scratch, &message);
                    let answer = json!({
                        "type": "output_staged",
                        "error": status.as_ref().err().map(ToString::to_string),
                    });
                    if let Err(error) = status {
                        let _ = tell.send(Said::Error(staging::problem(error)));
                    }
                    let _ = writeln!(stream, "{answer}");
                    continue;
                }
                "checkpoint" => {
                    let step = message["step"].as_i64().unwrap_or(0);
                    let phase = text("phase");
                    let stop_after = message["stop_after"].as_bool().unwrap_or(false);
                    let saved = agent.blobs.store_path(Path::new(&text("path")));
                    let answer = match &saved {
                        Ok(_) => json!({ "type": "checkpoint_saved" }),
                        Err(e) => {
                            let full = e.raw_os_error() == Some(libc::ENOSPC);
                            let msg = if full {
                                format!("DISK_FULL: no space left on device: {e}")
                            } else {
                                e.to_string()
                            };
                            json!({ "type": "checkpoint_saved", "error": msg })
                        }
                    };
                    let _ = writeln!(stream, "{answer}");
                    let Ok(blob) = saved else { continue };
                    let _ = upload.send((step, phase, blob));
                    Said::CheckpointAt(clock::steady(), stop_after)
                }
                "result" => Said::Result(message["result"].clone()),
                "error" => Said::Error(Problem {
                    kind: match message["kind"].as_str().unwrap_or("") {
                        "gpu_memory" => "gpu_memory",
                        "node_fault" => "node_fault",
                        "disk_full" => "disk_full",
                        "invalid_output" => "invalid_output",
                        _ => "user_error",
                    },
                    message: text("message"),
                    traceback: text("traceback"),
                }),
                _ => continue,
            };
            if tell.send(said).is_err() {
                return;
            }
        }
    });
    Ok(())
}

/// Upload checkpoints in order, skipping any that a newer one already replaces.
fn send_checkpoints(
    agent: &Agent,
    job: (&str, u32),
    uploads: &Receiver<(i64, String, BlobSource)>,
    finishing: &AtomicBool,
) {
    let mut previous: HashSet<String> = HashSet::new();
    while let Ok(mut next) = uploads.recv() {
        while let Ok(newer) = uploads.try_recv() {
            next = newer;
        }
        let (step, phase, blob) = next;
        let give_up = || agent.expired() || finishing.load(Ordering::SeqCst);
        if agent.blobs.publish(&blob, job, &give_up).is_err() {
            continue;
        }
        let mut data = json!({ "step": step, "blob": blob });
        if !phase.is_empty() {
            data["phase"] = json!(phase);
        }
        agent.events.emit("checkpoint", Some(job), data);
        let mut current: HashSet<String> = HashSet::from([blob.sha256.clone()]);
        if blob.kind == "tree" {
            let files = agent.blobs.tree_files(&blob.sha256).unwrap_or_default();
            current.extend(files.into_iter().map(|file| file.1));
        }
        agent.blobs.forget(previous.difference(&current));
        previous = current;
    }
}

fn save_outputs(
    agent: &Agent,
    order: &JobOrder,
    work: &Work,
    result: Value,
    handle: &Handle,
    staged: &staging::Staging,
) -> Outcome {
    let job = (order.job_id.as_str(), order.attempt);
    let mut outputs = BTreeMap::new();
    if order.ranks.node_rank > 0 {
        return Ok((Value::Null, outputs));
    }
    for wanted in &order.outputs {
        let path = work.scratch.join(&wanted.path);
        if !path.exists() {
            let text =
                format!("the job did not write its output {:?} at {}", wanted.name, wanted.path);
            return Err(Problem::new("invalid_output", text));
        }
        let blob = match staged.manifest(&wanted.name, &path, agent).map_err(staging::problem)? {
            Some(blob) => blob,
            None => {
                agent.blobs.store_path(&path).map_err(machine_problem("could not save outputs"))?
            }
        };
        outputs.insert(wanted.name.clone(), blob);
    }
    let bytes = serde_json::to_vec(&result).unwrap_or_default();
    let (sha256, size) = agent
        .blobs
        .store(&bytes[..], None)
        .map_err(machine_problem("could not save the result"))?;
    let record =
        BlobSource { sha256, size, kind: "file".into(), link: None, file_links: BTreeMap::new() };
    for blob in outputs.values().chain([&record]) {
        agent.blobs.publish(blob, job, &|| handle.staging.interrupted(agent, handle)).map_err(
            |error| {
                if let Some(stop) = handle.stopping() {
                    return stopped(&stop);
                }
                let refused =
                    handle.staging.active() || error.kind() == io::ErrorKind::InvalidInput;
                Problem::new(if refused { "invalid_output" } else { "transfer" }, error.to_string())
            },
        )?;
    }
    Ok((json!(record), outputs))
}

fn follow(
    agent: Arc<Agent>,
    stream: impl Read + Send + 'static,
    logs: Arc<Mutex<LogBuffer>>,
    file: Arc<Mutex<File>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stream);
        let mut line = Vec::new();
        while reader.by_ref().take(1 << 16).read_until(b'\n', &mut line).unwrap_or(0) > 0 {
            let text = agent.hide_secrets(&String::from_utf8_lossy(&line));
            let _ = file.lock().unwrap().write_all(text.as_bytes());
            logs.lock().unwrap().text.push_str(&text);
            line.clear();
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Exit {
    Code(i32),
    Signal(i32),
}

fn exit_status(pid: i32) -> Option<Exit> {
    let mut status = 0;
    // SAFETY: `status` is writable and `pid` is a child nobody else waits for.
    let found = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
    if found == 0 {
        None
    } else if libc::WIFSIGNALED(status) {
        Some(Exit::Signal(libc::WTERMSIG(status)))
    } else {
        Some(Exit::Code(libc::WEXITSTATUS(status)))
    }
}

fn signal_all(pid: i32, signal: i32) {
    let parents = machine::parents();
    let family: Vec<i32> = parents
        .keys()
        .copied()
        .filter(|&p| p != pid && machine::descends_from(p, pid, &parents))
        .collect();
    // SAFETY: kill has no memory effects. The child leads its own group.
    unsafe {
        libc::kill(-pid, signal);
        for member in family {
            libc::kill(member, signal);
        }
    }
}

/// Ask a job to end, then force it. The caller has already waited for a checkpoint.
fn end_politely(pid: i32, patience: f64) {
    signal_all(pid, libc::SIGTERM);
    let deadline = clock::steady() + patience;
    while clock::steady() < deadline {
        if exit_status(pid).is_some() {
            break;
        }
        std::thread::sleep(POLL);
    }
    kill_all(pid);
}

pub fn kill_all(pid: i32) {
    signal_all(pid, libc::SIGKILL);
    for _ in 0..100 {
        if exit_status(pid).is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Run a command with a time limit and return its combined output.
pub fn run_command(mut command: Command, timeout: u64) -> Result<(bool, String), Problem> {
    let mut out = tempfile_like()?;
    let copy = out.try_clone().map_err(machine_problem("could not capture output"))?;
    let other = out.try_clone().map_err(machine_problem("could not capture output"))?;
    command.stdin(Stdio::null()).stdout(copy).stderr(other);
    // SAFETY: setsid is async-signal-safe and touches no memory.
    unsafe {
        command.pre_exec(
            || {
                if libc::setsid() < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
            },
        )
    };
    let child = command.spawn().map_err(|error| {
        Problem::new("node_fault", format!("could not start {:?}: {error}", command.get_program()))
    })?;
    let pid = child.id() as i32;
    let deadline = clock::steady() + timeout as f64;
    let status = loop {
        if let Some(status) = exit_status(pid) {
            break Some(status);
        }
        if clock::steady() > deadline {
            kill_all(pid);
            break None;
        }
        std::thread::sleep(POLL);
    };
    use std::io::Seek;
    let mut text = Vec::new();
    let _ = out.rewind();
    let _ = out.read_to_end(&mut text);
    let mut text = String::from_utf8_lossy(&text).into_owned();
    if status.is_none() {
        text.push_str(&format!("\n[stopped after {timeout}s]"));
    }
    Ok((status == Some(Exit::Code(0)), text))
}

fn tempfile_like() -> Result<File, Problem> {
    let path = std::env::temp_dir().join(format!("sendit-{}", seal::random_key()));
    let file = OpenOptions::new().read(true).append(true).create_new(true).open(&path);
    let _ = fs::remove_file(&path);
    file.map_err(machine_problem("could not capture output"))
}

impl Agent {
    /// Unpack a code bundle once and reuse the folder.
    pub fn unpack(&self, blob: &BlobSource) -> io::Result<PathBuf> {
        self.blobs.ensure(blob)?;
        let target = self.dir.join("code").join(&blob.sha256);
        let _one_at_a_time = self.building.lock().unwrap();
        if target.is_dir() {
            return Ok(target);
        }
        let partial = self.dir.join("code").join(format!(".{}", blob.sha256));
        let _ = fs::remove_dir_all(&partial);
        fs::create_dir_all(&partial)?;
        let stream = flate2::read::GzDecoder::new(self.blobs.open(&blob.sha256)?);
        tar::Archive::new(stream).unpack(&partial)?;
        fs::rename(&partial, &target)?;
        Ok(target)
    }

    /// Build the Python environment once, then return the interpreter to use.
    pub fn python(
        &self,
        setup: Option<&EnvironmentSetup>,
        fallback: &[String],
    ) -> Result<(Vec<String>, &'static str), Problem> {
        let Some(setup) = setup else { return Ok((fallback.to_vec(), "system")) };
        let _one_at_a_time = self.setting_up.lock().unwrap();
        // Layer B: verify pre-baked venv `.sendit-env.json` against exact lockfile SHA-256.
        if let (Some(baked), Some(expected_lock)) = (&setup.baked_venv, &setup.lock_sha256) {
            let baked_path = Path::new(baked);
            let meta_path = baked_path.join(".sendit-env.json");
            let py_path = baked_path.join("bin/python");
            if py_path.is_file()
                && let Ok(raw) = fs::read_to_string(&meta_path)
                && let Ok(meta) = serde_json::from_str::<Value>(&raw)
                && meta["lock_sha256"].as_str() == Some(expected_lock.as_str())
                && setup
                    .python_version
                    .as_ref()
                    .is_none_or(|v| meta["python"].as_str() == Some(v.as_str()))
            {
                return Ok((vec![py_path.to_string_lossy().into_owned()], "baked"));
            }
            eprintln!(
                "baked_image is stale or missing for current lockfile; falling back to runtime install — run 'sendit image bake' to update"
            );
        }
        // Layer A: optional shared cache volume (UV_CACHE_DIR + atomic `.complete` venv).
        let cache_root = setup
            .cache_dir
            .as_ref()
            .map(PathBuf::from)
            .filter(|root| fs::create_dir_all(root.join("venvs")).is_ok());
        if let Some(root) = &cache_root {
            prune_stale_tmp_dirs(&root.join("venvs"), Duration::from_secs(1800));
            let shared_env = root.join("venvs").join(&setup.key);
            let complete = shared_env.join(".complete");
            if complete.is_file()
                && let Ok(marker) = fs::read_to_string(&complete)
                && setup.lock_sha256.as_ref().is_none_or(|want| marker.trim() == want.as_str())
                && shared_env.join(&setup.python).is_file()
            {
                return Ok((
                    vec![shared_env.join(&setup.python).to_string_lossy().into_owned()],
                    "cached",
                ));
            }
        }
        let target_folder = cache_root
            .as_ref()
            .map(|root| root.join("venvs").join(&setup.key))
            .unwrap_or_else(|| self.dir.join("env").join(&setup.key));
        let ready = if cache_root.is_some() {
            target_folder.join(".complete")
        } else {
            target_folder.join(".ready")
        };
        let installed = !ready.exists();
        if installed {
            let local = machine_problem("could not build the environment");
            let staging = if cache_root.is_some() {
                target_folder.parent().unwrap_or(&self.dir).join(format!(
                    "{}.tmp.{}",
                    setup.key,
                    std::process::id()
                ))
            } else {
                target_folder.clone()
            };
            let _ = fs::remove_dir_all(&staging);
            fs::create_dir_all(&staging).map_err(&local)?;
            let source = self
                .unpack(&setup.archive)
                .map_err(|error| Problem::new("transfer", error.to_string()))?;
            for entry in fs::read_dir(source).map_err(&local)?.flatten() {
                fs::copy(entry.path(), staging.join(entry.file_name())).map_err(&local)?;
            }
            let mut command = Command::new(&setup.command[0]);
            command.args(&setup.command[1..]).current_dir(&staging);
            if let Some(root) = &cache_root
                && setup.uv_cache
            {
                let uv_dir = root.join("uv");
                if fs::create_dir_all(&uv_dir).is_ok() {
                    command.env("UV_CACHE_DIR", &uv_dir);
                }
            }
            let (ok, text) = run_command(command, 3600)?;
            if !ok {
                if cache_root.is_some() {
                    let _ = fs::remove_dir_all(&staging);
                }
                return Err(Problem {
                    kind: "preflight",
                    message: "the Python environment could not be built".into(),
                    traceback: tail(&text),
                });
            }
            let marker_body = setup.lock_sha256.as_deref().unwrap_or("");
            if cache_root.is_some() {
                fs::write(staging.join(".complete"), marker_body).map_err(&local)?;
                if fs::rename(&staging, &target_folder).is_err() {
                    let _ = fs::remove_dir_all(&staging);
                    if !target_folder.join(".complete").is_file() {
                        return Err(Problem::new(
                            "node_fault",
                            "could not publish cached environment",
                        ));
                    }
                }
            } else {
                fs::write(&ready, marker_body).map_err(&local)?;
            }
        }
        let interpreter = target_folder.join(&setup.python);
        if !interpreter.is_file()
            || !fs::read_to_string(&ready)
                .is_ok_and(|s| s.trim() == setup.lock_sha256.as_deref().unwrap_or(""))
        {
            return Err(Problem::new("preflight", "environment lock or interpreter mismatch"));
        }
        Ok((
            vec![interpreter.to_string_lossy().into_owned()],
            if installed { "installed" } else { "cached" },
        ))
    }

    /// Run the self-test that a machine must pass before it gets work.
    pub fn check(&self, plan: &Preparation) -> Result<(String, Value), Problem> {
        let code = plan
            .code
            .as_ref()
            .map(|blob| self.unpack(blob))
            .transpose()
            .map_err(|error| Problem::new("transfer", error.to_string()))?;
        let start = clock::steady();
        let (python, source) = self.python(plan.setup.as_ref(), &plan.python)?;
        let setup = plan.setup.as_ref();
        let runtime = json!({
            "source":source,
            "lock_sha256": setup.and_then(|s|s.lock_sha256.as_ref()),
            "python": setup.and_then(|s|s.python_version.as_ref()),
            "fallback": setup.is_some_and(|s| s.baked_venv.is_some()) && source!="baked",
            "setup_seconds": clock::steady()-start,
            "capabilities":crate::telemetry::CAPABILITIES,
        });
        if let Some(saved) = &plan.compiled {
            // Only a head start. Without it the first job compiles as usual.
            let _ = self.compiled.restore(&self.blobs, saved);
        }
        let mut words = plan.command.clone();
        if words.first().is_some_and(|w| w == "python" || w == "python3") && !python.is_empty() {
            words.splice(0..1, python);
        }
        if words.is_empty() {
            return Ok((String::new(), runtime));
        }
        let mut command = Command::new(&words[0]);
        command.args(&words[1..]).env_clear();
        for name in KEPT_ENV {
            if let Ok(value) = std::env::var(name) {
                command.env(name, value);
            }
        }
        command.env("PYTHONDONTWRITEBYTECODE", "1").envs(&plan.env);
        if let Some(code) = &code {
            command.env("PYTHONPATH", code).current_dir(code);
        }
        let (ok, text) = run_command(command, plan.timeout)?;
        if ok {
            return Ok((tail(&text), runtime));
        }
        Err(Problem {
            kind: "preflight",
            message: "the self-test failed".into(),
            traceback: self.hide_secrets(&tail(&text)),
        })
    }
}

fn tail(text: &str) -> String {
    let start = text.len().saturating_sub(8000);
    let start = (start..text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(text.len());
    text[start..].to_owned()
}

/// Lazily prune stale `.tmp.*` staging directories left by crashed pods.
fn prune_stale_tmp_dirs(parent: &Path, max_age: Duration) {
    let Ok(entries) = fs::read_dir(parent) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().contains(".tmp.") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(modified) = meta.modified() else { continue };
        if modified.elapsed().is_ok_and(|age| age >= max_age) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// A short, stable name for a folder, used for socket paths, which must be short.
pub fn short_name(path: &Path) -> String {
    hex(&Sha256::digest(path.as_os_str().as_encoded_bytes()))[..16].to_owned()
}
