//! The state one agent keeps: its lease, its jobs and who may give it orders.

use crate::blobs::Blobs;
use crate::clock;
use crate::compile::{CompileCache, SETTLED};
use crate::events::EventLog;
use crate::jobs::{self, Handle, Stop, short_name};
use crate::machine;
use crate::wire::{JobOrder, PROTOCOL, Preparation};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct Options {
    pub dir: PathBuf,
    pub node: String,
    pub lease_seconds: f64,
    pub on_expire: Option<String>,
    pub shared_store: Option<PathBuf>,
}

struct Lease {
    epoch: u64,
    ends: f64,
    length: f64,
    draining: bool,
    over: bool,
}

pub struct Agent {
    pub dir: PathBuf,
    pub events: Arc<EventLog>,
    pub blobs: Blobs,
    pub compiled: CompileCache,
    pub building: Mutex<()>,
    pub setting_up: Mutex<()>,
    node: String,
    lease: Mutex<Lease>,
    running: Mutex<HashMap<(String, u32), Arc<Handle>>>,
    secrets: Mutex<BTreeMap<String, String>>,
    readings: Mutex<Value>,
    hardware: Value,
    on_expire: Option<String>,
    sockets: AtomicU64,
}

/// A private folder for sockets. Socket paths must stay under about 100 characters.
pub fn socket_folder() -> io::Result<PathBuf> {
    // SAFETY: getuid cannot fail.
    let uid = unsafe { libc::getuid() };
    let folder = PathBuf::from(format!("/tmp/sendit-{uid}"));
    match fs::DirBuilder::new().mode(0o700).create(&folder) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
        _ => {}
    }
    let found = fs::symlink_metadata(&folder)?;
    if !found.is_dir() || found.uid() != uid || found.mode() & 0o077 != 0 {
        return Err(io::Error::other(format!("{} is not private to you", folder.display())));
    }
    Ok(folder)
}

pub fn socket_path(dir: &Path) -> io::Result<PathBuf> {
    Ok(socket_folder()?.join(format!("{}.sock", short_name(&dir.canonicalize()?))))
}

impl Agent {
    pub fn new(options: Options) -> io::Result<Arc<Self>> {
        for name in ["work", "code", "logs", "env"] {
            fs::create_dir_all(options.dir.join(name))?;
        }
        let events = Arc::new(EventLog::open(&options.dir.join("events.jsonl"))?);
        for (id, attempt) in events.unfinished()? {
            events.emit(
                "failed",
                Some((&id, attempt)),
                json!({ "kind": "node_lost", "message": "the agent restarted", "traceback": "" }),
            );
        }
        let blobs =
            Blobs::new(options.dir.join("blobs"), options.shared_store.clone(), events.clone())?;
        let saved: Value = fs::read(options.dir.join("state.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or(Value::Null);
        // A restart must never extend a lease that was already running.
        let left =
            saved["ends_wall"].as_f64().map_or(options.lease_seconds, |ends| ends - clock::wall());
        let compiled = CompileCache::new(options.dir.join("compiled"))?;
        let agent = Arc::new(Self {
            compiled,
            dir: options.dir,
            events,
            blobs,
            building: Mutex::new(()),
            setting_up: Mutex::new(()),
            node: options.node,
            lease: Mutex::new(Lease {
                epoch: saved["epoch"].as_u64().unwrap_or(0),
                ends: clock::steady() + left,
                length: options.lease_seconds,
                draining: false,
                over: false,
            }),
            running: Mutex::new(HashMap::new()),
            secrets: Mutex::new(BTreeMap::new()),
            readings: Mutex::new(json!([])),
            hardware: machine::describe(),
            on_expire: options.on_expire,
            sockets: AtomicU64::new(0),
        });
        agent.remember();
        let keeper = agent.clone();
        std::thread::spawn(move || keeper.keep_lease());
        if agent.hardware["gpus"].as_array().is_some_and(|gpus| !gpus.is_empty()) {
            let watcher = agent.clone();
            std::thread::spawn(move || watcher.watch_gpus());
        }
        Ok(agent)
    }

    fn remember(&self) {
        let lease = self.lease.lock().unwrap();
        let ends_wall = clock::wall() + lease.ends - clock::steady();
        let text = json!({ "epoch": lease.epoch, "ends_wall": ends_wall }).to_string();
        let temporary = self.dir.join(".state.json");
        if fs::write(&temporary, text).is_ok() {
            let _ = fs::rename(temporary, self.dir.join("state.json"));
        }
    }

    pub fn job_socket(&self) -> PathBuf {
        let n = self.sockets.fetch_add(1, Ordering::Relaxed);
        let name = format!("{}-{}-{n}", short_name(&self.dir), std::process::id());
        let folder = socket_folder().unwrap_or_else(|_| self.dir.clone());
        folder.join(name)
    }

    /// Accept a coordinator unless a newer one has already taken over.
    pub fn greet(&self, epoch: u64) -> Result<Value, String> {
        {
            let mut lease = self.lease.lock().unwrap();
            if epoch < lease.epoch {
                return Err(format!("stale_epoch: this machine now answers to {}", lease.epoch));
            }
            lease.epoch = epoch;
        }
        self.remember();
        let running: Vec<Value> = self
            .running
            .lock()
            .unwrap()
            .keys()
            .map(|(id, attempt)| json!({ "job_id": id, "attempt": attempt }))
            .collect();
        Ok(json!({
            "protocol": PROTOCOL,
            "version": env!("CARGO_PKG_VERSION"),
            "node": self.node,
            "hardware": self.hardware,
            "running": running,
            "last_seq": self.events.last(),
            "lease_left": self.lease_left(),
        }))
    }

    pub fn in_charge(&self, epoch: u64) -> bool {
        self.lease.lock().unwrap().epoch == epoch
    }

    pub fn lease_left(&self) -> f64 {
        self.lease.lock().unwrap().ends - clock::steady()
    }

    pub fn expired(&self) -> bool {
        self.lease.lock().unwrap().over
    }

    pub fn renew(&self, seconds: f64) {
        {
            let mut lease = self.lease.lock().unwrap();
            lease.ends = clock::steady() + seconds;
            lease.length = seconds;
            lease.draining = false;
        }
        self.remember();
    }

    pub fn heartbeat(&self) -> Value {
        let running = self.running.lock().unwrap().len();
        let (cpu_percent, ram_gb) = machine::host_load();
        let mut payload = json!({
            "heartbeat": clock::wall(),
            "running": running,
            "lease_left": self.lease_left(),
            "gpus": *self.readings.lock().unwrap(),
        });
        if let Some(cpu) = cpu_percent {
            payload["cpu_percent"] = json!(cpu);
        }
        if let Some(ram) = ram_gb {
            payload["ram_gb"] = json!(ram);
        }
        payload
    }

    pub fn has_secret(&self, name: &str) -> bool {
        self.secrets.lock().unwrap().contains_key(name)
    }

    pub fn set_secrets(&self, values: BTreeMap<String, String>) {
        self.secrets.lock().unwrap().extend(values);
    }

    pub fn secrets(&self, names: &[String]) -> BTreeMap<String, String> {
        let known = self.secrets.lock().unwrap();
        names.iter().filter_map(|n| Some((n.clone(), known.get(n)?.clone()))).collect()
    }

    pub fn hide_secrets(&self, text: &str) -> String {
        let mut text = text.to_owned();
        for (name, value) in self.secrets.lock().unwrap().iter() {
            if value.len() >= 4 {
                text = text.replace(value.as_str(), &format!("[{name}]"));
            }
        }
        text
    }

    /// Start an attempt. Asking twice for the same one starts it once.
    pub fn run(self: &Arc<Self>, order: JobOrder) -> Result<(), String> {
        let name = (order.job_id.clone(), order.attempt);
        if !crate::blobs::valid_hash(&order.job_id) {
            return Err("invalid job ID".into());
        }
        if self.lease.lock().unwrap().draining {
            return Err("this machine is stopping".into());
        }
        let handle = Arc::new(Handle::new(&order, self.lease.lock().unwrap().epoch));
        {
            let mut running = self.running.lock().unwrap();
            if running.contains_key(&name) {
                return Ok(());
            }
            let marker = self.dir.join("work").join(format!(".{}-{}", name.0, name.1));
            if fs::OpenOptions::new().write(true).create_new(true).open(marker).is_err() {
                return Ok(());
            }
            for ((id, attempt), previous) in running.iter() {
                if *id == order.job_id {
                    let older = if *attempt < order.attempt { previous } else { &handle };
                    older.staging.obsolete.store(true, Ordering::Release);
                }
            }
            running.insert(name.clone(), handle.clone());
        }
        self.events.emit("accepted", Some((&name.0, name.1)), json!({ "key": order.key }));
        let agent = self.clone();
        std::thread::spawn(move || {
            jobs::run(&agent, &order, &handle);
            agent.running.lock().unwrap().remove(&name);
        });
        Ok(())
    }

    pub fn prepare(self: &Arc<Self>, plan: Preparation) {
        let agent = self.clone();
        std::thread::spawn(move || {
            let answer = match agent.check(&plan) {
                Ok((output, runtime)) => {
                    json!({ "ok": true, "message": "", "output": output, "runtime":runtime })
                }
                Err(problem) => json!({
                    "ok": false,
                    "kind": problem.kind,
                    "message": problem.message,
                    "output": problem.traceback,
                }),
            };
            agent.events.emit("prepared", None, answer);
        });
    }

    /// Copy the compiled programs to the store, so later machines can start with them.
    pub fn save_compiled(self: &Arc<Self>, key: String) {
        let agent = self.clone();
        std::thread::spawn(move || {
            // The request arrives moments after the last program was written.
            std::thread::sleep(Duration::from_secs_f64(SETTLED + 0.2));
            let Ok(Some(blob)) =
                agent.compiled.copy(&agent.blobs, &agent.dir.join(".compiled-copy"))
            else {
                return;
            };
            if agent.blobs.publish(&blob, ("compiled", 0), &|| agent.expired()).is_ok() {
                agent.events.emit("compiled_saved", None, json!({ "key": key, "blob": blob }));
            }
        });
    }

    pub fn stop(&self, id: &str, attempt: u32, stop: Stop) {
        if let Some(handle) = self.running.lock().unwrap().get(&(id.to_owned(), attempt)) {
            handle.stop(stop);
        }
    }

    pub fn stop_all(&self, stop: &Stop) {
        for handle in self.running.lock().unwrap().values() {
            handle.stop(stop.clone());
        }
    }

    /// Delete an attempt's folder. The coordinator asks only after saving the result.
    pub fn release(&self, id: &str, attempt: u32) {
        if crate::blobs::valid_hash(id) {
            let folder = self.dir.join("work").join(format!("{}-{attempt}", &id[..16]));
            let _ = fs::remove_dir_all(folder);
        }
    }

    pub fn kill_everything(&self) {
        for handle in self.running.lock().unwrap().values() {
            let pid = handle.pid.load(Ordering::SeqCst);
            if pid > 0 {
                jobs::kill_all(pid);
            }
        }
    }

    /// Enforce the lease with no network and no coordinator.
    fn keep_lease(self: Arc<Self>) {
        loop {
            std::thread::sleep(Duration::from_millis(200));
            let (left, window, start_drain) = {
                let mut lease = self.lease.lock().unwrap();
                let left = lease.ends - clock::steady();
                let window = (lease.length * 0.1).clamp(1.0, 120.0);
                let start = left <= window && !lease.draining;
                lease.draining |= start;
                (left, window, start)
            };
            if start_drain {
                self.events.emit("lease_ending", None, json!({ "seconds_left": left }));
                self.stop_all(&Stop {
                    reason: "budget".into(),
                    grace: window * 0.6,
                    checkpoint: true,
                });
            }
            if left <= 0.0 {
                self.lease.lock().unwrap().over = true;
                self.events.emit("lease_over", None, Value::Null);
                self.kill_everything();
                self.leave();
            }
        }
    }

    /// End this agent and, where asked, the machine.
    pub fn leave(&self) -> ! {
        if let Some(command) = &self.on_expire {
            for _ in 0..3 {
                let done = Command::new("/bin/sh").args(["-c", command]).status();
                if done.is_ok_and(|status| status.success()) {
                    break;
                }
                std::thread::sleep(Duration::from_secs(5));
            }
        }
        let _ = socket_path(&self.dir).map(fs::remove_file);
        std::process::exit(0);
    }

    fn watch_gpus(self: Arc<Self>) {
        loop {
            let gpus = machine::gpus();
            *self.readings.lock().unwrap() = gpus
                .iter()
                .map(|g| {
                    json!({
                        "index": g.index,
                        "used_mib": g.used_mib,
                        "total_mib": g.total_mib,
                        "busy": g.busy,
                    })
                })
                .collect();
            for handle in self.running.lock().unwrap().values() {
                let mine = gpus.iter().filter(|gpu| handle.gpus.contains(&gpu.index));
                let busiest = mine.map(|gpu| gpu.busy).fold(f64::NAN, f64::max);
                if busiest.is_finite() {
                    handle.note_gpu_busy(busiest);
                }
            }
            if let Some(used) = machine::gpu_use().filter(|used| !used.is_empty()) {
                let parents = machine::parents();
                for handle in self.running.lock().unwrap().values() {
                    let root = handle.pid.load(Ordering::SeqCst);
                    let mib: f64 = used
                        .iter()
                        .filter(|(pid, _)| {
                            root > 0 && machine::descends_from(**pid, root, &parents)
                        })
                        .map(|(_, mib)| mib)
                        .sum();
                    if mib > 0.0 {
                        handle.note_gpu_use(mib);
                    }
                }
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    }
}
