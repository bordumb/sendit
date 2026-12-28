//! The state one agent keeps: its lease, its jobs and who may give it orders.

use crate::blobs::{Blobs, hex};
use crate::clock;
use crate::compile::{CompileCache, SETTLED};
use crate::events::EventLog;
use crate::machine;
use crate::wire::{JobOrder, PROTOCOL};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone)]
pub struct Stop {
    pub reason: String,
    pub grace: f64,
    pub checkpoint: bool,
}

/// The parts of a running attempt that other threads may touch.
#[derive(Default)]
pub struct Handle {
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
    pub fn new(vram_limit_mib: Option<f64>, gpus: Vec<u32>) -> Self {
        Self { vram_limit_mib, gpus, ..Self::default() }
    }

    pub fn stop(&self, stop: Stop) {
        let mut slot = self.stop.lock().unwrap();
        // A second, shorter deadline replaces the first. A longer one does not.
        if slot.as_ref().is_none_or(|old| stop.grace < old.grace) {
            *slot = Some(stop);
        }
    }

    pub fn stopping(&self) -> Option<Stop> {
        self.stop.lock().unwrap().clone()
    }

    pub fn add_rank(&self, stream: UnixStream) {
        self.ranks.lock().unwrap().push(stream);
    }

    pub fn clear_ranks(&self) {
        self.ranks.lock().unwrap().clear();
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

    pub fn mean_busy(&self) -> Option<f64> {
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

    pub fn peak_gpu_mib(&self) -> f64 {
        *self.peak_gpu_mib.lock().unwrap()
    }

    pub fn take_over_memory(&self) -> Option<String> {
        self.over_memory.lock().unwrap().take()
    }
}

/// A short, stable name for a folder, used for socket paths, which must be short.
pub fn short_name(path: &Path) -> String {
    hex(&Sha256::digest(path.as_os_str().as_encoded_bytes()))[..16].to_owned()
}

#[derive(Deserialize)]
struct SavedState {
    epoch: u64,
    ends_wall: f64,
}

fn load_saved_state(path: &Path) -> io::Result<Option<SavedState>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(io::Error::new(
                error.kind(),
                format!("could not read {}: {error}", path.display()),
            ));
        }
    };
    let state: SavedState = serde_json::from_slice(&bytes).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corrupt agent state in {}: {error}", path.display()),
        )
    })?;
    if !state.ends_wall.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corrupt agent state in {}: ends_wall must be finite", path.display()),
        ));
    }
    Ok(Some(state))
}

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
        let saved = load_saved_state(&options.dir.join("state.json"))?;
        // A restart must never extend a lease that was already running.
        let (epoch, left) = match saved {
            Some(state) => (state.epoch, state.ends_wall - clock::wall()),
            None => (0, options.lease_seconds),
        };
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
                epoch,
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

    /// Record an attempt as running. Asking twice for the same one returns `Ok(None)`.
    pub fn accept_job(&self, order: &JobOrder) -> Result<Option<Arc<Handle>>, String> {
        let name = (order.job_id.clone(), order.attempt);
        if !crate::blobs::valid_hash(&order.job_id) {
            return Err("invalid job ID".into());
        }
        if self.lease.lock().unwrap().draining {
            return Err("this machine is stopping".into());
        }
        let handle =
            Arc::new(Handle::new(order.vram_limit_gb.map(|gb| gb * 1024.0), order.gpus.clone()));
        {
            let mut running = self.running.lock().unwrap();
            if running.contains_key(&name) {
                return Ok(None);
            }
            let marker = self.dir.join("work").join(format!(".{}-{}", name.0, name.1));
            if fs::OpenOptions::new().write(true).create_new(true).open(marker).is_err() {
                return Ok(None);
            }
            running.insert(name.clone(), handle.clone());
        }
        self.events.emit("accepted", Some((&name.0, name.1)), json!({ "key": order.key }));
        Ok(Some(handle))
    }

    pub fn finish_job(&self, id: &str, attempt: u32) {
        self.running.lock().unwrap().remove(&(id.to_owned(), attempt));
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
                machine::kill_all(pid);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_options(dir: &Path, lease_seconds: f64) -> Options {
        Options {
            dir: dir.to_owned(),
            node: "test-node".into(),
            lease_seconds,
            on_expire: None,
            shared_store: None,
        }
    }

    #[test]
    fn missing_state_starts_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let agent = Agent::new(test_options(dir.path(), 3600.0)).unwrap();
        assert!(agent.in_charge(0));
        assert!(agent.lease_left() > 3500.0 && agent.lease_left() <= 3600.5);
        assert!(dir.path().join("state.json").is_file());
    }

    #[test]
    fn corrupt_state_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let state_path = dir.path().join("state.json");
        fs::write(&state_path, b"{not valid json").unwrap();

        let err = match Agent::new(test_options(dir.path(), 3600.0)) {
            Ok(_) => panic!("corrupt state.json must fail closed"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("corrupt agent state"));
        assert_eq!(fs::read(&state_path).unwrap(), b"{not valid json");
    }

    #[test]
    fn incomplete_state_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let state_path = dir.path().join("state.json");
        fs::write(&state_path, b"{}").unwrap();

        let err = match Agent::new(test_options(dir.path(), 3600.0)) {
            Ok(_) => panic!("incomplete state.json must fail closed"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&state_path).unwrap(), b"{}");
    }

    #[test]
    fn saved_state_preserves_epoch_and_lease_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let ends_wall = clock::wall() + 600.0;
        fs::write(
            dir.path().join("state.json"),
            json!({ "epoch": 5, "ends_wall": ends_wall }).to_string(),
        )
        .unwrap();

        let agent = Agent::new(test_options(dir.path(), 3600.0)).unwrap();
        assert!(agent.in_charge(5));
        assert!(agent.greet(4).is_err());
        assert!(agent.lease_left() > 500.0 && agent.lease_left() <= 605.0);
    }
}
