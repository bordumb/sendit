//! Closed files of a declared directory may travel before the producer finishes.
//! The pending manifest belongs only to this attempt. Only immutable, hash-addressed
//! bytes enter the private cache early, never a tree, result or checkpoint.

use super::{Agent, BlobSource, Handle, JobOrder, Problem, clock};
use crate::blobs::hash_file;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

const MAX_PARTS: usize = 4096;
const MAX_BYTES: u64 = 128 << 20;

#[derive(Default)]
pub(super) struct Staging {
    outputs: BTreeMap<String, Directory>,
    sender: Option<SyncSender<BlobSource>>,
    worker: Option<JoinHandle<io::Result<()>>>,
    invalid: bool,
}

struct Directory {
    order: Vec<String>,
    files: BTreeMap<String, (BlobSource, bool)>,
}

#[derive(Default)]
pub struct Scope {
    id: String,
    attempt: u32,
    pub(super) epoch: u64,
    deadline: f64,
    outputs: BTreeMap<String, String>,
    pub obsolete: AtomicBool,
    pub intervals: Mutex<Vec<Value>>,
    active: AtomicBool,
    pending: Mutex<Staging>,
}

fn invalid(text: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, text)
}

fn safe(name: &str) -> bool {
    name.len() <= 512 && name.split('/').all(|s| !matches!(s, "" | "." | ".."))
}

fn check_path(path: &Path) -> io::Result<bool> {
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || metadata.len() > MAX_BYTES {
        return Err(invalid("a part must be a regular file of at most 128 MiB"));
    }
    Ok(metadata.permissions().mode() & 0o100 != 0)
}

fn list(root: &Path, prefix: &str, files: &mut HashSet<String>) -> io::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name().into_string().map_err(|_| invalid("invalid part ID"))?;
        let id = format!("{prefix}{name}");
        let kind = entry.file_type()?;
        if kind.is_dir() && safe(&id) {
            list(&entry.path(), &format!("{id}/"), files)?;
        } else if !kind.is_file() || !files.remove(&id) {
            return Err(invalid("unexpected file or link in a staged directory"));
        }
    }
    Ok(())
}

impl Scope {
    pub fn new(order: &JobOrder, epoch: u64) -> Self {
        let mut scope =
            Self { id: order.job_id.clone(), attempt: order.attempt, epoch, ..Self::default() };
        if order.ranks.node_rank == 0 && order.ranks.nodes == 1 {
            for output in &order.outputs {
                scope.outputs.insert(output.name.clone(), output.path.clone());
            }
        }
        scope.deadline = clock::steady() + order.timeout as f64;
        scope
    }

    pub fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn interrupted(&self, agent: &Agent, handle: &Handle) -> bool {
        agent.expired()
            || (self.active()
                && (self.obsolete.load(Ordering::Acquire)
                    || !agent.in_charge(self.epoch)
                    || handle.stopping().is_some()
                    || clock::steady() >= self.deadline))
    }

    pub fn request(
        &self,
        agent: &Arc<Agent>,
        handle: &Arc<Handle>,
        scratch: &Path,
        message: &Value,
    ) -> io::Result<()> {
        self.active.store(true, Ordering::Release);
        let mut pending = self.pending.lock().unwrap();
        if pending.invalid || self.interrupted(agent, handle) {
            return Err(invalid("stale or invalid output submission"));
        }
        let result = self.submit(agent, handle, scratch, message, &mut pending);
        pending.invalid |= result.is_err();
        result
    }

    fn submit(
        &self,
        agent: &Arc<Agent>,
        handle: &Arc<Handle>,
        scratch: &Path,
        message: &Value,
        pending: &mut Staging,
    ) -> io::Result<()> {
        let name = message["output"].as_str().unwrap_or("");
        let root = self
            .outputs
            .get(name)
            .filter(|s| safe(s))
            .ok_or_else(|| invalid("undeclared output"))?;
        if message["type"] == "declare_output" {
            let ids: Vec<String> = serde_json::from_value(message["ids"].clone())?;
            if let Some(dir) = pending.outputs.get(name) {
                return if dir.order == ids {
                    Ok(())
                } else {
                    Err(invalid("conflicting output order"))
                };
            }
            let count: usize = pending.outputs.values().map(|dir| dir.order.len()).sum();
            if ids.is_empty()
                || ids.len() + count > MAX_PARTS
                || ids.iter().any(|id| !safe(id))
                || ids.iter().collect::<HashSet<_>>().len() != ids.len()
            {
                return Err(invalid("invalid or duplicate output IDs (limit 4096 parts per job)"));
            }
            pending.outputs.insert(name.into(), Directory { order: ids, files: BTreeMap::new() });
            return Ok(());
        }
        let id = message["id"].as_str().unwrap_or("");
        let dir = pending
            .outputs
            .get_mut(name)
            .filter(|dir| dir.order.iter().any(|s| s == id))
            .ok_or_else(|| invalid("undeclared part ID"))?;
        let path = scratch.join(root).join(id);
        if message["path"].as_str() != path.to_str() || path.canonicalize()? != path {
            return Err(invalid("part must be at its declared path without links"));
        }
        let executable = check_path(&path)?;
        if let Some((old, mode)) = dir.files.get(id) {
            let (digest, size) = hash_file(&path)?;
            return if old.sha256 == digest && old.size == size && *mode == executable {
                Ok(())
            } else {
                Err(invalid("part changed after staging"))
            };
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&path)?;
        let (sha256, size) = agent.blobs.store(file.take(MAX_BYTES + 1), None)?;
        if size > MAX_BYTES {
            return Err(invalid("part changed during staging"));
        }
        let blob = BlobSource {
            sha256,
            size,
            kind: "file".into(),
            link: None,
            file_links: BTreeMap::new(),
        };
        // A rendezvous channel holds no backlog. At most one part is transferring
        // and one more is being snapshotted or waiting for the uploader.
        if pending.sender.is_none() {
            let (send, receive) = sync_channel::<BlobSource>(0);
            let (agent, handle) = (agent.clone(), handle.clone());
            pending.worker = Some(thread::Builder::new().spawn(move || {
                let scope = &handle.staging;
                let job = (scope.id.as_str(), scope.attempt);
                for blob in receive {
                    let start = clock::steady();
                    let result =
                        agent.blobs.publish(&blob, job, &|| scope.interrupted(&agent, &handle));
                    scope.intervals.lock().unwrap().push(json!({
                        "start": start, "end": clock::steady(), "bytes": blob.size,
                        "ok": result.is_ok(),
                    }));
                    result?;
                }
                Ok(())
            })?);
            pending.sender = Some(send);
        }
        pending
            .sender
            .as_ref()
            .unwrap()
            .send(blob.clone())
            .map_err(|_| invalid("part upload stopped"))?;
        dir.files.insert(id.into(), (blob, executable));
        Ok(())
    }

    pub(super) fn finish(&self, ok: bool) -> Result<Staging, Problem> {
        if !ok {
            self.obsolete.store(true, Ordering::Release);
        }
        let mut pending = std::mem::take(&mut *self.pending.lock().unwrap());
        pending.sender.take();
        if let Some(worker) = pending.worker.take() {
            worker
                .join()
                .map_err(|_| Problem::new("invalid_output", "part uploader stopped"))?
                .map_err(problem)?;
        }
        if pending.invalid {
            return Err(Problem::new("invalid_output", "invalid output submission"));
        }
        Ok(pending)
    }
}

pub(super) fn problem(error: io::Error) -> Problem {
    let full = error.raw_os_error() == Some(libc::ENOSPC);
    Problem::new(if full { "disk_full" } else { "invalid_output" }, error.to_string())
}

impl Staging {
    pub fn manifest(
        &self,
        name: &str,
        path: &Path,
        agent: &Agent,
    ) -> io::Result<Option<BlobSource>> {
        let Some(dir) = self.outputs.get(name) else { return Ok(None) };
        if dir.files.len() != dir.order.len() || path.canonicalize()? != path {
            return Err(invalid("missing parts or linked output directory"));
        }
        let mut missing = dir.order.iter().cloned().collect();
        list(path, "", &mut missing)?;
        if !missing.is_empty() {
            return Err(invalid("a staged file disappeared"));
        }
        let mut files = Vec::new();
        for id in &dir.order {
            let (blob, executable) = &dir.files[id];
            let file = path.join(id);
            let (digest, size) = hash_file(&file)?;
            if check_path(&file)? != *executable || digest != blob.sha256 || size != blob.size {
                return Err(invalid("part changed after staging"));
            }
            files.push(
                json!({ "path": id, "sha256": digest, "size": size, "executable": executable }),
            );
        }
        let bytes = serde_json::to_vec(&json!({ "files": files }))?;
        let (sha256, size) = agent.blobs.store(&bytes[..], None)?;
        Ok(Some(BlobSource {
            sha256,
            size,
            kind: "tree".into(),
            link: None,
            file_links: BTreeMap::new(),
        }))
    }
}
