//! Files named by their hash: cache, folders, uploads and downloads.

use crate::clock;
use crate::events::EventLog;
use crate::wire::BlobSource;
use base64::Engine;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

static NEXT: AtomicU64 = AtomicU64::new(0);

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn valid_hash(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn copy_hashed(mut input: impl Read, output: &mut impl Write) -> io::Result<(String, u64)> {
    let mut hash = Sha256::new();
    let mut size = 0u64;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            return Ok((hex(&hash.finalize()), size));
        }
        hash.update(&buffer[..read]);
        output.write_all(&buffer[..read])?;
        size += read as u64;
    }
}

pub fn hash_file(path: &Path) -> io::Result<(String, u64)> {
    copy_hashed(File::open(path)?, &mut io::sink())
}

enum Upload {
    Waiting,
    Link(String),
    Refused(String),
    Done,
}

pub struct Blobs {
    root: PathBuf,
    /// A store folder on this machine, when the coordinator shares one.
    shared: Option<PathBuf>,
    uploads: Mutex<HashMap<String, Upload>>,
    changed: Condvar,
    /// Blobs first written by this agent, which it may therefore delete.
    created: Mutex<HashSet<String>>,
    events: Arc<EventLog>,
}

impl Blobs {
    pub fn new(root: PathBuf, shared: Option<PathBuf>, events: Arc<EventLog>) -> io::Result<Self> {
        fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            shared,
            uploads: Mutex::new(HashMap::new()),
            changed: Condvar::new(),
            created: Mutex::new(HashSet::new()),
            events,
        })
    }

    /// Delete local copies of files this agent made that are safely stored elsewhere.
    pub fn forget<'a>(&self, names: impl Iterator<Item = &'a String>) {
        if self.shared.is_some() {
            return;
        }
        let mut created = self.created.lock().unwrap();
        for sha in names {
            if created.remove(sha) {
                let _ = fs::remove_file(self.place(sha));
            }
        }
    }

    fn place(&self, sha: &str) -> PathBuf {
        match &self.shared {
            Some(store) => store.join("blobs").join(&sha[..2]).join(sha),
            None => self.root.join(sha),
        }
    }

    pub fn has(&self, sha: &str) -> bool {
        valid_hash(sha) && self.place(sha).is_file()
    }

    fn temporary(&self) -> PathBuf {
        let base = self.shared.as_ref().map_or(self.root.clone(), |s| s.join("blobs"));
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        base.join(format!(".tmp-{}-{n}", std::process::id()))
    }

    /// Copy a stream in, publishing it only when its hash is known.
    pub fn store(&self, input: impl Read, expected: Option<&str>) -> io::Result<(String, u64)> {
        let temporary = self.temporary();
        let result = (|| {
            let mut file = File::create(&temporary)?;
            let (sha, size) = copy_hashed(input, &mut file)?;
            file.sync_all()?;
            if expected.is_some_and(|want| want != sha) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("got hash {sha}, expected {}", expected.unwrap_or("")),
                ));
            }
            let target = self.place(&sha);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            if expected.is_none() && !target.is_file() {
                self.created.lock().unwrap().insert(sha.clone());
            }
            fs::set_permissions(&temporary, fs::Permissions::from_mode(0o444))?;
            fs::rename(&temporary, target)?;
            Ok((sha, size))
        })();
        let _ = fs::remove_file(&temporary);
        result
    }

    pub fn open(&self, sha: &str) -> io::Result<File> {
        if !valid_hash(sha) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid blob name"));
        }
        File::open(self.place(sha))
    }

    pub fn read(&self, sha: &str) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.open(sha)?.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    /// Store a file or a whole folder. Folders become a sorted list of files.
    pub fn store_path(&self, path: &Path) -> io::Result<BlobSource> {
        let (sha256, size, kind) = if path.is_dir() {
            let mut names = Vec::new();
            walk(path, path, &mut names)?;
            names.sort();
            let mut files = Vec::new();
            for name in names {
                let full = path.join(&name);
                let mode = fs::metadata(&full)?.permissions().mode() & 0o100 != 0;
                let (sha, size) = self.store(File::open(&full)?, None)?;
                files.push(json!({
                    "path": name, "sha256": sha, "size": size, "executable": mode,
                }));
            }
            let listing = json!({ "files": files }).to_string();
            let (sha, size) = self.store(listing.as_bytes(), None)?;
            (sha, size, "tree")
        } else {
            let (sha, size) = self.store(File::open(path)?, None)?;
            (sha, size, "file")
        };
        Ok(BlobSource { sha256, size, kind: kind.into(), link: None, file_links: BTreeMap::new() })
    }

    pub fn tree_files(&self, sha: &str) -> io::Result<Vec<(String, String, bool)>> {
        let listing: Value = serde_json::from_slice(&self.read(sha)?)?;
        let mut files = Vec::new();
        for item in listing["files"].as_array().into_iter().flatten() {
            let path = item["path"].as_str().unwrap_or("").to_owned();
            let inside = Path::new(&path)
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_)));
            if path.is_empty() || !inside {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unsafe path in folder"));
            }
            let sha = item["sha256"].as_str().unwrap_or("").to_owned();
            files.push((path, sha, item["executable"].as_bool().unwrap_or(false)));
        }
        Ok(files)
    }

    /// Make sure a blob and, for folders, everything in it is on this machine.
    pub fn ensure(&self, blob: &BlobSource) -> io::Result<()> {
        self.ensure_one(&blob.sha256, blob.link.as_deref())?;
        if blob.kind == "tree" {
            for (_, sha, _) in self.tree_files(&blob.sha256)? {
                self.ensure_one(&sha, blob.file_links.get(&sha).map(String::as_str))?;
            }
        }
        Ok(())
    }

    fn ensure_one(&self, sha: &str, link: Option<&str>) -> io::Result<()> {
        if self.has(sha) {
            return Ok(());
        }
        let Some(link) = link else {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("{sha} was not sent")));
        };
        let mut problem = String::new();
        for attempt in 0..5u32 {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(250 << attempt));
            }
            match ureq::get(link).timeout(Duration::from_secs(3600)).call() {
                Ok(answer) => match self.store(answer.into_reader(), Some(sha)) {
                    Ok(_) => return Ok(()),
                    Err(error) => problem = error.to_string(),
                },
                Err(error) => problem = redact(&error.to_string()),
            }
        }
        Err(io::Error::other(format!("could not download {sha}: {problem}")))
    }

    /// Put a blob at a readable path without copying it.
    pub fn place_at(&self, blob: &BlobSource, target: &Path) -> io::Result<()> {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if blob.kind != "tree" {
            return symlink(self.place(&blob.sha256), target);
        }
        fs::create_dir_all(target)?;
        for (name, sha, executable) in self.tree_files(&blob.sha256)? {
            let full = target.join(&name);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent)?;
            }
            if executable {
                fs::copy(self.place(&sha), &full)?;
                fs::set_permissions(&full, fs::Permissions::from_mode(0o755))?;
            } else {
                symlink(self.place(&sha), &full)?;
            }
        }
        Ok(())
    }

    /// The coordinator says a blob is safely stored, or gives a link to upload to.
    pub fn answer(&self, sha: &str, link: Option<String>) {
        let mut uploads = self.uploads.lock().unwrap();
        uploads.insert(sha.to_owned(), link.map_or(Upload::Done, Upload::Link));
        self.changed.notify_all();
    }

    /// The store will never take this file.
    pub fn refuse(&self, sha: &str, reason: String) {
        self.uploads.lock().unwrap().insert(sha.to_owned(), Upload::Refused(reason));
        self.changed.notify_all();
    }

    /// Send a blob to the store, trying again until it arrives or `give_up` says stop.
    pub fn publish(
        &self,
        blob: &BlobSource,
        job: (&str, u32),
        give_up: &dyn Fn() -> bool,
    ) -> io::Result<()> {
        if self.shared.is_some() {
            return Ok(());
        }
        let mut wanted: Vec<String> = Vec::new();
        if blob.kind == "tree" {
            wanted.extend(self.tree_files(&blob.sha256)?.into_iter().map(|file| file.1));
        }
        // The folder listing goes last, so a stored listing means its files are stored.
        wanted.push(blob.sha256.clone());
        let mut seen = HashSet::new();
        for sha in wanted {
            if seen.insert(sha.clone()) {
                self.publish_one(&sha, job, give_up)?;
            }
        }
        Ok(())
    }

    fn publish_one(
        &self,
        sha: &str,
        job: (&str, u32),
        give_up: &dyn Fn() -> bool,
    ) -> io::Result<()> {
        let size = fs::metadata(self.place(sha))?.len();
        let mut pause = 1u64;
        let mut first_put = None;
        let mut retries = 0u64;
        let mut asked_at = f64::MIN;
        loop {
            if give_up() {
                return Err(io::Error::other("the lease ended before the upload finished"));
            }
            let step = {
                let mut uploads = self.uploads.lock().unwrap();
                match uploads.get(sha) {
                    Some(Upload::Done) => return Ok(()),
                    Some(Upload::Refused(reason)) => {
                        return Err(io::Error::new(io::ErrorKind::InvalidInput, reason.clone()));
                    }
                    Some(Upload::Link(link)) => {
                        let link = link.clone();
                        uploads.insert(sha.to_owned(), Upload::Waiting);
                        Some(link)
                    }
                    _ => {
                        if clock::steady() - asked_at > 60.0 {
                            uploads.insert(sha.to_owned(), Upload::Waiting);
                            drop(uploads);
                            self.events.emit(
                                "blob_ready",
                                Some(job),
                                json!({ "sha256": sha, "size": size }),
                            );
                            asked_at = clock::steady();
                            uploads = self.uploads.lock().unwrap();
                        }
                        let _unused =
                            self.changed.wait_timeout(uploads, Duration::from_millis(500)).unwrap();
                        None
                    }
                }
            };
            if let Some(link) = step {
                let mut request = ureq::put(&link).set("Content-Length", &size.to_string());
                // The link may insist on the checksum, so the store can refuse other bytes.
                if link.contains("x-amz-checksum-sha256") {
                    request = request.set("x-amz-checksum-sha256", &checksum(sha));
                }
                let start = *first_put.get_or_insert_with(clock::steady);
                if send_direct(request, self.open(sha)?, give_up)? {
                    let end = clock::steady();
                    self.events.emit(
                        "blob_sent",
                        Some(job),
                        json!({
                            "sha256": sha, "size": size, "bytes": size, "mode": "direct", "direction": "put",
                            "start": start, "end": end, "seconds": end - start, "retries": retries,
                        }),
                    );
                    self.answer(sha, None);
                    return Ok(());
                }
                retries += 1;
                for _ in 0..(pause * 10) {
                    if give_up() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                pause = (pause * 2).min(30);
                asked_at = f64::MIN;
            }
        }
    }
}

/// A direct PUT may block in the HTTP client even after the job has been
/// cancelled. The waiting job must still release its lease. A late response can
/// never mark this digest stored or publish a manifest on the agent's behalf.
fn send_direct(request: ureq::Request, file: File, give_up: &dyn Fn() -> bool) -> io::Result<bool> {
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    std::thread::Builder::new().spawn(move || {
        let sent = request.timeout(Duration::from_secs(3600)).send(file);
        let _ = send.send(sent.is_ok());
    })?;
    loop {
        if give_up() {
            return Err(io::Error::other("upload cancelled"));
        }
        match receive.recv_timeout(Duration::from_millis(100)) {
            Ok(sent) => return Ok(sent),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => return Err(io::Error::other("upload worker stopped")),
        }
    }
}

/// The hash as S3 writes it.
fn checksum(sha: &str) -> String {
    let bytes: Vec<u8> = (0..sha.len() / 2)
        .filter_map(|n| u8::from_str_radix(&sha[2 * n..2 * n + 2], 16).ok())
        .collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Links carry signatures, so they never appear in messages.
fn redact(text: &str) -> String {
    text.split_whitespace()
        .map(|word| if word.contains("://") { "<link>" } else { word })
        .collect::<Vec<_>>()
        .join(" ")
}

fn walk(base: &Path, folder: &Path, names: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        if path.is_dir() {
            walk(base, &path, names)?;
        } else if let Ok(name) = path.strip_prefix(base) {
            let text = name.to_str().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "file names must be valid UTF-8")
            })?;
            names.push(text.to_owned());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blobs(dir: &Path) -> Blobs {
        let events = Arc::new(EventLog::open(&dir.join("events")).unwrap());
        Blobs::new(dir.join("blobs"), None, events).unwrap()
    }

    #[test]
    fn folders_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("out");
        fs::create_dir_all(source.join("a/b")).unwrap();
        fs::write(source.join("a/b/c.txt"), "hi").unwrap();
        fs::write(source.join("z"), "zz").unwrap();
        let blobs = blobs(dir.path());
        let first = blobs.store_path(&source).unwrap();
        assert_eq!(first, blobs.store_path(&source).unwrap());
        let copy = dir.path().join("copy");
        blobs.place_at(&first, &copy).unwrap();
        assert_eq!(fs::read_to_string(copy.join("a/b/c.txt")).unwrap(), "hi");
    }

    #[test]
    fn wrong_bytes_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = blobs(dir.path());
        assert!(blobs.store(&b"data"[..], Some(&"0".repeat(64))).is_err());
        assert_eq!(fs::read_dir(dir.path().join("blobs")).unwrap().count(), 0);
    }

    #[test]
    fn links_never_reach_messages() {
        assert_eq!(redact("https://x.test/a?sig=1: status 403"), "<link> status 403");
    }
}
