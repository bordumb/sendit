//! One folder of compiled programs per machine, and a gate so that identical jobs started
//! together compile once instead of all at the same time.

use crate::blobs::Blobs;
use crate::clock;
use crate::wire::BlobSource;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, SystemTime};

/// No new compiled file for this long means the compiler has finished.
const QUIET: f64 = 15.0;
/// A file untouched for this long is complete.
pub const SETTLED: f64 = 2.0;
const LARGEST_COPY: u64 = 4 << 30;

type Name = (String, u32);

enum Group {
    Compiling { leader: Name, since: f64 },
    Ready,
}

/// What an attempt found when it reached the gate.
pub struct Turn {
    pub leads: bool,
    pub waited: f64,
}

pub struct CompileCache {
    pub folder: PathBuf,
    groups: Mutex<HashMap<String, Group>>,
    changed: Condvar,
}

impl CompileCache {
    pub fn new(folder: PathBuf) -> io::Result<Self> {
        for (_, name) in VARIABLES {
            fs::create_dir_all(folder.join(name))?;
        }
        Ok(Self { folder, groups: Mutex::new(HashMap::new()), changed: Condvar::new() })
    }

    /// Wait until this program is compiled, or become the one that compiles it.
    pub fn enter(&self, group: &str, me: &Name, limit: f64, stopped: &dyn Fn() -> bool) -> Turn {
        let began = clock::steady();
        let mut groups = self.groups.lock().unwrap();
        loop {
            let now = clock::steady();
            match groups.get(group) {
                None => {
                    let state = Group::Compiling { leader: me.clone(), since: now };
                    groups.insert(group.to_owned(), state);
                    return Turn { leads: true, waited: now - began };
                }
                Some(Group::Compiling { since, .. }) if now - since < limit && !stopped() => {}
                Some(Group::Compiling { .. }) if stopped() => {}
                Some(Group::Compiling { .. }) => {
                    // The first job gave no sign in time. Nobody waits for this program again.
                    groups.insert(group.to_owned(), Group::Ready);
                    self.changed.notify_all();
                }
                Some(Group::Ready) => {}
            }
            if stopped() || matches!(groups.get(group), Some(Group::Ready)) {
                return Turn { leads: false, waited: now - began };
            }
            groups = self.changed.wait_timeout(groups, Duration::from_millis(100)).unwrap().0;
        }
    }

    /// The leader's program is compiled, so everyone may start. True the first time.
    pub fn ready(&self, group: &str, me: &Name) -> bool {
        let mut groups = self.groups.lock().unwrap();
        let mine =
            matches!(groups.get(group), Some(Group::Compiling { leader, .. }) if leader == me);
        if mine {
            groups.insert(group.to_owned(), Group::Ready);
            self.changed.notify_all();
        }
        mine
    }

    /// The leader ended before it compiled anything, so the next job in line takes over.
    pub fn leave(&self, group: &str, me: &Name) {
        let mut groups = self.groups.lock().unwrap();
        if matches!(groups.get(group), Some(Group::Compiling { leader, .. }) if leader == me) {
            groups.remove(group);
            self.changed.notify_all();
        }
    }

    /// Delete what a job may have been writing when it died. JAX writes in place and never
    /// replaces a file that exists, so a half-written one would be useless for good.
    pub fn discard_unfinished(&self) {
        let mut files = Vec::new();
        let _ = list(&self.folder, &mut files);
        for (path, _, _) in files.iter().filter(|(_, _, age)| *age <= SETTLED) {
            let _ = fs::remove_file(path);
        }
    }

    /// Count compiled files, and say how many seconds ago the newest one appeared.
    pub fn look(&self) -> (usize, f64) {
        let mut files = Vec::new();
        let _ = list(&self.folder, &mut files);
        let newest = files.iter().map(|(_, _, age)| *age).fold(f64::INFINITY, f64::min);
        (files.len(), newest)
    }

    /// Whether the compiler added files since `before` and then went quiet.
    pub fn settled(&self, before: usize) -> bool {
        let (files, age) = self.look();
        files > before && age > QUIET
    }

    /// Save a copy of the finished files as a stored folder.
    pub fn copy(&self, blobs: &Blobs, workshop: &Path) -> io::Result<Option<BlobSource>> {
        let mut files = Vec::new();
        list(&self.folder, &mut files)?;
        // A file still being written has a fresh time. It is caught by the next copy.
        files.retain(|(_, _, age)| *age > SETTLED);
        if files.is_empty() || files.iter().map(|f| f.1).sum::<u64>() > LARGEST_COPY {
            return Ok(None);
        }
        let _ = fs::remove_dir_all(workshop);
        for (path, _, _) in &files {
            let inside = path.strip_prefix(&self.folder).map_err(io::Error::other)?;
            let target = workshop.join(inside);
            fs::create_dir_all(target.parent().unwrap_or(workshop))?;
            if fs::hard_link(path, &target).is_err() {
                // Compilers may delete their own old files at any time.
                let _ = fs::copy(path, &target);
            }
        }
        let saved = blobs.store_path(workshop);
        let _ = fs::remove_dir_all(workshop);
        saved.map(Some)
    }

    /// Start from files another machine compiled. Existing files always win.
    pub fn restore(&self, blobs: &Blobs, saved: &BlobSource) -> io::Result<usize> {
        blobs.ensure(saved)?;
        let mut added = 0;
        for (name, sha, _) in blobs.tree_files(&saved.sha256)? {
            let target = self.folder.join(&name);
            if target.exists() {
                continue;
            }
            fs::create_dir_all(target.parent().unwrap_or(&self.folder))?;
            let partial = target.with_extension("sendit-partial");
            io::copy(&mut blobs.open(&sha)?, &mut fs::File::create(&partial)?)?;
            fs::rename(partial, target)?;
            added += 1;
        }
        Ok(added)
    }
}

/// The variables that tell each compiler where to keep its files.
pub const VARIABLES: [(&str, &str); 3] = [
    ("JAX_COMPILATION_CACHE_DIR", "jax"),
    ("TORCHINDUCTOR_CACHE_DIR", "torch"),
    ("TRITON_CACHE_DIR", "triton"),
];

fn list(folder: &Path, files: &mut Vec<(PathBuf, u64, f64)>) -> io::Result<()> {
    for entry in fs::read_dir(folder)?.flatten() {
        let Ok(about) = entry.metadata() else { continue };
        if about.is_dir() {
            let _ = list(&entry.path(), files);
        } else if about.is_file() && !entry.file_name().to_string_lossy().ends_with("partial") {
            let changed = about.modified().unwrap_or(SystemTime::now());
            let age = changed.elapsed().map_or(0.0, |d| d.as_secs_f64());
            files.push((entry.path(), about.len(), age));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn cache() -> (tempfile::TempDir, Arc<CompileCache>) {
        let dir = tempfile::tempdir().unwrap();
        let cache = CompileCache::new(dir.path().join("compiled")).unwrap();
        (dir, Arc::new(cache))
    }

    fn name(n: u32) -> Name {
        ("job".into(), n)
    }

    #[test]
    fn others_wait_for_the_first() {
        let (_dir, cache) = cache();
        assert!(cache.enter("g", &name(1), 9.0, &|| false).leads);
        let other = cache.clone();
        let waiting = std::thread::spawn(move || other.enter("g", &name(2), 9.0, &|| false));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!waiting.is_finished());
        assert!(cache.ready("g", &name(1)));
        assert!(!cache.ready("g", &name(1)));
        let turn = waiting.join().unwrap();
        assert!(!turn.leads && turn.waited >= 0.25);
        assert!(cache.enter("other", &name(3), 9.0, &|| false).leads);
    }

    #[test]
    fn a_failed_first_job_hands_over() {
        let (_dir, cache) = cache();
        cache.enter("g", &name(1), 9.0, &|| false);
        cache.leave("g", &name(1));
        assert!(cache.enter("g", &name(2), 9.0, &|| false).leads);
    }

    #[test]
    fn a_half_written_program_is_not_kept() {
        let (_dir, cache) = cache();
        let old = cache.folder.join("jax/old");
        fs::write(&old, "whole").unwrap();
        let hour_ago = SystemTime::now() - Duration::from_secs(3600);
        fs::File::options().write(true).open(&old).unwrap().set_modified(hour_ago).unwrap();
        fs::write(cache.folder.join("jax/new"), "ha").unwrap();
        cache.discard_unfinished();
        assert!(old.exists() && !cache.folder.join("jax/new").exists());
    }

    #[test]
    fn nobody_waits_longer_than_the_limit() {
        let (_dir, cache) = cache();
        cache.enter("g", &name(1), 0.3, &|| false);
        assert!(!cache.enter("g", &name(2), 0.3, &|| false).leads);
        assert!(cache.enter("g", &name(3), 0.3, &|| false).waited < 0.1);
    }
}
