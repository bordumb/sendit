//! A numbered, durable event log that any reconnecting coordinator can replay.

use crate::clock;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

struct Inner {
    file: File,
    end: u64,
    last: u64,
}

pub struct EventLog {
    path: PathBuf,
    inner: Mutex<Inner>,
    grew: Condvar,
}

impl EventLog {
    /// Open the log, dropping a half-written last line left by a crash.
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file =
            OpenOptions::new().create(true).read(true).append(true).mode_private().open(path)?;
        let mut good = 0u64;
        let mut last = 0u64;
        let mut reader = BufReader::new(File::open(path)?);
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line).unwrap_or(0);
            if read == 0 || !line.ends_with('\n') {
                break;
            }
            let Ok(value) = serde_json::from_str::<Value>(&line) else { break };
            last = value["seq"].as_u64().unwrap_or(last);
            good += read as u64;
        }
        file.set_len(good)?;
        file.seek(SeekFrom::End(0))?;
        Ok(Self {
            path: path.to_owned(),
            inner: Mutex::new(Inner { file, end: good, last }),
            grew: Condvar::new(),
        })
    }

    /// Append one event and wake every listener.
    pub fn emit(&self, kind: &str, job: Option<(&str, u32)>, data: Value) -> u64 {
        let mut inner = self.inner.lock().unwrap();
        let seq = inner.last + 1;
        let mut line = json!({
            "seq": seq,
            "time": clock::wall(),
            "type": kind,
            "job_id": job.map(|j| j.0),
            "attempt": job.map(|j| j.1),
            "data": data,
        })
        .to_string();
        line.push('\n');
        // A full disk must not stop the machine from being released, so carry on.
        if inner.file.write_all(line.as_bytes()).is_ok() {
            if kind != "log" && kind != "metrics" {
                let _ = inner.file.sync_data();
            }
            inner.last = seq;
            inner.end += line.len() as u64;
        }
        self.grew.notify_all();
        seq
    }

    pub fn last(&self) -> u64 {
        self.inner.lock().unwrap().last
    }

    /// Return new complete lines after `offset`, waiting up to `wait` for some.
    pub fn read_from(&self, offset: u64, wait: Duration) -> io::Result<(Vec<u8>, u64)> {
        let end = {
            let mut inner = self.inner.lock().unwrap();
            if inner.end <= offset {
                inner = self.grew.wait_timeout(inner, wait).unwrap().0;
            }
            inner.end
        };
        if end <= offset {
            return Ok((Vec::new(), offset));
        }
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::new();
        file.take(end - offset).read_to_end(&mut bytes)?;
        Ok((bytes, end))
    }

    /// Find where events after `seq` begin.
    pub fn offset_after(&self, seq: u64) -> io::Result<u64> {
        let mut reader = BufReader::new(File::open(&self.path)?);
        let mut offset = 0u64;
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line)?;
            if read == 0 {
                return Ok(offset);
            }
            // Skip malformed or partial lines so replay can continue from the next valid event.
            let Ok(value) = serde_json::from_str::<Value>(&line) else {
                offset += read as u64;
                continue;
            };
            if value["seq"].as_u64().unwrap_or(0) > seq {
                return Ok(offset);
            }
            offset += read as u64;
        }
    }

    /// Attempts that started and never ended, for example because the agent died.
    pub fn unfinished(&self) -> io::Result<Vec<(String, u32)>> {
        let mut open: Vec<(String, u32)> = Vec::new();
        for line in BufReader::new(File::open(&self.path)?).lines() {
            // Skip malformed lines (e.g. a partial write on a full disk) during crash recovery.
            let Ok(value) = serde_json::from_str::<Value>(&line?) else { continue };
            let Some(id) = value["job_id"].as_str() else { continue };
            let entry = (id.to_owned(), value["attempt"].as_u64().unwrap_or(0) as u32);
            match value["type"].as_str().unwrap_or("") {
                "accepted" => open.push(entry),
                "finished" | "failed" => open.retain(|item| *item != entry),
                _ => {}
            }
        }
        Ok(open)
    }
}

trait PrivateMode {
    fn mode_private(&mut self) -> &mut Self;
}

impl PrivateMode for OpenOptions {
    fn mode_private(&mut self) -> &mut Self {
        use std::os::unix::fs::OpenOptionsExt;
        self.mode(0o600)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_starts_after_the_last_seen_event() {
        let dir = tempfile::tempdir().unwrap();
        let log = EventLog::open(&dir.path().join("e")).unwrap();
        for n in 0..3 {
            log.emit("x", None, json!({ "n": n }));
        }
        let offset = log.offset_after(2).unwrap();
        let (bytes, _) = log.read_from(offset, Duration::ZERO).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(text.lines().count(), 1);
        assert!(text.contains("\"seq\":3"));
    }

    #[test]
    fn a_torn_last_line_is_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("e");
        EventLog::open(&path).unwrap().emit("x", None, Value::Null);
        OpenOptions::new().append(true).open(&path).unwrap().write_all(b"{\"seq\":2,\"ti").unwrap();
        let log = EventLog::open(&path).unwrap();
        assert_eq!(log.last(), 1);
        assert_eq!(log.emit("y", None, Value::Null), 2);
    }
}
