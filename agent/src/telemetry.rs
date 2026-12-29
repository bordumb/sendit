//! Optional, bounded, numeric-only phase records. Never read experiment logs or scores.
use crate::wire::RankPlan;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub const MARKER: &str = "sendit-timing-v1";
pub const CAPABILITIES: &[&str] = &["phase_v1", "runtime_v1", "ranges_v1", "stage_output"];
const MAX: usize = 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Span {
    id: u32,
    parent: Option<u32>,
    name: String,
    start: f64,
    end: f64,
    bytes: Option<u64>,
    items: Option<u64>,
    ok: bool,
}

/// The shim and agent use CLOCK_BOOTTIME on Linux and CLOCK_MONOTONIC on macOS.
pub fn read(folder: &Path, ranks: &RankPlan, began: f64, ended: f64) -> Value {
    let mut spans = Vec::new();
    let mut incomplete = ranks.processes_per_node > 64;
    for local in 0..ranks.processes_per_node.min(64) {
        let path = folder.join(format!("phase-{local}.jsonl"));
        let mut raw = String::new();
        let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        else {
            continue;
        };
        if !file.metadata().is_ok_and(|m| m.is_file())
            || file.take(512 * 1024).read_to_string(&mut raw).is_err()
        {
            incomplete = true;
            continue;
        }
        for line in raw.lines() {
            if spans.len() >= MAX {
                incomplete = true;
                break;
            }
            let Ok(mut span) = serde_json::from_str::<Span>(line) else {
                incomplete = true;
                continue;
            };
            let known = matches!(
                span.name.as_str(),
                "training"
                    | "evaluation"
                    | "warmup"
                    | "encoding"
                    | "verification"
                    | "analysis"
                    | "wait"
                    | "finalization"
                    | "artifact_transfer"
            );
            if !(known && began <= span.start && span.start <= span.end && span.end <= ended) {
                incomplete = true;
                continue;
            }
            span.start -= began;
            span.end -= began;
            let mut row = json!(span);
            row["rank"] = json!(
                u64::from(ranks.node_rank) * u64::from(ranks.processes_per_node) + u64::from(local)
            );
            spans.push(row);
        }
    }
    json!({"version":1,"incomplete":incomplete,"spans":spans})
}
