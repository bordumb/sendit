//! Message shapes shared with the coordinator. See `protocol.schema.json`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub const PROTOCOL: u32 = 1;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct BlobSource {
    pub sha256: String,
    pub size: u64,
    #[serde(default = "file_kind")]
    pub kind: String,
    #[serde(default)]
    pub link: Option<String>,
    #[serde(default)]
    pub file_links: BTreeMap<String, String>,
}

fn file_kind() -> String {
    "file".into()
}

#[derive(Clone, Debug, Deserialize)]
pub struct InputFile {
    pub task: String,
    pub output: String,
    pub filename: String,
    pub blob: BlobSource,
}

#[derive(Clone, Deserialize)]
pub struct DataFile {
    pub alias: String,
    pub filename: String,
    pub blob: BlobSource,
    pub plain_sha256: String,
    #[serde(default)]
    pub key: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OutputWanted {
    pub name: String,
    pub path: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ResumePoint {
    pub step: i64,
    pub blob: BlobSource,
    #[serde(default)]
    pub phase: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RankPlan {
    pub node_rank: u32,
    pub nodes: u32,
    pub processes_per_node: u32,
    pub address: String,
    pub port: u16,
}

#[derive(Clone, Debug, Deserialize)]
pub struct EnvironmentSetup {
    pub key: String,
    pub archive: BlobSource,
    pub command: Vec<String>,
    pub python: String,
    #[serde(default)]
    pub lock_sha256: Option<String>,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub uv_cache: bool,
    #[serde(default)]
    pub baked_venv: Option<String>,
    #[serde(default)]
    pub python_version: Option<String>,
}

#[derive(Clone, Deserialize)]
pub struct JobOrder {
    pub job_id: String,
    pub key: String,
    pub attempt: u32,
    pub entrypoint: String,
    pub stage: String,
    pub task: String,
    pub seed: i64,
    pub seeds: BTreeMap<String, i64>,
    #[serde(default)]
    pub axes: Map<String, Value>,
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub arm: Option<String>,
    pub mode: String,
    #[serde(default)]
    pub code: Option<BlobSource>,
    pub python: Vec<String>,
    #[serde(default)]
    pub setup: Option<EnvironmentSetup>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub secret_names: Vec<String>,
    #[serde(default)]
    pub inputs: Vec<InputFile>,
    #[serde(default)]
    pub records: Map<String, Value>,
    #[serde(default)]
    pub datasets: Vec<DataFile>,
    #[serde(default)]
    pub outputs: Vec<OutputWanted>,
    #[serde(default)]
    pub resume: Option<ResumePoint>,
    pub timeout: u64,
    #[serde(default)]
    pub checkpoint_every: Option<u64>,
    #[serde(default)]
    pub checkpoint_every_steps: Option<i64>,
    #[serde(default = "default_true")]
    pub checkpoint_on_preempt: bool,
    #[allow(dead_code)]
    #[serde(default = "default_keep_last")]
    pub checkpoint_keep_last: u32,
    #[allow(dead_code)]
    #[serde(default = "default_grace")]
    pub checkpoint_grace_seconds: u64,
    #[serde(default)]
    pub checkpoint_stop_at: Option<i64>,
    #[serde(default)]
    pub gpus: Vec<u32>,
    #[serde(default)]
    pub vram_limit_gb: Option<f64>,
    #[serde(default)]
    pub memory_fraction: Option<f64>,
    #[serde(default = "no_launcher")]
    pub launcher: String,
    pub ranks: RankPlan,
    #[serde(default)]
    pub deny_network: bool,
    #[serde(default)]
    pub share_compiled: bool,
    #[serde(default)]
    pub compile_group: Option<String>,
    #[serde(default)]
    pub compile_wait: u64,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub compiler_cache: bool,
}

fn no_launcher() -> String {
    "none".into()
}

fn default_true() -> bool {
    true
}

fn default_keep_last() -> u32 {
    2
}

fn default_grace() -> u64 {
    60
}

#[derive(Clone, Debug, Deserialize)]
pub struct Preparation {
    pub command: Vec<String>,
    pub timeout: u64,
    #[serde(default)]
    pub code: Option<BlobSource>,
    #[serde(default)]
    pub python: Vec<String>,
    #[serde(default)]
    pub setup: Option<EnvironmentSetup>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub compiled: Option<BlobSource>,
}

/// One request line from a coordinator.
#[derive(Deserialize)]
pub struct Request {
    pub id: u64,
    pub op: String,
    #[serde(default)]
    pub args: Value,
}
