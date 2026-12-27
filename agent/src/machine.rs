//! What this machine has, and which processes use its GPUs.

use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::{Command, Stdio};

fn smi() -> String {
    std::env::var("SENDIT_NVIDIA_SMI").unwrap_or_else(|_| "nvidia-smi".into())
}

fn output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).stdin(Stdio::null()).stderr(Stdio::null()).output();
    out.ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).into())
}

#[derive(Clone, Debug)]
pub struct Gpu {
    pub index: u32,
    pub model: String,
    pub total_mib: f64,
    pub used_mib: f64,
    pub busy: f64,
    pub driver: String,
}

pub fn gpus() -> Vec<Gpu> {
    let query = "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version";
    let Some(text) = output(&smi(), &[query, "--format=csv,noheader,nounits"]) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| {
            let part: Vec<&str> = line.split(',').map(str::trim).collect();
            Some(Gpu {
                index: part.first()?.parse().ok()?,
                model: (*part.get(1)?).to_owned(),
                total_mib: part.get(2)?.parse().ok()?,
                used_mib: part.get(3)?.parse().unwrap_or(0.0),
                busy: part.get(4)?.parse().unwrap_or(0.0),
                driver: (*part.get(5)?).to_owned(),
            })
        })
        .collect()
}

/// GPU memory by process, or `None` when the driver will not say.
pub fn gpu_use() -> Option<HashMap<i32, f64>> {
    let query = "--query-compute-apps=pid,used_gpu_memory";
    let text = output(&smi(), &[query, "--format=csv,noheader,nounits"])?;
    let mut used = HashMap::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (pid, mib) = line.split_once(',')?;
        *used.entry(pid.trim().parse().ok()?).or_insert(0.0) += mib.trim().parse::<f64>().ok()?;
    }
    Some(used)
}

/// Parent of every process, from `ps`, which works on Linux and macOS.
pub fn parents() -> HashMap<i32, i32> {
    let mut found = HashMap::new();
    for line in output("ps", &["-axo", "pid=,ppid="]).unwrap_or_default().lines() {
        let mut part = line.split_whitespace();
        if let (Some(Ok(pid)), Some(Ok(parent))) =
            (part.next().map(str::parse), part.next().map(str::parse))
        {
            found.insert(pid, parent);
        }
    }
    found
}

pub fn descends_from(mut pid: i32, root: i32, parents: &HashMap<i32, i32>) -> bool {
    for _ in 0..64 {
        if pid == root {
            return true;
        }
        match parents.get(&pid) {
            Some(&parent) if parent > 1 => pid = parent,
            _ => return false,
        }
    }
    false
}

fn memory_gb() -> f64 {
    // SAFETY: sysconf has no preconditions.
    let (pages, size) =
        unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    let physical = pages.max(0) as f64 * size.max(0) as f64;
    // Inside a container the limit is usually lower than the machine's memory.
    let limit = ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]
        .iter()
        .filter_map(|path| std::fs::read_to_string(path).ok()?.trim().parse::<f64>().ok())
        .fold(f64::INFINITY, f64::min);
    let bytes = physical.min(limit) / f64::from(1u32 << 30);
    (bytes * 100.0).round() / 100.0
}

fn cpus() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let quota = std::fs::read_to_string("/sys/fs/cgroup/cpu.max").ok().and_then(|text| {
        let (quota, period) = text.trim().split_once(' ')?;
        Some(quota.parse::<f64>().ok()? / period.parse::<f64>().ok()?)
    });
    quota.map_or(cores, |q| cores.min(q.floor().max(1.0) as usize))
}

/// Whether jobs here can be cut off from the network.
pub fn can_block_network() -> bool {
    if cfg!(target_os = "macos") {
        return std::path::Path::new("/usr/bin/sandbox-exec").exists();
    }
    output("unshare", &["--net", "--map-root-user", "true"]).is_some()
}

/// Lightweight host CPU load percentage and used RAM (GiB) without spawning subprocesses.
pub fn host_load() -> (Option<f64>, Option<f64>) {
    let mut avg = [0.0f64; 3];
    // SAFETY: `avg` has space for 3 doubles as required by getloadavg.
    let cpu_percent = if unsafe { libc::getloadavg(avg.as_mut_ptr(), 3) } >= 1 {
        let cores = cpus().max(1) as f64;
        Some(((avg[0] / cores) * 100.0).clamp(0.0, 100.0 * 4.0) * 10.0)
            .map(|v| (v.round() / 10.0).min(100.0))
    } else {
        None
    };
    let ram_gb = std::fs::read_to_string("/proc/meminfo").ok().and_then(|text| {
        let mut total_kb: Option<f64> = None;
        let mut avail_kb: Option<f64> = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = rest.split_whitespace().next()?.parse().ok();
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next()?.parse().ok();
            }
        }
        let used_gb = (total_kb? - avail_kb?).max(0.0) / (1024.0 * 1024.0);
        Some((used_gb * 100.0).round() / 100.0)
    });
    (cpu_percent, ram_gb)
}

pub fn describe() -> Value {
    let gpus: Vec<Value> = gpus()
        .iter()
        .map(|gpu| {
            json!({
                "index": gpu.index,
                "model": gpu.model,
                "memory_gb": (gpu.total_mib / 1024.0 * 10.0).round() / 10.0,
                "driver": gpu.driver,
            })
        })
        .collect();
    json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpus": cpus(),
        "memory_gb": memory_gb(),
        "gpu_watch": !gpus.is_empty() && gpu_use().is_some(),
        "gpus": gpus,
        "network_block": can_block_network(),
    })
}
