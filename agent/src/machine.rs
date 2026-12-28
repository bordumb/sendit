//! What this machine has, and which processes use its GPUs.

use crate::clock;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::time::Duration;

const POLL: Duration = Duration::from_millis(50);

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
            // Skip blank or malformed nvidia-smi lines.
            let index = part.first()?.parse().ok()?;
            let total_mib = part.get(2)?.parse().ok()?;
            // Intended fallback to 0.0 when nvidia-smi prints `[N/A]` or `[Not Supported]` for memory.used.
            let used_mib = part.get(3)?.parse().unwrap_or(0.0);
            // Intended fallback to 0.0 when nvidia-smi prints `[N/A]` or `[Not Supported]` for utilization.
            let busy = part.get(4)?.parse().unwrap_or(0.0);
            Some(Gpu {
                index,
                model: (*part.get(1)?).to_owned(),
                total_mib,
                used_mib,
                busy,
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Exit {
    Code(i32),
    Signal(i32),
}

pub fn exit_status(pid: i32) -> Option<Exit> {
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
    let parents = parents();
    let family: Vec<i32> =
        parents.keys().copied().filter(|&p| p != pid && descends_from(p, pid, &parents)).collect();
    // SAFETY: kill has no memory effects. The child leads its own group.
    unsafe {
        libc::kill(-pid, signal);
        for member in family {
            libc::kill(member, signal);
        }
    }
}

/// Ask a job to end, then force it. The caller has already waited for a checkpoint.
pub fn end_politely(pid: i32, patience: f64) {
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

fn memory_gb() -> f64 {
    // SAFETY: sysconf has no preconditions.
    let (pages, size) =
        unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    let physical = pages.max(0) as f64 * size.max(0) as f64;
    // Inside a container the limit is usually lower than the machine's memory.
    // Missing cgroup files (macOS, bare metal) or `"max"` mean no cgroup cap.
    let limit = ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]
        .iter()
        .filter_map(|path| std::fs::read_to_string(path).ok()?.trim().parse::<f64>().ok())
        .fold(f64::INFINITY, f64::min);
    let bytes = physical.min(limit) / f64::from(1u32 << 30);
    (bytes * 100.0).round() / 100.0
}

fn cpus() -> usize {
    if let Some(n) = std::env::var("SENDIT_FAKE_CPUS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n;
    }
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
