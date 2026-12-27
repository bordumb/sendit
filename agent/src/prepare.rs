//! Preparing code bundles, Python environments, and preflight checks.

use crate::agent::Agent;
use crate::clock;
use crate::machine::{self, Exit};
use crate::seal;
use crate::wire::{BlobSource, EnvironmentSetup, Preparation};
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

const POLL: Duration = Duration::from_millis(50);

pub const KEPT_ENV: [&str; 14] = [
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TZ",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "SSL_CERT_FILE",
];

/// Why an attempt or preflight check ended without a result.
pub struct Problem {
    pub kind: &'static str,
    pub message: String,
    pub traceback: String,
}

impl Problem {
    pub fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), traceback: String::new() }
    }
}

pub(crate) fn machine_problem(what: &str) -> impl Fn(io::Error) -> Problem + '_ {
    move |error| Problem::new("node_fault", format!("{what}: {error}"))
}

/// Run a preparation check in the background and record the outcome on the event log.
pub fn start(agent: &Arc<Agent>, plan: Preparation) {
    let agent = agent.clone();
    std::thread::spawn(move || {
        let answer = match check(&agent, &plan) {
            Ok(output) => json!({ "ok": true, "message": "", "output": output }),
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

/// Unpack a code bundle once and reuse the folder.
pub fn unpack(agent: &Agent, blob: &BlobSource) -> io::Result<PathBuf> {
    agent.blobs.ensure(blob)?;
    let target = agent.dir.join("code").join(&blob.sha256);
    let _one_at_a_time = agent.building.lock().unwrap();
    if target.is_dir() {
        return Ok(target);
    }
    let partial = agent.dir.join("code").join(format!(".{}", blob.sha256));
    let _ = fs::remove_dir_all(&partial);
    fs::create_dir_all(&partial)?;
    let stream = flate2::read::GzDecoder::new(agent.blobs.open(&blob.sha256)?);
    tar::Archive::new(stream).unpack(&partial)?;
    fs::rename(&partial, &target)?;
    Ok(target)
}

/// Build the Python environment once, then return the interpreter to use.
pub fn python(
    agent: &Agent,
    setup: Option<&EnvironmentSetup>,
    fallback: &[String],
) -> Result<Vec<String>, Problem> {
    let Some(setup) = setup else { return Ok(fallback.to_vec()) };
    let _one_at_a_time = agent.setting_up.lock().unwrap();
    // Layer B: verify pre-baked venv `.sendit-env.json` against exact lockfile SHA-256.
    if let (Some(baked), Some(expected_lock)) = (&setup.baked_venv, &setup.lock_sha256) {
        let baked_path = Path::new(baked);
        let meta_path = baked_path.join(".sendit-env.json");
        let py_path = baked_path.join("bin/python");
        if py_path.is_file()
            && let Ok(raw) = fs::read_to_string(&meta_path)
            && let Ok(meta) = serde_json::from_str::<Value>(&raw)
            && meta["lock_sha256"].as_str() == Some(expected_lock.as_str())
        {
            return Ok(vec![py_path.to_string_lossy().into_owned()]);
        }
        eprintln!(
            "baked_image is stale or missing for current lockfile; falling back to runtime install — run 'sendit image bake' to update"
        );
    }
    // Layer A: optional shared cache volume (UV_CACHE_DIR + atomic `.complete` venv).
    let cache_root = setup
        .cache_dir
        .as_ref()
        .map(PathBuf::from)
        .filter(|root| fs::create_dir_all(root.join("venvs")).is_ok());
    if let Some(root) = &cache_root {
        prune_stale_tmp_dirs(&root.join("venvs"), Duration::from_secs(1800));
        let shared_env = root.join("venvs").join(&setup.key);
        let complete = shared_env.join(".complete");
        if complete.is_file()
            && let Ok(marker) = fs::read_to_string(&complete)
            && setup.lock_sha256.as_ref().is_none_or(|want| marker.trim() == want.as_str())
            && shared_env.join(&setup.python).is_file()
        {
            return Ok(vec![shared_env.join(&setup.python).to_string_lossy().into_owned()]);
        }
    }
    let target_folder = cache_root
        .as_ref()
        .map(|root| root.join("venvs").join(&setup.key))
        .unwrap_or_else(|| agent.dir.join("env").join(&setup.key));
    let ready = if cache_root.is_some() {
        target_folder.join(".complete")
    } else {
        target_folder.join(".ready")
    };
    if !ready.exists() {
        let local = machine_problem("could not build the environment");
        let staging = if cache_root.is_some() {
            target_folder.parent().unwrap_or(&agent.dir).join(format!(
                "{}.tmp.{}",
                setup.key,
                std::process::id()
            ))
        } else {
            target_folder.clone()
        };
        let _ = fs::remove_dir_all(&staging);
        fs::create_dir_all(&staging).map_err(&local)?;
        let source = unpack(agent, &setup.archive)
            .map_err(|error| Problem::new("transfer", error.to_string()))?;
        for entry in fs::read_dir(source).map_err(&local)?.flatten() {
            fs::copy(entry.path(), staging.join(entry.file_name())).map_err(&local)?;
        }
        let mut command = Command::new(&setup.command[0]);
        command.args(&setup.command[1..]).current_dir(&staging);
        if let Some(root) = &cache_root
            && setup.uv_cache
        {
            let uv_dir = root.join("uv");
            if fs::create_dir_all(&uv_dir).is_ok() {
                command.env("UV_CACHE_DIR", &uv_dir);
            }
        }
        let (ok, text) = run_command(command, 3600)?;
        if !ok {
            if cache_root.is_some() {
                let _ = fs::remove_dir_all(&staging);
            }
            return Err(Problem {
                kind: "preflight",
                message: "the Python environment could not be built".into(),
                traceback: tail(&text),
            });
        }
        let marker_body = setup.lock_sha256.as_deref().unwrap_or("");
        if cache_root.is_some() {
            fs::write(staging.join(".complete"), marker_body).map_err(&local)?;
            if fs::rename(&staging, &target_folder).is_err() {
                let _ = fs::remove_dir_all(&staging);
                if !target_folder.join(".complete").is_file() {
                    return Err(Problem::new("node_fault", "could not publish cached environment"));
                }
            }
        } else {
            fs::write(&ready, marker_body).map_err(&local)?;
        }
    }
    Ok(vec![target_folder.join(&setup.python).to_string_lossy().into_owned()])
}

/// Run the self-test that a machine must pass before it gets work.
pub fn check(agent: &Agent, plan: &Preparation) -> Result<String, Problem> {
    let code = plan
        .code
        .as_ref()
        .map(|blob| unpack(agent, blob))
        .transpose()
        .map_err(|error| Problem::new("transfer", error.to_string()))?;
    let python = python(agent, plan.setup.as_ref(), &plan.python)?;
    if let Some(saved) = &plan.compiled {
        // Only a head start. Without it the first job compiles as usual.
        let _ = agent.compiled.restore(&agent.blobs, saved);
    }
    let mut words = plan.command.clone();
    if words.first().is_some_and(|w| w == "python" || w == "python3") && !python.is_empty() {
        words.splice(0..1, python);
    }
    if words.is_empty() {
        return Ok(String::new());
    }
    let mut command = Command::new(&words[0]);
    command.args(&words[1..]).env_clear();
    for name in KEPT_ENV {
        if let Ok(value) = std::env::var(name) {
            command.env(name, value);
        }
    }
    command.env("PYTHONDONTWRITEBYTECODE", "1").envs(&plan.env);
    if let Some(code) = &code {
        command.env("PYTHONPATH", code).current_dir(code);
    }
    let (ok, text) = run_command(command, plan.timeout)?;
    if ok {
        return Ok(tail(&text));
    }
    Err(Problem {
        kind: "preflight",
        message: "the self-test failed".into(),
        traceback: agent.hide_secrets(&tail(&text)),
    })
}

/// Run a command with a time limit and return its combined output.
pub fn run_command(mut command: Command, timeout: u64) -> Result<(bool, String), Problem> {
    let mut out = tempfile_like()?;
    let copy = out.try_clone().map_err(machine_problem("could not capture output"))?;
    let other = out.try_clone().map_err(machine_problem("could not capture output"))?;
    command.stdin(Stdio::null()).stdout(copy).stderr(other);
    // SAFETY: setsid is async-signal-safe and touches no memory.
    unsafe {
        command.pre_exec(
            || {
                if libc::setsid() < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
            },
        )
    };
    let child = command.spawn().map_err(|error| {
        Problem::new("node_fault", format!("could not start {:?}: {error}", command.get_program()))
    })?;
    let pid = child.id() as i32;
    let deadline = clock::steady() + timeout as f64;
    let status = loop {
        if let Some(status) = machine::exit_status(pid) {
            break Some(status);
        }
        if clock::steady() > deadline {
            machine::kill_all(pid);
            break None;
        }
        std::thread::sleep(POLL);
    };
    let mut text = Vec::new();
    let _ = out.rewind();
    let _ = out.read_to_end(&mut text);
    let mut text = String::from_utf8_lossy(&text).into_owned();
    if status.is_none() {
        text.push_str(&format!("\n[stopped after {timeout}s]"));
    }
    Ok((status == Some(Exit::Code(0)), text))
}

fn tempfile_like() -> Result<File, Problem> {
    let path = std::env::temp_dir().join(format!("sendit-{}", seal::random_key()));
    let file = OpenOptions::new().read(true).append(true).create_new(true).open(&path);
    let _ = fs::remove_file(&path);
    file.map_err(machine_problem("could not capture output"))
}

fn tail(text: &str) -> String {
    let start = text.len().saturating_sub(8000);
    let start = (start..text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(text.len());
    text[start..].to_owned()
}

/// Lazily prune stale `.tmp.*` staging directories left by crashed pods.
fn prune_stale_tmp_dirs(parent: &Path, max_age: Duration) {
    let Ok(entries) = fs::read_dir(parent) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().contains(".tmp.") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(modified) = meta.modified() else { continue };
        if modified.elapsed().is_ok_and(|age| age >= max_age) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}
