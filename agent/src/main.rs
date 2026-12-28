//! `sendit-agent` runs jobs on one machine for a coordinator that may come and go.

mod agent;
mod blobs;
mod clock;
mod compile;
mod events;
mod jobs;
mod machine;
mod prepare;
mod seal;
mod server;
mod wire;

use agent::{Agent, Options, socket_path};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio, exit};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const HELP: &str = "sendit-agent COMMAND [--name value]...

  start    --dir D --lease SECONDS [--node N] [--on-expire CMD] [--store D]
           start in the background, or do nothing if it already runs
  serve    same options, in the foreground
  status   --dir D    print the process ID of a running agent
  connect  --dir D    talk to a running agent over standard input and output
  probe               print this machine's hardware as JSON
  key                 print a new key for sealed data
  seal     --in F --out F    encrypt a file. The key is read from standard input
  unseal   --in F --out F    decrypt a file. The key is read from standard input
  version";

fn main() {
    let mut words = std::env::args().skip(1);
    let command = words.next().unwrap_or_default();
    let mut options = HashMap::new();
    while let Some(name) = words.next() {
        let Some(name) = name.strip_prefix("--").map(str::to_owned) else {
            fail(&format!("unexpected argument {name:?}"));
        };
        let Some(value) = words.next() else { fail(&format!("--{name} needs a value")) };
        options.insert(name, value);
    }
    let result = match command.as_str() {
        "serve" => serve(&options),
        "start" => start(&options),
        "connect" => connect(&options),
        "status" => status(&options),
        "probe" => {
            println!("{}", machine::describe());
            Ok(())
        }
        "key" => {
            println!("{}", seal::random_key());
            Ok(())
        }
        "seal" | "unseal" => seal_or_open(&command, &options),
        "version" => {
            let version = env!("CARGO_PKG_VERSION");
            println!("{}", json!({ "version": version, "protocol": wire::PROTOCOL }));
            Ok(())
        }
        _ => {
            println!("{HELP}");
            exit(if command == "help" || command == "--help" { 0 } else { 2 });
        }
    };
    if let Err(error) = result {
        fail(&error.to_string());
    }
}

fn fail(text: &str) -> ! {
    eprintln!("sendit-agent: {text}");
    exit(1);
}

fn need<'a>(options: &'a HashMap<String, String>, name: &str) -> &'a str {
    options.get(name).map_or_else(|| fail(&format!("--{name} is required")), String::as_str)
}

fn new_folder(options: &HashMap<String, String>) -> io::Result<PathBuf> {
    fs::create_dir_all(named_folder(options))?;
    folder(options)
}

/// Find an agent's folder without creating it, so that looking never leaves a trace.
fn folder(options: &HashMap<String, String>) -> io::Result<PathBuf> {
    named_folder(options).canonicalize()
}

fn named_folder(options: &HashMap<String, String>) -> PathBuf {
    let text = need(options, "dir");
    match text.strip_prefix("~/") {
        Some(rest) => PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(rest),
        None => PathBuf::from(text),
    }
}

fn serve(options: &HashMap<String, String>) -> io::Result<()> {
    let dir = new_folder(options)?;
    let lock =
        OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("lock"))?;
    // SAFETY: the file stays open for the life of the process.
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(io::Error::other("an agent already runs in this folder"));
    }
    let lease_seconds: f64 =
        need(options, "lease").parse().map_err(|_| io::Error::other("--lease must be a number"))?;
    // SAFETY: the handler only stores to an atomic.
    unsafe { libc::signal(libc::SIGTERM, on_terminate as *const () as libc::sighandler_t) };
    let agent = Agent::new(Options {
        dir,
        node: options.get("node").cloned().unwrap_or_else(|| "node".into()),
        lease_seconds,
        on_expire: options.get("on-expire").cloned(),
        shared_store: options.get("store").map(PathBuf::from),
    })?;
    let ending = agent.clone();
    std::thread::spawn(move || {
        while !TERMINATED.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(50));
        }
        ending.kill_everything();
        ending.leave();
    });
    let result = server::serve(&agent);
    drop(lock);
    result
}

static TERMINATED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_terminate(_signal: libc::c_int) {
    TERMINATED.store(true, Ordering::SeqCst);
}

fn ping(dir: &Path) -> Option<Value> {
    let mut stream = UnixStream::connect(socket_path(dir).ok()?).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    stream.write_all(b"{\"id\":1,\"op\":\"ping\"}\n").ok()?;
    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line).ok()?;
    serde_json::from_str(&line).ok()
}

fn start(options: &HashMap<String, String>) -> io::Result<()> {
    let dir = new_folder(options)?;
    if ping(&dir).is_none() {
        let log = OpenOptions::new().create(true).append(true).open(dir.join("agent.log"))?;
        let mut command = Command::new(std::env::current_exe()?);
        command.arg("serve");
        for (name, value) in options {
            let value =
                if name == "dir" { dir.to_string_lossy().into_owned() } else { value.clone() };
            command.arg(format!("--{name}")).arg(value);
        }
        command.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
        // SAFETY: setsid is async-signal-safe and touches no memory.
        unsafe {
            command.pre_exec(|| {
                libc::setsid();
                libc::signal(libc::SIGHUP, libc::SIG_IGN);
                Ok(())
            })
        };
        command.spawn()?;
    }
    for _ in 0..200 {
        if let Some(answer) = ping(&dir) {
            println!("{}", answer["value"]);
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // Best-effort log tail for diagnostics; include any read failure instead of hiding it.
    let log = match fs::read_to_string(dir.join("agent.log")) {
        Ok(text) => text,
        Err(error) => format!("(could not read agent.log: {error})"),
    };
    Err(io::Error::other(format!("the agent did not start: {}", log.trim())))
}

fn status(options: &HashMap<String, String>) -> io::Result<()> {
    let answer = ping(&folder(options)?).ok_or_else(|| io::Error::other("no agent is running"))?;
    println!("{}", answer["value"]);
    Ok(())
}

/// Join standard input and output to the agent's socket. This is what SSH runs.
fn connect(options: &HashMap<String, String>) -> io::Result<()> {
    let stream = UnixStream::connect(socket_path(&folder(options)?)?)?;
    let mut to_agent = stream.try_clone()?;
    std::thread::spawn(move || {
        let _ = io::copy(&mut io::stdin().lock(), &mut to_agent);
        // The other side hung up, so there is nobody left to talk to.
        exit(0);
    });
    let mut from_agent = stream;
    let mut out = io::stdout().lock();
    let mut buffer = vec![0u8; 1 << 16];
    loop {
        let read = from_agent.read(&mut buffer)?;
        if read == 0 {
            return Ok(());
        }
        out.write_all(&buffer[..read])?;
        out.flush()?;
    }
}

fn seal_or_open(command: &str, options: &HashMap<String, String>) -> io::Result<()> {
    let mut key = String::new();
    io::stdin().read_line(&mut key)?;
    let input = File::open(need(options, "in"))?;
    let output = Path::new(need(options, "out"));
    if command == "seal" {
        seal::encrypt(key.trim(), input, output)
    } else {
        seal::decrypt(key.trim(), input, output)
    }
}
