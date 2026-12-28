//! Answering coordinators over a Unix socket, one JSON message per line.

use crate::agent::{Agent, Stop, socket_path};
use crate::jobs;
use crate::prepare;
use crate::wire::Request;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const PIECE: u64 = 1 << 20;

pub fn serve(agent: &Arc<Agent>) -> io::Result<()> {
    let path = socket_path(&agent.dir)?;
    let _ = fs::remove_file(&path);
    let listener = UnixListener::bind(&path)?;
    for stream in listener.incoming() {
        let agent = agent.clone();
        let stream = stream?;
        std::thread::spawn(move || {
            let _ = converse(&agent, stream);
        });
    }
    Ok(())
}

fn converse(agent: &Arc<Agent>, stream: UnixStream) -> io::Result<()> {
    let output = Arc::new(Mutex::new(stream.try_clone()?));
    let open = Arc::new(AtomicBool::new(true));
    let mut epoch: Option<u64> = None;
    for line in BufReader::new(stream).lines() {
        let Ok(line) = line else { break };
        let request: Request = match serde_json::from_str(&line) {
            Ok(request) => request,
            Err(error) => {
                send(&output, &json!({ "reply": 0, "ok": false, "error": error.to_string() }))?;
                continue;
            }
        };
        let id = request.id;
        let answer = if request.op == "hello" {
            let number = request.args["epoch"].as_u64().unwrap_or(0);
            let since = request.args["since"].as_u64().unwrap_or(0);
            let greeting = agent.greet(number);
            if let Ok(value) = &greeting
                && epoch.replace(number).is_none()
            {
                send(&output, &json!({ "reply": id, "ok": true, "value": value }))?;
                stream_events(agent.clone(), output.clone(), open.clone(), number, since);
                continue;
            }
            greeting
        } else if request.op == "ping" {
            Ok(json!({ "pid": std::process::id() }))
        } else if !epoch.is_some_and(|mine| agent.in_charge(mine)) {
            Err("stale_epoch: say hello with the current epoch first".to_owned())
        } else {
            handle(agent, &request.op, request.args)
        };
        let reply = match answer {
            Ok(value) => json!({ "reply": id, "ok": true, "value": value }),
            Err(error) => json!({ "reply": id, "ok": false, "error": error }),
        };
        send(&output, &reply)?;
    }
    open.store(false, Ordering::SeqCst);
    Ok(())
}

fn send(output: &Mutex<UnixStream>, message: &Value) -> io::Result<()> {
    let mut line = message.to_string();
    line.push('\n');
    output.lock().unwrap().write_all(line.as_bytes())
}

fn stream_events(
    agent: Arc<Agent>,
    output: Arc<Mutex<UnixStream>>,
    open: Arc<AtomicBool>,
    epoch: u64,
    since: u64,
) {
    std::thread::spawn(move || {
        let Ok(mut offset) = agent.events.offset_after(since) else { return };
        while open.load(Ordering::SeqCst) {
            let Ok((bytes, end)) = agent.events.read_from(offset, Duration::from_secs(1)) else {
                return;
            };
            offset = end;
            if !agent.in_charge(epoch) {
                let _ = send(&output, &json!({ "replaced": true }));
                return;
            }
            let sent = if bytes.is_empty() {
                send(&output, &agent.heartbeat())
            } else {
                output.lock().unwrap().write_all(&bytes)
            };
            if sent.is_err() {
                return;
            }
        }
    });
}

fn text(args: &Value, name: &str) -> String {
    args[name].as_str().unwrap_or("").to_owned()
}

fn parse<T: serde::de::DeserializeOwned>(args: Value) -> Result<T, String> {
    serde_json::from_value(args).map_err(|error| error.to_string())
}

fn handle(agent: &Arc<Agent>, op: &str, args: Value) -> Result<Value, String> {
    let attempt = args["attempt"].as_u64().unwrap_or(0) as u32;
    let stop = || Stop {
        reason: text(&args, "reason"),
        grace: args["grace"].as_f64().unwrap_or(20.0),
        checkpoint: args["checkpoint"].as_bool().unwrap_or(false),
    };
    match op {
        "run" => jobs::start(agent, parse(args)?)?,
        "prepare" => prepare::start(agent, parse(args)?),
        "stop" => agent.stop(&text(&args, "job_id"), attempt, stop()),
        "stop_all" => agent.stop_all(&stop()),
        "release" => agent.release(&text(&args, "job_id"), attempt),
        "renew" => agent.renew(args["seconds"].as_f64().ok_or("renew needs seconds")?),
        "save_compiled" => agent.save_compiled(text(&args, "key")),
        "secrets" => agent.set_secrets(parse::<BTreeMap<String, String>>(args)?),
        "stored" => agent.blobs.answer(&text(&args, "sha256"), None),
        "upload" => agent.blobs.answer(&text(&args, "sha256"), Some(text(&args, "link"))),
        "refuse" => agent.blobs.refuse(&text(&args, "sha256"), text(&args, "reason")),
        "missing" => {
            let names: Vec<String> = parse(args["names"].clone())?;
            let absent: Vec<String> = names.into_iter().filter(|n| !agent.blobs.has(n)).collect();
            return Ok(json!(absent));
        }
        "put" => return put(agent, &args).map_err(|error| error.to_string()),
        "get" => return get(agent, &args).map_err(|error| error.to_string()),
        "shutdown" => {
            agent.kill_everything();
            agent.leave();
        }
        _ => return Err(format!("unknown request {op:?}")),
    }
    Ok(Value::Null)
}

/// Receive one piece of a file from a coordinator that has no download links.
fn put(agent: &Agent, args: &Value) -> io::Result<Value> {
    let sha = text(args, "sha256");
    if !crate::blobs::valid_hash(&sha) {
        return Err(io::Error::other("invalid blob name"));
    }
    let partial = agent.dir.join("blobs").join(format!(".part-{sha}"));
    let offset = args["offset"].as_u64().unwrap_or(0);
    let data = STANDARD.decode(text(args, "data")).map_err(io::Error::other)?;
    let mut file =
        OpenOptions::new().create(true).write(true).truncate(offset == 0).open(&partial)?;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(&data)?;
    if args["last"].as_bool().unwrap_or(false) {
        let stored = agent.blobs.store(fs::File::open(&partial)?, Some(&sha));
        let _ = fs::remove_file(&partial);
        stored?;
    }
    Ok(Value::Null)
}

/// Send one piece of a file to a coordinator that has no upload links.
fn get(agent: &Agent, args: &Value) -> io::Result<Value> {
    let mut file = agent.blobs.open(&text(args, "sha256"))?;
    let size = file.metadata()?.len();
    let offset = args["offset"].as_u64().unwrap_or(0);
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.take(PIECE).read_to_end(&mut bytes)?;
    let last = offset + bytes.len() as u64 >= size;
    Ok(json!({ "data": STANDARD.encode(&bytes), "last": last }))
}
