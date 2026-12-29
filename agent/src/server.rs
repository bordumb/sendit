//! Answering coordinators over a Unix socket, JSON lines with optional length-delimited GET bodies.

use crate::agent::{Agent, socket_path};
use crate::jobs::Stop;
use crate::wire::Request;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use flate2::{Compression, write::ZlibEncoder};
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
        } else if request.op == "get" {
            match get(agent, &request.args) {
                Ok((mut value, bytes)) => {
                    if request.args["binary"] == true && value["ranges"] == 1 && !bytes.is_empty() {
                        value["binary_bytes"] = json!(bytes.len());
                        let header = json!({ "reply": id, "ok": true, "value": value });
                        // A heartbeat or job event must never split a header from its body.
                        let mut stream = output.lock().unwrap();
                        writeln!(stream, "{header}")?;
                        stream.write_all(&bytes)?;
                        continue;
                    }
                    value["data"] = Value::String(STANDARD.encode(bytes));
                    Ok(value)
                }
                Err(error) => Err(error.to_string()),
            }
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
        "run" => agent.run(parse(args)?)?,
        "prepare" => agent.prepare(parse(args)?),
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
fn get(agent: &Agent, args: &Value) -> io::Result<(Value, Vec<u8>)> {
    let sha = text(args, "sha256");
    let mut file = agent.blobs.open(&sha)?;
    let size = file.metadata()?.len();
    let offset = args["offset"].as_u64().ok_or_else(|| io::Error::other("invalid offset"))?;
    let remaining = size.checked_sub(offset).ok_or_else(|| io::Error::other("offset past EOF"))?;
    let length = remaining.min(PIECE);
    let ranges = args["ranges"].as_u64() == Some(1);
    if ranges
        && offset != 0
        && (args["size"].as_u64() != Some(size)
            || args["length"].as_u64() != Some(length)
            || !offset.is_multiple_of(PIECE)
            || length == 0)
    {
        return Err(io::Error::other("invalid blob range"));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0; length as usize];
    file.read_exact(&mut bytes)?;
    let last = length == remaining;
    let mut reply = if ranges {
        json!({
            "ranges": 1, "sha256": sha, "size": size, "chunk_size": PIECE,
            "offset": offset, "length": length, "last": last,
        })
    } else {
        json!({ "last": last })
    };
    if ranges
        && args["accept_encoding"] == "zlib"
        && let Some(packed) = compress_range(&bytes)?
    {
        reply["encoding"] = json!("zlib");
        bytes = packed;
    }
    Ok((reply, bytes))
}

// Probe a small prefix so already-packed files don't pay for full compression.
fn compress_range(bytes: &[u8]) -> io::Result<Option<Vec<u8>>> {
    const PROBE: usize = 16 * 1024;
    if bytes.len() < 4096 {
        return Ok(None);
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    if bytes.len() > PROBE * 2 {
        encoder.write_all(&bytes[..PROBE])?;
        encoder.flush()?;
        if encoder.get_ref().len() * 100 > PROBE * 97 {
            return Ok(None);
        }
        encoder.write_all(&bytes[PROBE..])?;
    } else {
        encoder.write_all(bytes)?;
    }
    let packed = encoder.finish()?;
    Ok((packed.len() * 100 <= bytes.len() * 97).then_some(packed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use rand_core::{OsRng, RngCore};

    #[test]
    fn compresses_useful_ranges_only() {
        assert!(compress_range(&[0; 4095]).unwrap().is_none());
        let mut data = vec![0; PIECE as usize];
        for size in [4096, 32768, data.len()] {
            let packed = compress_range(&data[..size]).unwrap().unwrap();
            let mut recovered = Vec::new();
            ZlibDecoder::new(packed.as_slice()).read_to_end(&mut recovered).unwrap();
            assert_eq!(recovered, data[..size]);
        }
        OsRng.fill_bytes(&mut data);
        assert!(compress_range(&data).unwrap().is_none());
        data[..16384].fill(0);
        assert!(compress_range(&data).unwrap().is_none());
    }
}
