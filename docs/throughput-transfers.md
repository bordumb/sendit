# Measuring and controlling artifact transfers

When the store cannot issue an upload link, the coordinator pulls an agent's completed blobs over its existing connection. The coordinator defaults to **two outstanding reads per connection**. All jobs on a connection share this limit. Direct object-store links and shared folders keep their own paths.

Set `SENDIT_GET_WINDOW` **in the coordinator's environment before it starts**. A CLI that attaches to an existing daemon uses that daemon's environment. The setting applies to new connections and leaves study files and plans unchanged.

| Value | Behavior |
|---|---|
| `1` | Serial rollback. Wait for each reply before issuing the next read. Keep all available integrity checks. |
| `2` | Default. The smallest tested window that overlaps a round trip with another read. |
| `4`, `8` | More overlap on links with high round-trip latency, at the cost of more buffered data. |

## Binary bodies and lossless compression

Both settings default to `auto` in the coordinator. They apply to relay downloads only. The local file, its digest and the experiment reader stay unchanged.

- `SENDIT_GET_FORMAT=auto` offers `binary=true` on ranged GETs. A current worker can send a JSON header containing `binary_bytes` followed immediately by that many bytes in place of a Base64 field. One write lock covers both pieces. The listener consumes the complete body before reading another event, even for a late reply. Set `SENDIT_GET_FORMAT=base64` for text-only connections.
- `SENDIT_GET_COMPRESSION=auto` offers `accept_encoding=zlib`. A response marked `encoding=zlib` must contain one complete stream with exactly the advertised uncompressed length. The decoder bounds output and rejects trailing bytes. Lengths and offsets always refer to the original file. Set `SENDIT_GET_COMPRESSION=off` to disable compression independently of framing.
- The agent skips chunks below 4 KiB. Above 32 KiB it tries a 16 KiB prefix first. It requires at least 3% savings on the probe and the whole chunk. This can miss later compressible content. CPU overhead may outweigh savings on a fast link.
- `binary_chunks` and `compressed_chunks` count accepted chunks independently. A chunk can contribute to both. Older profiles may have neither field.

### Local verification on archived outputs

Four alternating pairs used the same local release helper, window two, a fresh connection per sample and no artificial delay. Each transfer verified the original digest twice. These measurements overlapped builds and tests. They give an exact payload comparison and a noisy timing estimate. No provider throughput is implied.

| File | Base64 bytes, compression off | Automatic bytes | Reduction | Local median seconds, before → after |
|---|---:|---:|---:|---:|
| Already compressed array archive | 240,247,392 | 180,185,201 | 25.0% | 2.857 → 0.873 |
| JSON summary | 2,120,016 | 740,277 | 65.1% | 0.0264 → 0.0266 |

## Compatibility and limits

- Protocol 1 remains in use. The coordinator offers `ranges=1` on the first `get` at offset zero. An older agent returns only `data` and `last`, so the coordinator stays serial. An older coordinator receives the same two fields from the new agent. A current pair checks the file digest, size, chunk size, requested offset, actual length and final marker on each response.
- A file holds the connection's read window until the transfer completes or fails. At most eight 1 MiB payloads can be outstanding. The default permits 2 MiB raw. Base64, JSON parsing, a decoded chunk and transport buffers cost additional memory. The JSON part of a GET reply is limited to 2 MiB. An optional binary body is limited to 1 MiB. Long agent log events are handled separately.
- Replies may arrive out of order. The consumer matches request IDs and hashes bytes in offset order. Each GET has a 60 s response timeout. The session services queued stops and renewals in order while waiting. A replacement coordinator or closed connection interrupts the wait. The link ignores late replies and counts abandoned reads against the window until they return or the connection ends.
- The file receiver uses a temporary sibling and atomically replaces the destination only after complete SHA-256 validation. The session checks the event's declared size and verifies the store write before acknowledging it. A failed download restarts from offset zero with new request IDs. The default three attempts include reconnects replaying that event. An exhausted transfer is refused. The transfer layer never launches a job or extends a lease.
- Coordinator-to-agent PUTs remain serial because they modify a partial file. The profile records GETs and PUTs separately. Encoded byte counts cover the transmitted binary or Base64 payload, excluding protocol framing and lower-level traffic. Failed GET samples count chunks accepted before the error. The store may already hold a verified copy, in which case no relay is needed.

## Reproduce the component measurements

From a checkout with the Python dependencies installed, run the following commands. The benchmark uses synthetic files and a disposable local helper. It requires no experiment data, cloud credentials, registry publication or spending.

```bash
cargo build --release --manifest-path agent/Cargo.toml
SENDIT_GET_FORMAT=base64 SENDIT_GET_COMPRESSION=off PYTHONPATH=src python scripts/benchmark_transfers.py --mib 238 --pairs 3 --delay-ms 50
PYTHONPATH=src python scripts/benchmark_transfers.py --mib 238 --pairs 3 --delay-ms 50
PYTHONPATH=src python -m pytest tests/unit/test_pipelined_get.py tests/agent/test_transfer_ranges.py tests/unit/test_transfers_and_errors.py
```

The benchmark pins a copy of the release helper and creates a deterministic, warm 238 MiB source. It alternates ascending, descending and ascending order on identical bytes. Each sample uses a new coordinator process and an already connected helper. The timer covers the transfer and the receiver's own integrity check. A second full hash verifies the resulting file outside the timer.

The delay model holds each GET reply until 50 ms after its arrival, so outstanding replies age together. It adds neither bandwidth limits nor packet loss. The local S3 comparison uses the real Python S3 client against a loopback HTTP file server. The shared-folder comparison uses `LocalBlobStore.fetch`. These are separate client-side copy baselines. They do not measure a remote bucket, the agent's direct HTTP PUT, provisioning, the session's second store copy, or end-to-end pipeline time.

CPU seconds and peak RSS include the coordinator process only. Peak RSS includes Python imports. The local server, Rust agent and its connector run separately. OS caches, CPU scheduling and other work on the host can affect results. No GPU participated.

## Matched measurements

[All 33 samples, identities and summary statistics](throughput-transfers.jsonl) cover three pairs on a ten-core macOS arm64 host with Python 3.13.5 and a protocol 1 release helper. Every sample restored all 249,561,088 bytes. Each relay sent 332,748,752 base64 bytes. The direct and shared copies used raw bytes. No transfer failed and the cost was $0.

| Path | Window | Added delay | Elapsed seconds, median (range) | Median CPU seconds | Peak coordinator RSS, MiB |
|---|---:|---:|---:|---:|---:|
| Relay PUT | 1 | 0 ms | 5.436 (4.701–5.982) | 1.159 | 68.19 |
| Shared folder | – | 0 ms | 0.235 (0.183–0.303) | 0.197 | 42.09 |
| Loopback S3 GET | – | 0 ms | 0.364 (0.209–0.480) | 0.232 | 50.28 |
| Relay GET | 1 | 0 ms | 3.502 (1.787–4.764) | 1.689 | 67.56 |
| Relay GET | 2 | 0 ms | 3.074 (1.273–5.375) | 1.693 | 68.02 |
| Relay GET | 4 | 0 ms | 3.186 (1.204–4.598) | 1.734 | 67.50 |
| Relay GET | 8 | 0 ms | 2.172 (1.462–3.211) | 1.683 | 77.91 |
| Relay GET | 1 | 50 ms | 17.934 (15.097–18.855) | 1.850 | 67.64 |
| Relay GET | 2 | 50 ms | 8.607 (7.819–9.261) | 1.794 | 67.31 |
| Relay GET | 4 | 50 ms | 4.268 (4.239–4.702) | 1.579 | 74.45 |
| Relay GET | 8 | 50 ms | 2.085 (2.079–2.872) | 1.315 | 81.34 |

The default of two was the smallest tested window that materially improved the delayed link. A window of eight reduced delayed elapsed time further and raised peak memory. Local results varied under contention. In a preliminary run during a helper rebuild, one local window-eight read took 11.619 s. That run motivated pinning the executable for every matched comparison. The data above describe a transport component only.
