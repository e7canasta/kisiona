# mana-recorder

rosbag-style recorder for the mana-vision iceoryx2 bus.

Three subcommands, three responsibilities:

| Subcommand | rosbag analogue | Responsibility |
|---|---|---|
| `record`   | `rosbag record` | Discover live `mana/{events,detections,pulse}/*` topics, append each sample as JSONL into `<output>/<session>/<kind>_<node>.jsonl` |
| `inspect`  | `rosbag info` | Walk a session directory, report record counts + size per topic |
| `replay`   | `rosbag play` | Read a session and re-publish on `mana/<kind>/replay_<node>` honouring timestamps (scaled by `--rate`) |

The on-disk format is **JSON lines** — grep-able, jq-able, pipe-friendly.
Each record carries the original `ts_ns` from the bus payload so replay
preserves cross-topic ordering using a merged min-heap.

## Quick start

```sh
# 1) Record everything on the bus for 10 s into recordings/<utc>_demo/
cargo run -p mana-recorder -- record --label demo --duration-s 10

# 2) Meanwhile, on another terminal, generate some traffic
cargo run -p mana-bus --example echo -- events-pub-level error cam_north "X"
cargo run -p mana-bus --example echo -- pub cam_north   # ticking info events

# 3) Summary
cargo run -p mana-recorder -- inspect --dir recordings/<utc>_demo

# 4) Replay at 4× into mana/events/replay_cam_north
cargo run -p mana-recorder -- replay --dir recordings/<utc>_demo --rate 4.0
```

## Layout

```text
recordings/
  20260614T093000Z_demo/
    manifest.toml          # session metadata + per-topic record counts
    events_cam_north.jsonl
    detections_cam_north.jsonl
    pulse_cam_north.jsonl
```

`manifest.toml` shape (one entry per `(kind, node)`):

```toml
version = 1
started_at = "2026-06-14T09:30:00Z"
ended_at   = "2026-06-14T09:30:10Z"
label = "demo"
host  = "irisxe-01"

[[topics]]
kind = "events"
node = "cam_north"
file = "events_cam_north.jsonl"
records = 23
```

## JSONL schemas

```jsonc
// events_<node>.jsonl
{"v":1, "ts_ns":..., "level":"error", "source":"inference", "message":"OOM"}

// detections_<node>.jsonl  — one line per frame
{"v":1, "ts_ns":..., "frame_index":12, "frame_w":1920, "frame_h":1080,
 "count":3, "dets":[{"class_id":0,"conf":0.92,"bbox":[..]}, ...]}

// pulse_<node>.jsonl
{"v":1, "ts_ns":..., "publisher":"cam_north", "uptime_ms":...,
 "histograms":[...], "counters":[...], "events":[...]}
```

`v` is the per-record schema version.  Bump when fields change.

## Configuration

See [`configs/recorder.toml`](../../configs/recorder.toml).  CLI flags
override config:

- `--config <PATH>` — TOML config
- `--output-dir <PATH>` — sessions parent dir
- `--label <STRING>` — human-readable suffix appended to the session name
- `--kinds events,detections` — restrict the subscription whitelist
- `--duration-s N` — stop after N seconds (0 = until Ctrl-C)
- `--discovery-interval-ms N`

## Operational notes

- The recorder is a regular `mana-bus` subscriber — it works alongside
  the supervisor, observatories, HMIs.  No coordination needed.
- One file handle is opened lazily per `(kind, node)` and held for the
  whole session.  At 32 nodes × 3 kinds you sit at ~96 fds — well within
  any reasonable `ulimit`.
- Flushing is bounded by `flush_every_n` (default 64 records).  Crash
  loss window ≤ 64 records per topic.
- Replay re-publishes on a *prefixed* node id (default `replay_<node>`)
  so it never collides with a live producer.
- Frames + crops are out of scope for v1 — they need chunked binary
  formats (mmap'd, content-defined chunks), not JSON lines.

## Tests

```sh
cargo test -p mana-recorder
```

Currently: 2 unit + 6 integration tests covering JSONL round-trip,
manifest write/read, and inspect line counting.
