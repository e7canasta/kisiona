//! `replay` subcommand — read a recorded session and re-publish each
//! record on `mana/<kind>/replay_<node>`.
//!
//! Timestamps in the JSONL records are honoured: gaps between
//! consecutive records (per-topic) are slept on, scaled by `rate`
//! (>1.0 = faster than real time).  Events from different topics are
//! merged into a single timeline so cross-topic ordering survives.
//!
//! v1 supports the same kinds as `record` — events, detections, pulse.
//! Frames/crops live in a separate sprint.

use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mana_bus::payload::{
    CounterEntry, CriticalEventMsg, Detection, DetectionMsg, EventEntry, EventLevel, HistEntry,
    PulseSnapshotMsg, MAX_DETECTIONS, PULSE_COUNTERS_CAP, PULSE_EVENTS_CAP, PULSE_HISTOGRAMS_CAP,
};
use mana_bus::payload::truncate_into;
use mana_bus::{Node, Publisher, Topic};

use crate::jsonl::{DetectionRecord, EventRecord, PulseRecord};
use crate::session::Manifest;

/// Knobs for a replay run.
#[derive(Debug, Clone)]
pub struct ReplayOptions {
    /// Playback speed multiplier — `1.0` = real time, `2.0` = 2× faster.
    pub rate: f64,
    /// Prefix prepended to each original `node_id` before re-publishing.
    /// Defaults to `replay_` to keep the original topics intact.
    pub node_prefix: String,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            rate: 1.0,
            node_prefix: "replay_".into(),
        }
    }
}

/// Replay every topic recorded in `session_dir` according to `opts`.
/// If `stop` is `Some`, the loop will check the flag on every record
/// (and during long sleeps), exiting cleanly when it flips to `true`.
pub fn replay<P: AsRef<Path>>(
    session_dir: P,
    opts: &ReplayOptions,
    stop: Option<Arc<AtomicBool>>,
) -> Result<ReplayStats, anyhow::Error> {
    let session_dir = session_dir.as_ref();
    let manifest = Manifest::read(session_dir)?;
    let node = Node::current()?;

    // Iterators over each per-topic file.
    let mut topics: Vec<TopicIter> = Vec::new();
    for t in &manifest.topics {
        let path = session_dir.join(&t.file);
        let f = match File::open(&path) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(file = %t.file, error = %e, "open topic, skipping");
                continue;
            }
        };
        topics.push(TopicIter {
            kind: t.kind.clone(),
            node: t.node.clone(),
            reader: BufReader::new(f).lines(),
        });
    }

    // Min-heap on `ts_ns` — peek the next record across every topic.
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();
    for (i, it) in topics.iter_mut().enumerate() {
        if let Some(rec) = it.next_record()? {
            heap.push(HeapEntry { ts_ns: rec.ts_ns(), idx: i, rec });
        }
    }

    // Anchor: first record's bus timestamp ↔ wall-clock now.
    let Some(first) = heap.peek() else {
        return Ok(ReplayStats::default());
    };
    let anchor_bus_ns = first.ts_ns;
    let anchor_wall = Instant::now();
    let rate = if opts.rate <= 0.0 { 1.0 } else { opts.rate };

    // Cache publishers keyed by `target_node` (one per kind so different
    // node ids on the same kind don't share a port).
    let mut event_pubs: HashMap<String, Publisher<CriticalEventMsg>> = HashMap::new();
    let mut det_pubs: HashMap<String, Publisher<DetectionMsg>> = HashMap::new();
    let mut pulse_pubs: HashMap<String, Publisher<PulseSnapshotMsg>> = HashMap::new();

    let mut stats = ReplayStats::default();
    let stop_requested = || {
        stop.as_ref()
            .map(|s| s.load(Ordering::SeqCst))
            .unwrap_or(false)
    };
    while let Some(HeapEntry { ts_ns, idx, rec }) = heap.pop() {
        if stop_requested() {
            tracing::info!("replay stop requested, exiting");
            break;
        }
        // Sleep until our virtual clock has reached this record.  Long
        // sleeps are split into ≤100 ms chunks so the stop flag is
        // responsive on slow rates.
        let elapsed_bus_ns = ts_ns.saturating_sub(anchor_bus_ns);
        let target_wall_ns = (elapsed_bus_ns as f64 / rate) as u64;
        let now_elapsed_ns = anchor_wall.elapsed().as_nanos() as u64;
        if target_wall_ns > now_elapsed_ns {
            let mut remaining_ns = target_wall_ns - now_elapsed_ns;
            const CHUNK_NS: u64 = 100 * 1_000_000;
            while remaining_ns > 0 {
                if stop_requested() {
                    tracing::info!("replay stop requested during sleep, exiting");
                    return Ok(stats);
                }
                let step = remaining_ns.min(CHUNK_NS);
                std::thread::sleep(Duration::from_nanos(step));
                remaining_ns -= step;
            }
        }

        // Publish via the cached publisher (opens the port lazily).
        let target_node = format!("{}{}", opts.node_prefix, topics[idx].node);
        match &rec {
            AnyRecord::Event(e) => {
                if !event_pubs.contains_key(&target_node) {
                    let topic: Topic<CriticalEventMsg> = Topic::events(&target_node);
                    event_pubs.insert(target_node.clone(), node.publisher(&topic)?);
                }
                let pubsh = &event_pubs[&target_node];
                pubsh.send(event_to_msg(e))?;
                stats.events += 1;
            }
            AnyRecord::Detection(d) => {
                if !det_pubs.contains_key(&target_node) {
                    let topic: Topic<DetectionMsg> = Topic::detections(&target_node);
                    det_pubs.insert(target_node.clone(), node.publisher(&topic)?);
                }
                let pubsh = &det_pubs[&target_node];
                pubsh.send(detection_to_msg(d))?;
                stats.detections += 1;
            }
            AnyRecord::Pulse(p) => {
                if !pulse_pubs.contains_key(&target_node) {
                    let topic: Topic<PulseSnapshotMsg> = Topic::pulse(&target_node);
                    pulse_pubs.insert(target_node.clone(), node.publisher(&topic)?);
                }
                let pubsh = &pulse_pubs[&target_node];
                pubsh.send(pulse_to_msg(p))?;
                stats.pulse += 1;
            }
        }

        // Pull the next record from the topic we just popped from.
        if let Some(next) = topics[idx].next_record()? {
            heap.push(HeapEntry { ts_ns: next.ts_ns(), idx, rec: next });
        }
    }
    // Give iceoryx2 a moment to deliver the last samples before the
    // publishers go out of scope.
    std::thread::sleep(Duration::from_millis(200));
    Ok(stats)
}

/// Per-topic counters returned from [`replay`].
#[derive(Debug, Clone, Default)]
pub struct ReplayStats {
    /// Replayed event records.
    pub events: u64,
    /// Replayed detection records.
    pub detections: u64,
    /// Replayed pulse records.
    pub pulse: u64,
}

struct TopicIter {
    kind: String,
    node: String,
    reader: std::io::Lines<BufReader<File>>,
}

impl TopicIter {
    fn next_record(&mut self) -> Result<Option<AnyRecord>, anyhow::Error> {
        for line in &mut self.reader {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec = match self.kind.as_str() {
                "events" => {
                    let e: EventRecord = serde_json::from_str(trimmed)?;
                    AnyRecord::Event(e)
                }
                "detections" => {
                    let d: DetectionRecord = serde_json::from_str(trimmed)?;
                    AnyRecord::Detection(d)
                }
                "pulse" => {
                    let p: PulseRecord = serde_json::from_str(trimmed)?;
                    AnyRecord::Pulse(p)
                }
                other => {
                    tracing::warn!(kind = %other, "unknown kind, skipping line");
                    continue;
                }
            };
            return Ok(Some(rec));
        }
        let _ = &self.node;
        Ok(None)
    }
}

enum AnyRecord {
    Event(EventRecord),
    Detection(DetectionRecord),
    Pulse(PulseRecord),
}

impl AnyRecord {
    fn ts_ns(&self) -> u64 {
        match self {
            AnyRecord::Event(e) => e.ts_ns,
            AnyRecord::Detection(d) => d.ts_ns,
            AnyRecord::Pulse(p) => p.ts_ns,
        }
    }
}

struct HeapEntry {
    ts_ns: u64,
    idx: usize,
    rec: AnyRecord,
}

// Min-heap via reversed Ord on ts_ns.
impl Eq for HeapEntry {}
impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.ts_ns == other.ts_ns && self.idx == other.idx
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .ts_ns
            .cmp(&self.ts_ns)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_level(s: &str) -> EventLevel {
    match s.to_ascii_lowercase().as_str() {
        "warn" | "warning" => EventLevel::Warn,
        "error" => EventLevel::Error,
        "fatal" => EventLevel::Fatal,
        _ => EventLevel::Info,
    }
}

fn event_to_msg(rec: &EventRecord) -> CriticalEventMsg {
    let mut msg = CriticalEventMsg::new(parse_level(&rec.level), &rec.source, &rec.message);
    msg.timestamp_ns = rec.ts_ns;
    msg
}

fn detection_to_msg(rec: &DetectionRecord) -> DetectionMsg {
    let mut msg = DetectionMsg::default();
    msg.frame_index = rec.frame_index;
    msg.timestamp_ns = rec.ts_ns;
    msg.frame_w = rec.frame_w;
    msg.frame_h = rec.frame_h;
    let n = rec.dets.len().min(MAX_DETECTIONS);
    for (i, d) in rec.dets.iter().take(n).enumerate() {
        msg.detections[i] = Detection {
            class_id: d.class_id,
            _pad: [0; 2],
            confidence: d.conf,
            bbox: d.bbox,
        };
    }
    msg.count = n as u32;
    msg
}

fn pulse_to_msg(rec: &PulseRecord) -> PulseSnapshotMsg {
    let mut msg = PulseSnapshotMsg::default();
    msg.captured_at_ns = rec.ts_ns;
    msg.uptime_ms = rec.uptime_ms;
    truncate_into(&rec.publisher, &mut msg.node_id);

    let nh = rec.histograms.len().min(PULSE_HISTOGRAMS_CAP);
    for (i, h) in rec.histograms.iter().take(nh).enumerate() {
        let mut entry = HistEntry::default();
        truncate_into(&h.name, &mut entry.name);
        entry.count = h.count;
        entry.mean = h.mean;
        entry.min = h.min;
        entry.max = h.max;
        entry.p50 = h.p50;
        entry.p95 = h.p95;
        entry.p99 = h.p99;
        msg.histograms[i] = entry;
    }
    msg.histograms_used = nh as u32;

    let nc = rec.counters.len().min(PULSE_COUNTERS_CAP);
    for (i, c) in rec.counters.iter().take(nc).enumerate() {
        let mut entry = CounterEntry::default();
        truncate_into(&c.name, &mut entry.name);
        entry.total = c.total;
        entry.rate_per_sec = c.rate_per_sec;
        msg.counters[i] = entry;
    }
    msg.counters_used = nc as u32;

    let ne = rec.events.len().min(PULSE_EVENTS_CAP);
    for (i, e) in rec.events.iter().take(ne).enumerate() {
        let mut entry = EventEntry::default();
        entry.level = parse_level(&e.level) as u8;
        entry.timestamp_ns = e.ts_ns;
        truncate_into(&e.source, &mut entry.source);
        truncate_into(&e.message, &mut entry.message);
        msg.events[i] = entry;
    }
    msg.events_used = ne as u32;

    msg
}
