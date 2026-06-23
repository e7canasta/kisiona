//! JSON line records — one struct per kind we record.  These are the
//! on-disk schema; bump the `v` field when fields change.

use mana_bus::payload::{CriticalEventMsg, DetectionMsg, PulseSnapshotMsg};
use serde::{Deserialize, Serialize};

/// Convert a numeric `EventLevel` to a lowercase tag.
pub fn level_to_str(level: u8) -> &'static str {
    match level {
        0 => "info",
        1 => "warn",
        2 => "error",
        3 => "fatal",
        _ => "unknown",
    }
}

/// One `CriticalEventMsg` as recorded on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventRecord {
    /// Schema version of this record.
    #[serde(default = "default_v")]
    pub v: u32,
    /// Unix-nanosecond timestamp from the bus payload.
    pub ts_ns: u64,
    /// Severity, lowercase (`info`/`warn`/`error`/`fatal`).
    pub level: String,
    /// Originating subsystem.
    pub source: String,
    /// Free-form message.
    pub message: String,
}

impl EventRecord {
    /// Build from a wire payload.
    pub fn from_payload(msg: &CriticalEventMsg) -> Self {
        Self {
            v: 1,
            ts_ns: msg.timestamp_ns,
            level: level_to_str(msg.level).into(),
            source: msg.source_str().into(),
            message: msg.message_str().into(),
        }
    }
}

/// One detection inside a [`DetectionRecord`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionLite {
    /// Class index.
    pub class_id: u16,
    /// Confidence in `[0, 1]`.
    pub conf: f32,
    /// xyxy bbox in image coords.
    pub bbox: [f32; 4],
}

/// One `DetectionMsg` as recorded on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionRecord {
    /// Schema version.
    #[serde(default = "default_v")]
    pub v: u32,
    /// Unix-nanosecond timestamp.
    pub ts_ns: u64,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Original frame width.
    pub frame_w: u32,
    /// Original frame height.
    pub frame_h: u32,
    /// Number of detections.
    pub count: u32,
    /// One entry per detection.
    pub dets: Vec<DetectionLite>,
}

impl DetectionRecord {
    /// Build from a wire payload.
    pub fn from_payload(msg: &DetectionMsg) -> Self {
        let dets = msg
            .as_slice()
            .iter()
            .map(|d| DetectionLite {
                class_id: d.class_id,
                conf: d.confidence,
                bbox: d.bbox,
            })
            .collect();
        Self {
            v: 1,
            ts_ns: msg.timestamp_ns,
            frame_index: msg.frame_index,
            frame_w: msg.frame_w,
            frame_h: msg.frame_h,
            count: msg.count,
            dets,
        }
    }
}

/// One pulse histogram entry, JSON-shaped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistEntryLite {
    /// Metric name.
    pub name: String,
    /// Samples in window.
    pub count: u64,
    /// Window mean.
    pub mean: f32,
    /// Window minimum.
    pub min: f32,
    /// Window maximum.
    pub max: f32,
    /// Percentile p50.
    pub p50: f32,
    /// Percentile p95.
    pub p95: f32,
    /// Percentile p99.
    pub p99: f32,
}

/// One pulse counter entry, JSON-shaped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterEntryLite {
    /// Counter name.
    pub name: String,
    /// Lifetime total.
    pub total: u64,
    /// Rolling rate per second.
    pub rate_per_sec: f32,
}

/// One pulse event entry, JSON-shaped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventEntryLite {
    /// Severity (lowercased label).
    pub level: String,
    /// Unix-nanosecond timestamp.
    pub ts_ns: u64,
    /// Source string.
    pub source: String,
    /// Message string.
    pub message: String,
}

/// One `PulseSnapshotMsg` as recorded on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PulseRecord {
    /// Schema version.
    #[serde(default = "default_v")]
    pub v: u32,
    /// Capture timestamp.
    pub ts_ns: u64,
    /// Publisher node id (from inside the snapshot).
    pub publisher: String,
    /// Process uptime at capture in milliseconds.
    pub uptime_ms: u64,
    /// Histograms.
    pub histograms: Vec<HistEntryLite>,
    /// Counters.
    pub counters: Vec<CounterEntryLite>,
    /// Events drained from the pulse ring.
    pub events: Vec<EventEntryLite>,
}

impl PulseRecord {
    /// Build from a wire payload.
    pub fn from_payload(msg: &PulseSnapshotMsg) -> Self {
        let histograms = msg
            .histograms()
            .iter()
            .map(|h| HistEntryLite {
                name: h.name_str().into(),
                count: h.count,
                mean: h.mean,
                min: h.min,
                max: h.max,
                p50: h.p50,
                p95: h.p95,
                p99: h.p99,
            })
            .collect();
        let counters = msg
            .counters()
            .iter()
            .map(|c| CounterEntryLite {
                name: c.name_str().into(),
                total: c.total,
                rate_per_sec: c.rate_per_sec,
            })
            .collect();
        let events = msg
            .events()
            .iter()
            .map(|e| EventEntryLite {
                level: level_to_str(e.level).into(),
                ts_ns: e.timestamp_ns,
                source: e.source_str().into(),
                message: e.message_str().into(),
            })
            .collect();
        Self {
            v: 1,
            ts_ns: msg.captured_at_ns,
            publisher: msg.node_id_str().into(),
            uptime_ms: msg.uptime_ms,
            histograms,
            counters,
            events,
        }
    }
}

fn default_v() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_roundtrip() {
        let msg = CriticalEventMsg::error("inference", "boom");
        let rec = EventRecord::from_payload(&msg);
        let line = serde_json::to_string(&rec).unwrap();
        let back: EventRecord = serde_json::from_str(&line).unwrap();
        assert_eq!(back.level, "error");
        assert_eq!(back.source, "inference");
        assert_eq!(back.message, "boom");
        assert_eq!(back.v, 1);
    }

    #[test]
    fn detection_roundtrip_empty() {
        let mut msg = DetectionMsg::default();
        msg.frame_w = 1920;
        msg.frame_h = 1080;
        msg.timestamp_ns = 42;
        let rec = DetectionRecord::from_payload(&msg);
        let line = serde_json::to_string(&rec).unwrap();
        let back: DetectionRecord = serde_json::from_str(&line).unwrap();
        assert_eq!(back.frame_w, 1920);
        assert_eq!(back.count, 0);
        assert!(back.dets.is_empty());
    }
}
