//! Pulse snapshot payload — fixed-size view of one node's metrics.
//!
//! Owned by `mana-bus` (not `mana-pulse`) so that consumers can decode
//! pulse snapshots without depending on the pulse crate's runtime.

use super::{read_str, truncate_into};

/// Fixed length of node id and metric name fields.
pub const METRIC_NAME_LEN: usize = 48;
/// Maximum number of distinct histograms per snapshot.
pub const PULSE_HISTOGRAMS_CAP: usize = 32;
/// Maximum number of distinct counters per snapshot.
pub const PULSE_COUNTERS_CAP: usize = 32;
/// Maximum number of events drained per snapshot.
pub const PULSE_EVENTS_CAP: usize = 64;
/// Length of the event message field inside a pulse snapshot.
pub const PULSE_EVENT_MSG_LEN: usize = 128;

/// Inline node identifier.
pub type NodeIdBytes = [u8; METRIC_NAME_LEN];

/// One histogram, summarised over the sliding window.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HistEntry {
    /// Histogram name, padded with zeros.
    pub name: [u8; METRIC_NAME_LEN],
    /// Number of samples in the window.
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

impl Default for HistEntry {
    fn default() -> Self {
        Self {
            name: [0; METRIC_NAME_LEN],
            count: 0,
            mean: 0.0,
            min: 0.0,
            max: 0.0,
            p50: 0.0,
            p95: 0.0,
            p99: 0.0,
        }
    }
}

impl HistEntry {
    /// Read the metric name as a `&str`.
    pub fn name_str(&self) -> &str {
        read_str(&self.name)
    }
}

/// One counter, with lifetime total and rolling rate.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CounterEntry {
    /// Counter name.
    pub name: [u8; METRIC_NAME_LEN],
    /// Lifetime total since process start.
    pub total: u64,
    /// Increments per second over the rolling window.
    pub rate_per_sec: f32,
    /// Padding to keep struct size predictable.
    pub _pad: u32,
}

impl Default for CounterEntry {
    fn default() -> Self {
        Self {
            name: [0; METRIC_NAME_LEN],
            total: 0,
            rate_per_sec: 0.0,
            _pad: 0,
        }
    }
}

impl CounterEntry {
    /// Read the counter name as a `&str`.
    pub fn name_str(&self) -> &str {
        read_str(&self.name)
    }
}

/// One event drained from the per-node ring into a snapshot.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EventEntry {
    /// Severity level (mirrors [`crate::payload::EventLevel`]).
    pub level: u8,
    /// Padding for alignment.
    pub _pad: [u8; 7],
    /// Unix-nanosecond timestamp.
    pub timestamp_ns: u64,
    /// Source subsystem.
    pub source: [u8; METRIC_NAME_LEN],
    /// Short event message.
    pub message: [u8; PULSE_EVENT_MSG_LEN],
}

impl Default for EventEntry {
    fn default() -> Self {
        Self {
            level: 0,
            _pad: [0; 7],
            timestamp_ns: 0,
            source: [0; METRIC_NAME_LEN],
            message: [0; PULSE_EVENT_MSG_LEN],
        }
    }
}

impl EventEntry {
    /// Build an entry with the current timestamp.
    pub fn new(level: u8, source: &str, message: &str) -> Self {
        let mut e = Self {
            level,
            _pad: [0; 7],
            timestamp_ns: now_ns(),
            source: [0; METRIC_NAME_LEN],
            message: [0; PULSE_EVENT_MSG_LEN],
        };
        truncate_into(source, &mut e.source);
        truncate_into(message, &mut e.message);
        e
    }

    /// Read the source string.
    pub fn source_str(&self) -> &str {
        read_str(&self.source)
    }
    /// Read the message string.
    pub fn message_str(&self) -> &str {
        read_str(&self.message)
    }
}

/// One full snapshot of a node's pulse state.
///
/// Roughly 25 KB.  Published periodically by `mana-pulse` on
/// `mana/pulse/{node_id}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PulseSnapshotMsg {
    /// Wire format version.
    pub schema_version: u32,
    /// Padding for alignment.
    pub _pad0: u32,
    /// Identifier of the publishing node.
    pub node_id: NodeIdBytes,
    /// Snapshot timestamp (unix ns).
    pub captured_at_ns: u64,
    /// Process uptime in milliseconds at capture time.
    pub uptime_ms: u64,
    /// Number of valid entries in [`Self::histograms`].
    pub histograms_used: u32,
    /// Number of valid entries in [`Self::counters`].
    pub counters_used: u32,
    /// Number of valid entries in [`Self::events`].
    pub events_used: u32,
    /// Padding for alignment.
    pub _pad1: u32,
    /// Histogram entries — first `histograms_used` are valid.
    pub histograms: [HistEntry; PULSE_HISTOGRAMS_CAP],
    /// Counter entries — first `counters_used` are valid.
    pub counters: [CounterEntry; PULSE_COUNTERS_CAP],
    /// Event entries drained from the ring — first `events_used` valid.
    pub events: [EventEntry; PULSE_EVENTS_CAP],
}

impl Default for PulseSnapshotMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            _pad0: 0,
            node_id: [0; METRIC_NAME_LEN],
            captured_at_ns: 0,
            uptime_ms: 0,
            histograms_used: 0,
            counters_used: 0,
            events_used: 0,
            _pad1: 0,
            histograms: [HistEntry::default(); PULSE_HISTOGRAMS_CAP],
            counters: [CounterEntry::default(); PULSE_COUNTERS_CAP],
            events: [EventEntry::default(); PULSE_EVENTS_CAP],
        }
    }
}

impl PulseSnapshotMsg {
    /// Wire format version. Bump when layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Slice of valid histograms.
    pub fn histograms(&self) -> &[HistEntry] {
        &self.histograms[..self.histograms_used as usize]
    }
    /// Slice of valid counters.
    pub fn counters(&self) -> &[CounterEntry] {
        &self.counters[..self.counters_used as usize]
    }
    /// Slice of valid events.
    pub fn events(&self) -> &[EventEntry] {
        &self.events[..self.events_used as usize]
    }
    /// Read the node id string.
    pub fn node_id_str(&self) -> &str {
        read_str(&self.node_id)
    }
}

fn now_ns() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}
