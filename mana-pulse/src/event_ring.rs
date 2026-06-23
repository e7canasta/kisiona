//! Ring of recent events, drained at every snapshot.

use parking_lot::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Event severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Informational.
    Info,
    /// Recoverable problem.
    Warn,
    /// Stage failure.
    Error,
    /// Imminent process death / restart.
    Fatal,
}

impl Level {
    /// Wire value matching [`mana_bus::payload::EventLevel`].
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Info => 0,
            Self::Warn => 1,
            Self::Error => 2,
            Self::Fatal => 3,
        }
    }
}

/// One recorded event.
///
/// Fields are written by [`EventRing::push`] on every build but only *read*
/// by the snapshot drain path, which is compiled under the `bus` feature.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EventRecord {
    /// Severity level.
    pub level: Level,
    /// Origin subsystem.
    pub source: String,
    /// Human-readable message.
    pub message: String,
    /// Unix nanoseconds at record time.
    pub timestamp_ns: u64,
}

/// Bounded ring of events.  Drained whole on every snapshot tick.
pub struct EventRing {
    inner: Mutex<RingInner>,
}

struct RingInner {
    buf: Vec<Option<EventRecord>>,
    cap: usize,
    head: usize,
    len: usize,
}

impl EventRing {
    /// Build a ring with `capacity` slots.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            inner: Mutex::new(RingInner {
                buf: (0..cap).map(|_| None).collect(),
                cap,
                head: 0,
                len: 0,
            }),
        }
    }

    /// Record a new event, dropping the oldest if the ring is full.
    pub fn push(&self, level: Level, source: impl Into<String>, message: impl Into<String>) {
        let record = EventRecord {
            level,
            source: source.into(),
            message: message.into(),
            timestamp_ns: now_ns(),
        };
        let mut g = self.inner.lock();
        let h = g.head;
        g.buf[h] = Some(record);
        g.head = (h + 1) % g.cap;
        if g.len < g.cap {
            g.len += 1;
        }
    }

    /// Drain the ring into a chronological `Vec` and reset it.
    ///
    /// Consumed by the snapshot tick under the `bus` feature (and by tests).
    #[allow(dead_code)]
    pub fn drain(&self) -> Vec<EventRecord> {
        let mut g = self.inner.lock();
        if g.len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(g.len);
        let start = if g.len < g.cap { 0 } else { g.head };
        for i in 0..g.len {
            let idx = (start + i) % g.cap;
            if let Some(rec) = g.buf[idx].take() {
                out.push(rec);
            }
        }
        g.head = 0;
        g.len = 0;
        out
    }
}

/// Unix-epoch nanoseconds, saturating to 0 for times before the epoch.
pub(crate) fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_returns_chronological_and_clears() {
        let r = EventRing::new(8);
        r.push(Level::Info, "src", "a");
        r.push(Level::Warn, "src", "b");
        r.push(Level::Error, "src", "c");
        let drained = r.drain();
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].message, "a");
        assert_eq!(drained[2].message, "c");
        // ring should be empty now
        assert!(r.drain().is_empty());
    }

    #[test]
    fn overflow_drops_oldest() {
        let r = EventRing::new(2);
        r.push(Level::Info, "s", "1");
        r.push(Level::Info, "s", "2");
        r.push(Level::Info, "s", "3");
        let d = r.drain();
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].message, "2");
        assert_eq!(d[1].message, "3");
    }
}
