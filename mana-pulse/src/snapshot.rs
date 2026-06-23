//! Snapshot assembly — produces a fixed-size view of the observatory
//! suitable for publishing over [`mana_bus`] or serialising to JSON.

#[cfg(feature = "bus")]
use crate::event_ring::now_ns;
#[cfg(feature = "bus")]
use crate::observatory::Observatory;

/// Capture a snapshot of the observatory.
///
/// The returned struct is identical to
/// [`mana_bus::payload::PulseSnapshotMsg`] when the `bus` feature is
/// on; without the feature it falls back to an internal mirror with
/// identical layout but no wire-format guarantee.
#[cfg(feature = "bus")]
pub fn take_snapshot(obs: &Observatory) -> mana_bus::payload::PulseSnapshotMsg {
    use mana_bus::payload::{
        truncate_into, CounterEntry, EventEntry, HistEntry, PulseSnapshotMsg, METRIC_NAME_LEN,
        PULSE_COUNTERS_CAP, PULSE_EVENTS_CAP, PULSE_HISTOGRAMS_CAP,
    };

    let mut snap = PulseSnapshotMsg::default();
    truncate_into(obs.node_id(), &mut snap.node_id);
    snap.captured_at_ns = now_ns();
    snap.uptime_ms = obs.uptime_ms();

    // Histograms.
    let hists = obs.histograms.read();
    let mut hi = 0usize;
    for h in hists.iter() {
        if hi >= PULSE_HISTOGRAMS_CAP {
            break;
        }
        if let Some(s) = h.stats() {
            let mut entry = HistEntry {
                count: s.count,
                mean: s.mean,
                min: s.min,
                max: s.max,
                p50: s.p50,
                p95: s.p95,
                p99: s.p99,
                name: [0; METRIC_NAME_LEN],
            };
            truncate_into(h.name(), &mut entry.name);
            snap.histograms[hi] = entry;
            hi += 1;
        }
    }
    snap.histograms_used = hi as u32;
    drop(hists);

    // Counters.
    let counters = obs.counters.read();
    let mut ci = 0usize;
    for c in counters.iter() {
        if ci >= PULSE_COUNTERS_CAP {
            break;
        }
        let s = c.tick_rate();
        let mut entry = CounterEntry {
            total: s.total,
            rate_per_sec: s.rate_per_sec,
            name: [0; METRIC_NAME_LEN],
            _pad: 0,
        };
        truncate_into(c.name(), &mut entry.name);
        snap.counters[ci] = entry;
        ci += 1;
    }
    snap.counters_used = ci as u32;
    drop(counters);

    // Events.
    let drained = obs.events.drain();
    let count = drained.len().min(PULSE_EVENTS_CAP);
    for (i, rec) in drained.into_iter().take(count).enumerate() {
        snap.events[i] = EventEntry::new(rec.level.as_u8(), &rec.source, &rec.message);
        snap.events[i].timestamp_ns = rec.timestamp_ns;
    }
    snap.events_used = count as u32;

    snap
}

#[cfg(not(feature = "bus"))]
pub use fallback::take_snapshot;

#[cfg(not(feature = "bus"))]
mod fallback {
    use crate::observatory::Observatory;

    /// Empty snapshot type when `bus` feature is off.  Kept so the
    /// public API doesn't gate on features.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct Snapshot;

    /// No-op snapshot — `bus` feature is required to assemble a real one.
    pub fn take_snapshot(_obs: &Observatory) -> Snapshot {
        Snapshot
    }
}
