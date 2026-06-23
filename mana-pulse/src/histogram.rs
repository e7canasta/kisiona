//! Sliding-window histogram with percentiles computed on demand.

use crate::window::SampleRing;

/// One named metric backed by a [`SampleRing`].  Percentiles are
/// computed at snapshot time by sorting the materialised window — no
/// streaming approximation, no allocations on the hot path beyond the
/// existing ring slot.
pub struct SlidingHistogram {
    name: String,
    ring: SampleRing,
}

/// Histogram statistics over a window snapshot.
#[derive(Debug, Clone, Copy)]
pub struct HistStats {
    /// Sample count.
    pub count: u64,
    /// Arithmetic mean.
    pub mean: f32,
    /// Minimum sample.
    pub min: f32,
    /// Maximum sample.
    pub max: f32,
    /// Median.
    pub p50: f32,
    /// 95th percentile.
    pub p95: f32,
    /// 99th percentile.
    pub p99: f32,
}

impl SlidingHistogram {
    /// Build a histogram for `name` with a window of `capacity` samples.
    pub fn new(name: impl Into<String>, capacity: usize) -> Self {
        Self {
            name: name.into(),
            ring: SampleRing::new(capacity),
        }
    }

    /// Metric name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Record a new sample.
    #[inline]
    pub fn record(&self, value: f32) {
        self.ring.push(value);
    }

    /// Compute current window statistics.  Returns `None` on empty
    /// window.
    pub fn stats(&self) -> Option<HistStats> {
        let mut snap = self.ring.snapshot();
        if snap.is_empty() {
            return None;
        }
        snap.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let count = snap.len() as u64;
        let sum: f64 = snap.iter().map(|&v| v as f64).sum();
        let mean = (sum / count as f64) as f32;
        let min = snap[0];
        let max = snap[snap.len() - 1];
        Some(HistStats {
            count,
            mean,
            min,
            max,
            p50: percentile(&snap, 0.50),
            p95: percentile(&snap, 0.95),
            p99: percentile(&snap, 0.99),
        })
    }
}

fn percentile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    let idx = (q * (n as f64 - 1.0)).round() as usize;
    sorted[idx.min(n - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_against_sorted_ref() {
        let h = SlidingHistogram::new("test", 100);
        for i in 1..=100 {
            h.record(i as f32);
        }
        let s = h.stats().unwrap();
        assert_eq!(s.count, 100);
        assert_eq!(s.min, 1.0);
        assert_eq!(s.max, 100.0);
        // With 100 samples ascending 1..=100, p50 ~ 50, p95 ~ 95, p99 ~ 99
        assert!((s.p50 - 50.0).abs() < 1.5);
        assert!((s.p95 - 95.0).abs() < 1.5);
        assert!((s.p99 - 99.0).abs() < 1.5);
    }

    #[test]
    fn empty_returns_none() {
        let h = SlidingHistogram::new("empty", 32);
        assert!(h.stats().is_none());
    }
}
