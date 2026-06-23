//! Atomic counter with rolling rate.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// A monotonic counter.  Stores the lifetime total atomically and a
/// recent baseline so the rate per second can be derived between
/// snapshot ticks.
pub struct AtomicCounter {
    name: String,
    total: AtomicU64,
    last_total: AtomicU64,
    last_at: parking_lot::Mutex<Instant>,
}

/// Counter statistics snapshot.
#[derive(Debug, Clone, Copy)]
pub struct CounterStats {
    /// Lifetime total since process start.
    pub total: u64,
    /// Increments per second since last [`AtomicCounter::tick_rate`].
    pub rate_per_sec: f32,
}

impl AtomicCounter {
    /// Create a new counter named `name`, starting at zero.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            total: AtomicU64::new(0),
            last_total: AtomicU64::new(0),
            last_at: parking_lot::Mutex::new(Instant::now()),
        }
    }

    /// Counter name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Increment by one.
    #[inline]
    pub fn inc(&self) {
        self.total.fetch_add(1, Ordering::Relaxed);
    }

    /// Increment by `n`.
    #[inline]
    pub fn add(&self, n: u64) {
        self.total.fetch_add(n, Ordering::Relaxed);
    }

    /// Compute current stats and roll the rate baseline forward.
    pub fn tick_rate(&self) -> CounterStats {
        let total = self.total.load(Ordering::Relaxed);
        let mut last_at = self.last_at.lock();
        let prev_total = self.last_total.swap(total, Ordering::Relaxed);
        let now = Instant::now();
        let dt = now.duration_since(*last_at).as_secs_f32().max(1e-6);
        *last_at = now;
        let rate = (total.saturating_sub(prev_total) as f32) / dt;
        CounterStats {
            total,
            rate_per_sec: rate,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::sleep;
    use std::time::Duration;

    #[test]
    fn rate_matches_increments_over_time() {
        let c = AtomicCounter::new("test");
        // burn the first tick to set baseline
        let _ = c.tick_rate();
        for _ in 0..100 {
            c.inc();
        }
        sleep(Duration::from_millis(100));
        let s = c.tick_rate();
        assert_eq!(s.total, 100);
        // 100 increments in ~0.1 s → ~1000/s.  Generous tolerance for CI.
        assert!(
            s.rate_per_sec > 400.0 && s.rate_per_sec < 2000.0,
            "rate_per_sec={}",
            s.rate_per_sec
        );
    }
}
