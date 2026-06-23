//! Bounded ring buffer for sliding-window aggregation.
//!
//! Single-writer / single-reader pattern: hot recording paths push under
//! a `parking_lot::Mutex`; the snapshot path drains a `Vec` copy.  The
//! lock window is microseconds and never contended at recording rates
//! we care about (sub-MHz of records per metric).

use parking_lot::Mutex;

/// Fixed-capacity ring buffer of `f32` samples.
pub struct SampleRing {
    inner: Mutex<RingInner>,
}

struct RingInner {
    buf: Vec<f32>,
    cap: usize,
    head: usize, // next write slot
    len: usize,  // current population
}

impl SampleRing {
    /// Create a new ring with `capacity` slots.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            inner: Mutex::new(RingInner {
                buf: vec![0.0; cap],
                cap,
                head: 0,
                len: 0,
            }),
        }
    }

    /// Push a new sample, overwriting the oldest if full.
    pub fn push(&self, v: f32) {
        let mut g = self.inner.lock();
        let h = g.head;
        g.buf[h] = v;
        g.head = (h + 1) % g.cap;
        if g.len < g.cap {
            g.len += 1;
        }
    }

    /// Copy out the current samples in chronological order (oldest →
    /// newest).  Empty ring returns an empty vec.
    pub fn snapshot(&self) -> Vec<f32> {
        let g = self.inner.lock();
        if g.len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(g.len);
        let start = if g.len < g.cap { 0 } else { g.head };
        for i in 0..g.len {
            out.push(g.buf[(start + i) % g.cap]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_around_keeps_latest() {
        let r = SampleRing::new(4);
        for i in 0..6 {
            r.push(i as f32);
        }
        // 0,1 dropped; expect 2,3,4,5
        assert_eq!(r.snapshot(), vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn empty_snapshot() {
        let r = SampleRing::new(8);
        assert!(r.snapshot().is_empty());
    }

    #[test]
    fn partial_fill_chronological() {
        let r = SampleRing::new(8);
        r.push(1.0);
        r.push(2.0);
        r.push(3.0);
        assert_eq!(r.snapshot(), vec![1.0, 2.0, 3.0]);
    }
}
