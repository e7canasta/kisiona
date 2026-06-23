//! Fixed‑capacity ring buffer with `std::time::Instant` timestamps.
//! Used by consumers (TUI, brain, recorder) to keep a bounded history
//! of HSM diagnostic snapshots without unbounded allocation.

use std::time::Instant;

/// One frame of diagnostic data — a timestamped value.
/// `V` is typically a `u16` (diag flags), `u8` (bed or person state),
/// or any `Copy` type.
#[derive(Debug, Clone, Copy)]
pub struct DiagFrame<V: Copy> {
    pub at: Instant,
    pub value: V,
}

/// Fixed‑capacity ring buffer of [`DiagFrame`] entries.
/// Oldest entries are dropped when capacity is exceeded.
#[derive(Debug, Clone)]
pub struct RingBuffer<V: Copy> {
    buffer: Vec<DiagFrame<V>>,
    capacity: usize,
    head: usize,
    count: usize,
}

impl<V: Copy> RingBuffer<V> {
    /// Create a new ring buffer with the given capacity.
    /// Actual storage is pre‑allocated.
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(capacity),
            capacity: capacity.max(1),
            head: 0,
            count: 0,
        }
    }

    /// Push a value with the current timestamp.
    pub fn push_now(&mut self, value: V) {
        self.push_at(Instant::now(), value);
    }

    /// Push a value with an explicit timestamp.
    pub fn push_at(&mut self, at: Instant, value: V) {
        let frame = DiagFrame { at, value };
        if self.count < self.capacity {
            self.buffer.push(frame);
            self.count += 1;
        } else {
            self.buffer[self.head] = frame;
            self.head = (self.head + 1) % self.capacity;
        }
    }

    /// Number of entries currently stored.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterate over entries in insertion order (oldest first).
    pub fn iter(&self) -> impl Iterator<Item = &DiagFrame<V>> {
        let (older, newer) = if self.count < self.capacity {
            (&self.buffer[..self.count], &[][..])
        } else {
            let (h, t) = self.buffer.split_at(self.head);
            (t, h)
        };
        older.iter().chain(newer.iter())
    }

    /// The oldest entry, if any.
    pub fn front(&self) -> Option<&DiagFrame<V>> {
        if self.count == 0 {
            return None;
        }
        let idx = if self.count < self.capacity { 0 } else { self.head };
        Some(&self.buffer[idx])
    }

    /// The most recent entry, if any.
    pub fn back(&self) -> Option<&DiagFrame<V>> {
        if self.count == 0 {
            return None;
        }
        let idx = if self.count < self.capacity {
            self.count - 1
        } else {
            (self.head + self.capacity - 1) % self.capacity
        };
        Some(&self.buffer[idx])
    }

    /// Clear all entries.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.head = 0;
        self.count = 0;
    }

    /// Search backward from newest to oldest for the first frame
    /// whose age (elapsed since `now`) is >= `target_s` seconds.
    /// Returns `None` if the buffer is empty.
    pub fn sample_at_age(&self, now: Instant, target_s: f32) -> Option<V> {
        // Walk backward through the buffer in insertion order.
        for i in (0..self.count).rev() {
            let idx = if self.count < self.capacity {
                i
            } else {
                (self.head + i) % self.capacity
            };
            let age = now.duration_since(self.buffer[idx].at).as_secs_f32();
            if age >= target_s {
                return Some(self.buffer[idx].value);
            }
        }
        self.back().map(|f| f.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn push_and_iterate() {
        let mut rb = RingBuffer::new(3);
        rb.push_at(Instant::now(), 10);
        rb.push_at(Instant::now(), 20);
        rb.push_at(Instant::now(), 30);
        let vals: Vec<u16> = rb.iter().map(|f| f.value).collect();
        assert_eq!(vals, vec![10, 20, 30]);
    }

    #[test]
    fn overwrites_when_full() {
        let mut rb = RingBuffer::new(3);
        let t0 = Instant::now();
        rb.push_at(t0, 1);
        rb.push_at(t0, 2);
        rb.push_at(t0, 3);
        rb.push_at(t0, 4); // overwrites 1
        let vals: Vec<u16> = rb.iter().map(|f| f.value).collect();
        assert_eq!(vals, vec![2, 3, 4]);
    }

    #[test]
    fn front_and_back() {
        let mut rb = RingBuffer::new(3);
        let t0 = Instant::now();
        rb.push_at(t0, 10);
        rb.push_at(t0, 20);
        rb.push_at(t0, 30);
        rb.push_at(t0, 40);
        assert_eq!(rb.front().unwrap().value, 20);
        assert_eq!(rb.back().unwrap().value, 40);
    }

    #[test]
    fn empty_buffer() {
        let rb = RingBuffer::<u16>::new(5);
        assert!(rb.is_empty());
        assert_eq!(rb.len(), 0);
        assert!(rb.front().is_none());
        assert!(rb.back().is_none());
    }

    #[test]
    fn sample_at_age() {
        let mut rb = RingBuffer::new(10);
        let t0 = Instant::now();
        rb.push_at(t0 - Duration::from_secs_f32(3.0), 100);
        rb.push_at(t0 - Duration::from_secs_f32(2.0), 200);
        rb.push_at(t0 - Duration::from_secs_f32(1.0), 300);
        rb.push_at(t0, 400);
        let v = rb.sample_at_age(t0, 1.5);
        assert_eq!(v, Some(200));
    }

    #[test]
    fn sample_at_age_empty_returns_none() {
        let rb = RingBuffer::<u16>::new(5);
        assert_eq!(rb.sample_at_age(Instant::now(), 1.0), None);
    }
}
