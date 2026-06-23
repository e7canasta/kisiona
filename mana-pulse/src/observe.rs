//! Recording API — non-blocking handles to the global observatory.
//!
//! These are the only entry points call sites need.  Holding the
//! returned `Arc` skips the registry lookup on subsequent calls — keep
//! one per hot loop if you care about the few extra nanoseconds.

use crate::counter::AtomicCounter;
use crate::event_ring::Level;
use crate::histogram::SlidingHistogram;
use crate::observatory::current;
use std::sync::Arc;

/// Get (or create) a named histogram.
#[inline]
pub fn histogram(name: &str) -> Arc<SlidingHistogram> {
    current().histogram(name)
}

/// Get (or create) a named counter.
#[inline]
pub fn counter(name: &str) -> Arc<AtomicCounter> {
    current().counter(name)
}

/// Record an event.
#[inline]
pub fn event(source: &str, level: Level, message: &str) {
    current().event(source, level, message);
}
