//! Execution strategy — selects between single‑frame and batched inference
//! at construction time (Strategy pattern / kernel ops‑table style).
//!
//! ```text
//! ┌─────────────┐       delegates to       ┌──────────────────┐
//! │  Pipeline   │ ────────────────────────► │ ExecutionStrategy │
//! │  (context)  │                           │ (interface)       │
//! └─────────────┘                           └──────┬───────────┘
//!                                          ┌──────┴───────────┐
//!                                    ┌─────┴─────┐     ┌──────┴──────┐
//!                                    │  Simple   │     │    Drain    │
//!                                    │ one−frame │     │ NAPI collect│
//!                                    └───────────┘     └─────────────┘
//! ```
//!
//! The strategy is chosen when the pipeline is built.  At runtime the
//! dispatch is a zero‑cost `match` on the enum — no vtable indirection.

use std::collections::HashMap;
use std::fmt;

/// Which execution algorithm the pipeline uses.
#[derive(Debug, Clone)]
pub(crate) enum Strategy {
    /// Process one frame at a time (blocking `next_frame`).
    ///
    /// Best for single‑source or integrated GPUs where batching does
    /// not improve throughput but adds overhead.
    Simple,

    /// NAPI‑style opportunistic drain: block for the first frame,
    /// then non‑blocking `try_next_frame` until deadline with
    /// per‑source deduplication.
    Drain {
        /// Maximum frames per drain cycle.
        max_size: usize,
        /// Maximum time (ms) to wait for additional frames after
        /// the first one arrives.  Zero means don't wait at all.
        timeout_ms: u64,
        /// Number of configured sources (needed for deciding
        /// whether to wait for additional frames).
        source_count: usize,
        /// Per‑source latency budgets.  If any frame in the batch
        /// exceeds its budget, the batch is flushed immediately.
        source_max_latency_ms: HashMap<String, u64>,
    },
}

impl Strategy {
    pub fn simple() -> Self {
        Self::Simple
    }

    pub fn drain(
        max_size: usize,
        timeout_ms: u64,
        source_count: usize,
        source_max_latency_ms: HashMap<String, u64>,
    ) -> Self {
        Self::Drain {
            max_size,
            timeout_ms,
            source_count,
            source_max_latency_ms,
        }
    }
}

impl Default for Strategy {
    fn default() -> Self {
        Self::Simple
    }
}

impl fmt::Display for Strategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Simple => write!(f, "simple"),
            Self::Drain {
                max_size,
                timeout_ms,
                source_count,
                ..
            } => {
                write!(
                    f,
                    "drain(max={max_size}, timeout={timeout_ms}ms, sources={source_count})"
                )
            }
        }
    }
}
