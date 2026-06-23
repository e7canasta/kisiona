#![warn(missing_docs)]

//! `mana-pulse` — embedded observability with PLC-style autonomy.
//!
//! Each process owns a small, fixed-size sliding window of metrics and
//! events; nothing persists to disk by default and nothing leaves the
//! process unless you ask it to.  Two delivery options:
//!
//! - **Bus** (`bus` feature) — periodically publish a
//!   [`PulseSnapshotMsg`](mana_bus::payload::PulseSnapshotMsg) to
//!   `mana/pulse/{node_id}` via `mana-bus` / iceoryx2.  Zero-copy, no
//!   daemon, no network.  Any sibling process can subscribe.
//! - **HTTP** (`http` feature) — `GET /state` returns the same snapshot
//!   serialized as JSON.  Useful for quick `curl` debug without
//!   wiring a subscriber.
//!
//! Both can run at once or neither — the recording API is non-blocking
//! and lock-light regardless.
//!
//! # Usage
//!
//! ```no_run
//! use mana_pulse::{observe, Level};
//!
//! observe::histogram("inference_ms").record(13.2);
//! observe::counter("frames").inc();
//! observe::event("decode", Level::Error, "vaapi init failed");
//! ```
//!
//! Initialise once at process startup:
//!
//! ```no_run
//! # use std::time::Duration;
//! mana_pulse::start(mana_pulse::Config {
//!     node_id: "cam_north".into(),
//!     window: Duration::from_secs(60),
//!     ..Default::default()
//! });
//! ```

mod counter;
mod event_ring;
mod histogram;
mod observatory;
mod ticker;
mod window;

pub mod observe;
pub mod snapshot;

#[cfg(feature = "http")]
pub mod http;

pub use event_ring::Level;
pub use observatory::{init, start, Config, Observatory};
pub use snapshot::take_snapshot;
#[cfg(feature = "bus")]
pub use ticker::SnapshotTicker;
