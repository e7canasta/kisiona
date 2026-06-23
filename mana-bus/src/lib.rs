#![warn(missing_docs)]

//! `mana-bus` — typed pub/sub message bus for mana-vision processes.
//!
//! Built on top of [iceoryx2] — pure-Rust, daemon-less, zero-copy shared
//! memory.  Each topic is a strongly-typed channel between processes on
//! the same host; payloads must be `Copy + 'static + repr(C)` because
//! they live in shared memory pre-allocated by iceoryx2.
//!
//! # Topic naming
//!
//! ```text
//! mana/<kind>/<node_id>
//! mana/detections/<node_id>/<source_id>   # optional multi-source suffix
//!     pulse        — rolling-window metrics + events (mana-pulse)
//!     events       — critical system events
//!     detections   — post-NMS inference output
//!     poses        — pose detections with 17 COCO keypoints
//!     segments     — segmentation polygons
//!     frames       — raw decode frame (HEAVY, opt-in via `frames` feature)
//!     crops        — centred crop / ROI
//!     control      — control-plane commands to a node
//! ```
//!
//! `node_id` resolves in this order: `MANA_NODE_ID` env, the value passed
//! to [`Node::with_id`], or `{hostname}-{pid}` as fallback.
//!
//! # Example
//!
//! ```no_run
//! use mana_bus::{Node, Topic};
//! use mana_bus::payload::CriticalEventMsg;
//!
//! # fn main() -> Result<(), mana_bus::ManaBusError> {
//! let node = Node::current()?;
//! let topic: Topic<CriticalEventMsg> = Topic::events("cam_north");
//!
//! let publisher = node.publisher(&topic)?;
//! let mut slot = publisher.loan()?;
//! slot.write(CriticalEventMsg::error("startup", "VA-API not available"));
//! slot.send()?;
//! # Ok(())
//! # }
//! ```

mod error;
mod node;
mod publisher;
mod subscriber;
mod topic;
pub mod watcher;

pub mod discovery;

/// Wire payload types and schema-versioning discipline.
///
/// Re-exported from [`mana_contracts`] — the published language lives in a
/// transport-agnostic crate so producers/consumers can depend on the
/// contract without pulling iceoryx2.  This bus builds the transport on top.
pub use mana_contracts::payload;
pub use mana_contracts::ring_buffer;

pub use error::ManaBusError;
pub use node::{node_id_default, Node};
pub use publisher::{Loan, LoanUninit, Publisher};
pub use subscriber::{Sample, Subscriber};
pub use topic::{Kind, Topic};
pub use watcher::Watcher;

pub use iceoryx2::prelude::CallbackProgression;
pub use iceoryx2::waitset::{
    WaitSet, WaitSetAttachmentId, WaitSetAttachmentError, WaitSetBuilder, WaitSetCreateError,
    WaitSetGuard, WaitSetRunError, WaitSetRunResult,
};
