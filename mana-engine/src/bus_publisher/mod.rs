//! Background workers that publish bus payloads over iceoryx2.
//!
//! Same pattern as [`crate::sink::AsyncOutputSink`]: a thread + bounded
//! channel.  Keeps the iceoryx2 `Publisher` (which is `!Sync`) local to
//! the worker, and gives the pipeline an `Arc<…Publisher>` it can share
//! between the streaming and pipelined modes.
//!
//! Detection messages go through [`DetectionPublisher`] (~5 KB, copied
//! by value).  Heavy raw-pixel payloads (`FrameMsg`, `CropBatchMsg`) go
//! through [`FramePublisher`] / [`CropPublisher`], which use the
//! [`Publisher::loan_uninit`] path so the multi-megabyte slot is never
//! materialised on the thread stack.

mod detection;
mod worker;

#[cfg(feature = "bus-segments")]
mod segment;

#[cfg(feature = "bus-poses")]
mod pose;

#[cfg(feature = "bus-frames")]
mod frame;

#[cfg(feature = "bus-crops")]
mod crop;

#[cfg(feature = "bus-entities")]
mod entities;

pub use detection::DetectionPublisher;

#[cfg(feature = "bus-segments")]
pub use segment::SegmentPublisher;

#[cfg(feature = "bus-poses")]
pub use pose::PosePublisher;

#[cfg(feature = "bus-frames")]
pub use frame::FramePublisher;

#[cfg(feature = "bus-crops")]
pub use crop::CropPublisher;

#[cfg(feature = "bus-entities")]
pub use entities::EntitiesPublisher;

// Re-exports so the engine can reach pulse types via `bus`
#[allow(unused_imports)]
pub(crate) use mana_bus::payload as bus_payload;
#[allow(dead_code)]
type _PulseUse = mana_bus::payload::PulseSnapshotMsg;
