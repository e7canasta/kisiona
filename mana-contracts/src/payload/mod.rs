//! Wire-format payload types for the bus.
//!
//! Every payload here is `Copy + 'static + repr(C)` so it lives in
//! iceoryx2 shared memory without any Rust-heap allocation.
//!
//! Strings are stored as fixed-size byte arrays (e.g. `[u8; 48]` for
//! names, `[u8; 192]` for messages).  Use [`truncate_into`] to copy a
//! `&str` into one safely — over-long input is silently cut and tagged
//! with a trailing ellipsis so debugging stays painless.

mod control;
pub mod detection;
mod event;
mod freshness;
mod perception;
mod pose;
mod pulse;
mod schema;
mod segment;
mod tracked_entity;
mod vlm;

#[cfg(feature = "frames")]
mod frame;

#[cfg(feature = "crops")]
mod crop;

pub use control::ConfigUpdateMsg;
pub use detection::{origin, Detection, DetectionMsg, MAX_DETECTIONS};
pub use freshness::{frame_freshness, Freshness};
pub use perception::{
    cadence, Cadence, PerceptionNode, PerceptionSpecMsg, MAX_PERCEPTION_NODES,
    PERCEPTION_MODEL_ID_LEN, PERCEPTION_STREAM_ID_LEN,
};
pub use schema::{check_schema, wire_schema_version, BusPayload, SchemaError};
pub use event::{CriticalEventMsg, EventLevel, EVENT_MSG_LEN, EVENT_SOURCE_LEN};
pub use pose::{FAMILY_DETR, FAMILY_YOLO, ModelFamily, PoseDetection, PoseKeypoint, PoseMsg, COCO_KEYPOINTS, MAX_POSES};
pub use pulse::{
    CounterEntry, EventEntry, HistEntry, NodeIdBytes, PulseSnapshotMsg, METRIC_NAME_LEN,
    PULSE_COUNTERS_CAP, PULSE_EVENTS_CAP, PULSE_EVENT_MSG_LEN, PULSE_HISTOGRAMS_CAP,
};
pub use segment::{
    Segment, SegmentMsg, SegmentPoint, MAX_SEGMENTS, MAX_SEGMENT_POINTS, SEGMENT_CLASS_NAME_LEN,
};
pub use tracked_entity::{
    diag, profile, ContourPoint, EntityRole, KptWire, TrackedEntity, TrackedEntityError,
    TrackedEntityMsg, CLASS_NAME_LEN, MAX_CONTOUR_POINTS, MAX_TRACKED_ENTITIES, SOURCE_ID_LEN,
};
pub use vlm::{
    VlmPoint, VlmSpatialMsg, MAX_VLM_POINTS, VLM_LABEL_LEN,
};

#[cfg(feature = "frames")]
pub use frame::{FrameMsg, PixelFormat, FRAME_MAX_BYTES, FRAME_MAX_H, FRAME_MAX_W};

#[cfg(feature = "crops")]
pub use crop::{CropBatchMsg, CropMeta, CROP_BYTES, CROP_H, CROP_W, MAX_CROPS};

/// Copy a `&str` into a fixed-size byte buffer.  Trailing bytes are
/// zero-filled, oversize input gets a `…` (`0xE2 0x80 0xA6`) tail.
pub fn truncate_into<const N: usize>(src: &str, dst: &mut [u8; N]) {
    let bytes = src.as_bytes();
    if bytes.len() <= N {
        dst[..bytes.len()].copy_from_slice(bytes);
        for b in &mut dst[bytes.len()..] {
            *b = 0;
        }
    } else if N >= 3 {
        // Find a UTF-8 boundary so the prefix is still valid utf-8.
        let mut cut = N - 3;
        while cut > 0 && (bytes[cut] & 0b1100_0000) == 0b1000_0000 {
            cut -= 1;
        }
        dst[..cut].copy_from_slice(&bytes[..cut]);
        dst[cut] = 0xE2;
        dst[cut + 1] = 0x80;
        dst[cut + 2] = 0xA6;
        for b in &mut dst[cut + 3..] {
            *b = 0;
        }
    } else {
        dst[..N].copy_from_slice(&bytes[..N]);
    }
}

/// Read a fixed-size byte buffer back as a `&str`, dropping trailing
/// zero bytes.  Returns `""` on invalid UTF-8.
pub fn read_str<const N: usize>(buf: &[u8; N]) -> &str {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(N);
    core::str::from_utf8(&buf[..end]).unwrap_or("")
}
