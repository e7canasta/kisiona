//! Hot-reconfig control payload sent to `mana/control/<node_id>`.
//!
//! A `0.0` or `0` in any field means "keep current value" — the
//! receiver merges non-zero fields into the running NMS config.

/// Wire-format payload for a runtime config update (non-max suppression
/// params).
///
/// Sent to `mana/control/<node_id>`. The serving pipeline drains its
/// control subscriber at every frame boundary and applies non-zero
/// fields, leaving zero-valued fields unchanged.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ConfigUpdateMsg {
    /// Wire schema version, must be [`SCHEMA_VERSION`](Self::SCHEMA_VERSION).
    pub schema_version: u32,
    /// Detection confidence threshold (0.0–1.0). `0.0` = keep current.
    pub confidence_threshold: f32,
    /// NMS IoU threshold (0.0–1.0). `0.0` = keep current.
    pub iou_threshold: f32,
    /// Max detections per frame. `0` = keep current.
    pub max_det: u32,
    /// Explicit padding for alignment.
    pub _pad: [u8; 4],
}

impl ConfigUpdateMsg {
    /// Current wire protocol version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Construct a config update with the given NMS values.
    pub fn new(confidence_threshold: f32, iou_threshold: f32, max_det: u32) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            confidence_threshold,
            iou_threshold,
            max_det,
            _pad: [0u8; 4],
        }
    }

    /// Returns `true` when all fields are zero (i.e. no-op update).
    pub fn is_empty(&self) -> bool {
        self.confidence_threshold == 0.0 && self.iou_threshold == 0.0 && self.max_det == 0
    }
}

impl Default for ConfigUpdateMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            confidence_threshold: 0.0,
            iou_threshold: 0.0,
            max_det: 0,
            _pad: [0u8; 4],
        }
    }
}
