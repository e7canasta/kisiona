//! Pose payload - boxes and 17 COCO keypoints for one frame.

/// Number of COCO keypoints carried for every pose.
pub const COCO_KEYPOINTS: usize = 17;

/// Maximum poses carried in a single [`PoseMsg`].
pub const MAX_POSES: usize = 256;

/// Model family: YOLO anchor-based head.
pub const FAMILY_YOLO: u8 = 0;
/// Model family: DETR query-based transformer head.
pub const FAMILY_DETR: u8 = 1;

/// Named model families for type-safe matching in consumer code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ModelFamily {
    /// Anchor-based YOLO head — no visibility channel in keypoints.
    Yolo = FAMILY_YOLO,
    /// Transformer-based DETR head — keypoints carry visibility + Cholesky precision.
    Detr = FAMILY_DETR,
}

impl ModelFamily {
    /// Decode from a wire-format byte.
    #[must_use]
    pub fn from_wire(b: u8) -> Option<Self> {
        match b {
            FAMILY_YOLO => Some(Self::Yolo),
            FAMILY_DETR => Some(Self::Detr),
            _ => None,
        }
    }
}

/// One COCO keypoint in original-frame coordinates.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PoseKeypoint {
    /// X coordinate in original-frame pixels.
    pub x: f32,
    /// Y coordinate in original-frame pixels.
    pub y: f32,
    /// Findable confidence — model's certainty the keypoint exists.
    pub confidence: f32,
    /// Visibility score — model's certainty the keypoint is unoccluded.
    /// DETR-family models emit this; YOLO models leave it at 0.
    pub visibility: f32,
}

/// One detected person and its COCO keypoints.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PoseDetection {
    /// Class index.
    pub class_id: u16,
    /// Padding for natural alignment of the f32 fields below.
    pub _pad: [u8; 2],
    /// Detection confidence in `[0, 1]`.
    pub confidence: f32,
    /// Bounding box `[x1, y1, x2, y2]` in original-frame pixels.
    pub bbox: [f32; 4],
    /// Keypoints in canonical COCO order.
    pub keypoints: [PoseKeypoint; COCO_KEYPOINTS],
}

/// All poses produced for one frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PoseMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since UNIX epoch when the message was assembled.
    pub timestamp_ns: u64,
    /// Original frame width.
    pub frame_w: u32,
    /// Original frame height.
    pub frame_h: u32,
    /// Number of valid entries in [`Self::poses`].
    pub count: u32,
    /// Poses dropped because the frame exceeded [`MAX_POSES`].
    ///
    /// `0` means the frame fit entirely.  Reuses the slot formerly reserved
    /// as alignment padding, so the wire layout and iceoryx2 type identity
    /// are unchanged.
    pub dropped: u32,
    /// Model family: [`FAMILY_YOLO`] or [`FAMILY_DETR`].
    pub model_family: u8,
    /// Keypoints per detection (e.g., 17 for COCO).  The wire always
    /// carries [`COCO_KEYPOINTS`] slots; this field tells the consumer
    /// how many are meaningful.
    pub num_keypoints: u8,
    /// Values per keypoint (3 = x,y,conf; 4 = x,y,findable,visible).
    pub kpt_dim: u8,
    /// Reserved padding for 8‑byte alignment.  MUST be kept large enough
    /// so the total header stays a multiple of 8.
    pub _reserved: [u8; 5],
    /// Pose slots; the first [`Self::count`] are valid.
    pub poses: [PoseDetection; MAX_POSES],
}

impl Default for PoseMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            dropped: 0,
            model_family: 0,
            num_keypoints: COCO_KEYPOINTS as u8,
            kpt_dim: 3,
            _reserved: [0; 5],
            poses: [PoseDetection::default(); MAX_POSES],
        }
    }
}

impl PoseMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 2;

    /// Valid slice of poses.
    #[must_use]
    pub fn as_slice(&self) -> &[PoseDetection] {
        &self.poses[..(self.count as usize).min(MAX_POSES)]
    }

    /// `true` when [`Self::dropped`] is non-zero.
    #[must_use]
    pub fn is_truncated(&self) -> bool {
        self.dropped > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_empty_schema_v2() {
        let msg = PoseMsg::default();
        assert_eq!(msg.schema_version, 2);
        assert!(msg.as_slice().is_empty());
    }
}
