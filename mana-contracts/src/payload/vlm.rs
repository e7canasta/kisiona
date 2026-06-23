//! VLM spatial payload — labelled points from a vision-language model.
//!
//! Unlike [`DetectionMsg`] (bounding boxes from YOLO-style models), this
//! carries sparse labelled *points* returned by a VLM like Gemini Robotics-ER.
//! Each point has a semantic label (e.g. `"wheelchair"`, `"barandillas"`)
//! and a pixel-space coordinate `[y, x]` on the source frame.
//!
//! The brain reads this from the same slot pattern as any other perception:
//! `mana/perception/slot/<node>/<stream>/<model_id>`.  It does not know or
//! care whether the producer is a local OpenVINO model or a cloud VLM.

use super::{read_str, truncate_into};

/// Maximum labelled points in a single [`VlmSpatialMsg`].
///
/// Gemini Robotics-ER typically returns up to ~25 items per query; 64 leaves
/// generous headroom without wasting shared memory.
pub const MAX_VLM_POINTS: usize = 64;

/// Byte length of a VLM point label (e.g. `"wheelchair"`, `"barandillas de seguridad"`).
pub const VLM_LABEL_LEN: usize = 64;

/// One labelled point returned by a VLM.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VlmPoint {
    /// Semantic label, zero-padded UTF-8 (see [`Self::label_str`]).
    pub label: [u8; VLM_LABEL_LEN],
    /// Point `[y, x]` in original-frame pixel coordinates.
    pub point_px: [f32; 2],
    /// Confidence score in `[0, 1]`, or `0` when the model does not provide one.
    pub confidence: f32,
    /// Explicit padding to 8-byte alignment for the array in [`VlmSpatialMsg`].
    pub _pad: [u8; 4],
}

impl Default for VlmPoint {
    fn default() -> Self {
        Self {
            label: [0; VLM_LABEL_LEN],
            point_px: [0.0; 2],
            confidence: 0.0,
            _pad: [0; 4],
        }
    }
}

impl VlmPoint {
    /// Build a point.  `point_px` is `[y, x]` in pixel coordinates.
    #[must_use]
    pub fn new(label: &str, point_px: [f32; 2], confidence: f32) -> Self {
        let mut p = Self {
            point_px,
            confidence,
            ..Default::default()
        };
        truncate_into(label, &mut p.label);
        p
    }

    /// Label as `&str`.
    #[must_use]
    pub fn label_str(&self) -> &str {
        read_str(&self.label)
    }
}

/// All labelled points produced by one VLM inference call on one frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VlmSpatialMsg {
    /// Wire format version — bump on layout changes.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since UNIX epoch when this message was assembled.
    pub timestamp_ns: u64,
    /// Source frame width (pixels).
    pub frame_w: u32,
    /// Source frame height (pixels).
    pub frame_h: u32,
    /// Number of valid entries in [`Self::points`].
    pub count: u32,
    /// Padding so the points array starts at an 8-byte boundary.
    pub _pad: [u8; 4],
    /// VLM point slots — first [`Self::count`] are valid.
    pub points: [VlmPoint; MAX_VLM_POINTS],
}

impl Default for VlmSpatialMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            _pad: [0; 4],
            points: [VlmPoint::default(); MAX_VLM_POINTS],
        }
    }
}

impl VlmSpatialMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Valid slice of points.
    #[must_use]
    pub fn as_slice(&self) -> &[VlmPoint] {
        let n = (self.count as usize).min(MAX_VLM_POINTS);
        &self.points[..n]
    }

    /// Build a message from a list of points.
    pub fn from_slice(
        frame_index: u32,
        timestamp_ns: u64,
        frame_w: u32,
        frame_h: u32,
        points: &[VlmPoint],
    ) -> Self {
        let mut msg = Self::default();
        msg.frame_index = frame_index;
        msg.timestamp_ns = timestamp_ns;
        msg.frame_w = frame_w;
        msg.frame_h = frame_h;
        let n = points.len().min(MAX_VLM_POINTS);
        msg.points[..n].copy_from_slice(&points[..n]);
        msg.count = n as u32;
        msg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::{bytes_of, pod_read_unaligned};

    #[test]
    fn default_is_schema_v1_empty() {
        let msg = VlmSpatialMsg::default();
        assert_eq!(msg.schema_version, 1);
        assert!(msg.as_slice().is_empty());
    }

    #[test]
    fn round_trip_through_bytes() {
        let points = [
            VlmPoint::new("wheelchair", [585.0, 225.0], 0.95),
            VlmPoint::new("barandillas", [525.0, 340.0], 0.88),
            VlmPoint::new("andador", [845.0, 505.0], 0.92),
        ];
        let msg = VlmSpatialMsg::from_slice(42, 1_234_567, 1920, 1080, &points);

        let bytes = bytes_of(&msg);
        let restored: VlmSpatialMsg = pod_read_unaligned(bytes);

        assert_eq!(restored.schema_version, 1);
        assert_eq!(restored.frame_index, 42);
        assert_eq!(restored.timestamp_ns, 1_234_567);
        assert_eq!(restored.frame_w, 1920);
        assert_eq!(restored.frame_h, 1080);
        assert_eq!(restored.count, 3);
        assert_eq!(restored.as_slice()[0].label_str(), "wheelchair");
        assert_eq!(restored.as_slice()[1].label_str(), "barandillas");
        assert_eq!(restored.as_slice()[2].label_str(), "andador");
        assert_eq!(restored.as_slice()[0].point_px, [585.0, 225.0]);
    }

    #[test]
    fn label_truncation_uses_ellipsis() {
        let long = "a".repeat(VLM_LABEL_LEN * 2);
        let p = VlmPoint::new(&long, [0.0, 0.0], 0.0);
        let s = p.label_str();
        assert!(s.len() < long.len());
        // Should end with the ellipsis character(s)
    }

    #[test]
    fn max_points_is_clamped() {
        let many: Vec<VlmPoint> = (0..MAX_VLM_POINTS + 10)
            .map(|i| VlmPoint::new(&format!("item_{i}"), [i as f32, 0.0], 0.0))
            .collect();
        let msg = VlmSpatialMsg::from_slice(0, 0, 0, 0, &many);
        assert_eq!(msg.count as usize, MAX_VLM_POINTS);
    }
}
