//! Segmentation payload - contour polygons for one frame.

use super::{read_str, truncate_into};

/// Maximum segmentation instances carried in a single [`SegmentMsg`].
pub const MAX_SEGMENTS: usize = 128;

/// Maximum polygon vertices carried for one [`Segment`].
pub const MAX_SEGMENT_POINTS: usize = 128;

/// Fixed byte length of a segment class label.
pub const SEGMENT_CLASS_NAME_LEN: usize = 32;

/// One point in original-frame pixel coordinates.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SegmentPoint {
    /// X coordinate in original-frame pixels.
    pub x: f32,
    /// Y coordinate in original-frame pixels.
    pub y: f32,
}

/// One segmentation polygon and its metadata.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Segment {
    /// Class index.
    pub class_id: u16,
    /// Padding for natural alignment of following `f32` fields.
    pub _pad0: [u8; 2],
    /// Human-readable class label, zero-padded and UTF-8 truncated.
    pub class_name: [u8; SEGMENT_CLASS_NAME_LEN],
    /// Detection confidence in `[0, 1]`.
    pub confidence: f32,
    /// Bounding box `[x1, y1, x2, y2]` in original-frame pixels.
    pub bbox: [f32; 4],
    /// Number of valid points in [`Self::points`].
    pub point_count: u32,
    /// Polygon vertices; the first [`Self::point_count`] are valid.
    pub points: [SegmentPoint; MAX_SEGMENT_POINTS],
}

impl Default for Segment {
    fn default() -> Self {
        Self {
            class_id: 0,
            _pad0: [0; 2],
            class_name: [0; SEGMENT_CLASS_NAME_LEN],
            confidence: 0.0,
            bbox: [0.0; 4],
            point_count: 0,
            points: [SegmentPoint::default(); MAX_SEGMENT_POINTS],
        }
    }
}

impl Segment {
    /// Valid slice of polygon points.
    #[must_use]
    pub fn points(&self) -> &[SegmentPoint] {
        &self.points[..(self.point_count as usize).min(MAX_SEGMENT_POINTS)]
    }

    /// Read the fixed-size class label as UTF-8.
    #[must_use]
    pub fn class_name_str(&self) -> &str {
        read_str(&self.class_name)
    }
}

/// All segmentation polygons produced for one frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SegmentMsg {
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
    /// Number of valid entries in [`Self::segments`].
    pub count: u32,
    /// Whole segments dropped because the frame exceeded [`MAX_SEGMENTS`].
    ///
    /// `0` means every segment fit.  Per-segment point truncation (above
    /// [`MAX_SEGMENT_POINTS`]) is not reflected here.  Reuses the slot
    /// formerly reserved as alignment padding, so the wire layout and
    /// iceoryx2 type identity are unchanged.
    pub dropped: u32,
    /// Segment slots; the first [`Self::count`] are valid.
    pub segments: [Segment; MAX_SEGMENTS],
}

impl Default for SegmentMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            dropped: 0,
            segments: [Segment::default(); MAX_SEGMENTS],
        }
    }
}

impl SegmentMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Valid slice of segments.
    #[must_use]
    pub fn as_slice(&self) -> &[Segment] {
        &self.segments[..(self.count as usize).min(MAX_SEGMENTS)]
    }

    /// `true` when [`Self::dropped`] is non-zero — whole segments were
    /// dropped to fit the wire payload.
    #[must_use]
    pub fn is_truncated(&self) -> bool {
        self.dropped > 0
    }

    /// Append one segment, truncating points to [`MAX_SEGMENT_POINTS`].
    ///
    /// Returns `false` if the message already contains [`MAX_SEGMENTS`]
    /// entries and the segment could not be appended.
    pub fn push_segment(
        &mut self,
        class_id: u16,
        class_name: &str,
        confidence: f32,
        bbox: [f32; 4],
        points: &[(f32, f32)],
    ) -> bool {
        let index = self.count as usize;
        if index >= MAX_SEGMENTS {
            return false;
        }

        let mut segment = Segment {
            class_id,
            _pad0: [0; 2],
            class_name: [0; SEGMENT_CLASS_NAME_LEN],
            confidence,
            bbox,
            point_count: points.len().min(MAX_SEGMENT_POINTS) as u32,
            points: [SegmentPoint::default(); MAX_SEGMENT_POINTS],
        };
        truncate_into(class_name, &mut segment.class_name);
        for (dst, &(x, y)) in segment.points.iter_mut().zip(points.iter()) {
            *dst = SegmentPoint { x, y };
        }

        self.segments[index] = segment;
        self.count += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_empty_schema_v1() {
        let msg = SegmentMsg::default();
        assert_eq!(msg.schema_version, 1);
        assert!(msg.as_slice().is_empty());
    }

    #[test]
    fn slices_clamp_to_valid_caps() {
        let msg = SegmentMsg {
            count: (MAX_SEGMENTS + 10) as u32,
            ..Default::default()
        };
        assert_eq!(msg.as_slice().len(), MAX_SEGMENTS);

        let segment = Segment {
            point_count: (MAX_SEGMENT_POINTS + 10) as u32,
            ..Default::default()
        };
        assert_eq!(segment.points().len(), MAX_SEGMENT_POINTS);
    }

    #[test]
    fn push_truncates_segments_and_points() {
        let points = (0..MAX_SEGMENT_POINTS + 5)
            .map(|i| (i as f32, (i * 2) as f32))
            .collect::<Vec<_>>();
        let mut msg = SegmentMsg::default();

        for i in 0..MAX_SEGMENTS {
            assert!(msg.push_segment(i as u16, "person", 0.9, [1.0, 2.0, 3.0, 4.0], &points));
        }
        assert!(!msg.push_segment(999, "overflow", 0.1, [0.0; 4], &points));

        assert_eq!(msg.as_slice().len(), MAX_SEGMENTS);
        let first = &msg.as_slice()[0];
        assert_eq!(first.class_name_str(), "person");
        assert_eq!(first.points().len(), MAX_SEGMENT_POINTS);
        assert_eq!(
            first.points()[MAX_SEGMENT_POINTS - 1].x,
            (MAX_SEGMENT_POINTS - 1) as f32
        );
    }
}
