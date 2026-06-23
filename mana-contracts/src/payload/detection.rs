//! Detection payload — post-NMS bounding boxes for one frame.

/// Maximum detections carried in a single [`DetectionMsg`].
///
/// 256 covers typical YOLO `max_det` defaults (300 is the high end, we
/// truncate above that with a warning event).
pub const MAX_DETECTIONS: usize = 256;

/// Why a [`Detection`] or [`DetectionMsg`] failed validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DetectionError {
    /// Confidence outside the documented `[0, 1]` range.
    ConfidenceOutOfRange { value: f32, index: usize },
    /// Bounding box has non-finite coordinates.
    BboxNonFinite { index: usize },
    /// Bounding box is degenerate (x2 <= x1 or y2 <= y1).
    BboxDegenerate { index: usize },
    /// `count` exceeds `MAX_DETECTIONS`.
    CountExceedsCapacity { count: u32, max: usize },
}

impl core::fmt::Display for DetectionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ConfidenceOutOfRange { value, index } => {
                write!(f, "detection[{index}] confidence {value} is outside [0, 1]")
            }
            Self::BboxNonFinite { index } => {
                write!(f, "detection[{index}] has non-finite bbox coordinates")
            }
            Self::BboxDegenerate { index } => {
                write!(f, "detection[{index}] has degenerate bbox (x2 <= x1 or y2 <= y1)")
            }
            Self::CountExceedsCapacity { count, max } => {
                write!(f, "count {count} exceeds MAX_DETECTIONS {max}")
            }
        }
    }
}

/// One detection in image-space coordinates (post-NMS, mapped back from
/// inference space via the engine's `Transform`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Detection {
    /// Class index.
    pub class_id: u16,
    /// Padding for natural alignment of the f32 fields below.
    pub _pad: [u8; 2],
    /// Confidence score in `[0, 1]`.
    pub confidence: f32,
    /// xyxy bbox in image coords.
    pub bbox: [f32; 4],
}

impl Detection {
    /// Validate the detection invariants.
    ///
    /// Returns `Ok(())` if the detection is well-formed (confidence in `[0, 1]`,
    /// finite bbox, x2 > x1, y2 > y1).
    pub fn validate(&self, index: usize) -> Result<(), DetectionError> {
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(DetectionError::ConfidenceOutOfRange {
                value: self.confidence,
                index,
            });
        }
        if self.bbox.iter().any(|v| !v.is_finite()) {
            return Err(DetectionError::BboxNonFinite { index });
        }
        if self.bbox[2] <= self.bbox[0] || self.bbox[3] <= self.bbox[1] {
            return Err(DetectionError::BboxDegenerate { index });
        }
        Ok(())
    }

    /// Clamp confidence to `[0, 1]` in place.  Returns `true` if clamping
    /// was necessary (the value was out of range or non-finite).
    pub fn clamp_confidence(&mut self) -> bool {
        if self.confidence.is_finite() && (0.0..=1.0).contains(&self.confidence) {
            return false;
        }
        self.confidence = if self.confidence.is_finite() {
            self.confidence.clamp(0.0, 1.0)
        } else {
            0.0
        };
        true
    }
}

/// All detections produced by one frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DetectionMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since unix epoch when this frame was assembled.
    pub timestamp_ns: u64,
    /// Original frame width.
    pub frame_w: u32,
    /// Original frame height.
    pub frame_h: u32,
    /// Number of valid detections in [`Self::detections`].
    pub count: u32,
    /// Detections dropped because the frame exceeded [`MAX_DETECTIONS`].
    ///
    /// `0` means the frame fit entirely; a non-zero value means a consumer
    /// (local or via the Zenoh bridge) is seeing a partial view.  Occupies
    /// the slot formerly reserved as alignment padding, so the wire layout
    /// and iceoryx2 type identity are unchanged.
    pub dropped: u32,
    /// Detection slots — first [`Self::count`] are valid.
    pub detections: [Detection; MAX_DETECTIONS],
    /// Origin flags — provenance bitmask of this message.
    ///
    /// - `0x01` → produced by a local mana-vision pipeline.
    /// - `0x02` → relayed by `mana-bus-zenoh` ingress (cross-host).
    ///
    /// Consumers can use this to distinguish local vs imported data without
    /// inspecting topic names.  Field added in schema v2.
    pub origin_flags: u64,
}

/// Origin flag constants for [`DetectionMsg::origin_flags`].
///
/// These are plain `u64` constants to keep the `Pod` derive and zero-copy
/// SHM compatibility — this crate intentionally avoids non-`core` dependencies.
/// Use `|` to combine: `ORIGIN_LOCAL | ORIGIN_BRIDGED` means both local and
/// bridged paths contributed.
pub mod origin {
    use super::DetectionMsg;

    /// Produced by a local mana-vision pipeline.
    pub const LOCAL: u64 = 0x01;
    /// Relay of a [`DetectionMsg`] via `mana-bus-zenoh` ingress (cross-host).
    pub const BRIDGED: u64 = 0x02;
    /// Replayed from a recording (mana-recorder).
    pub const REPLAY: u64 = 0x04;

    /// Convenience: all bits set in production data-plane messages.
    pub fn is_local(flags: u64) -> bool {
        flags & LOCAL != 0
    }

    /// Convenience: the message arrived via a cross-host bridge.
    pub fn is_bridged(flags: u64) -> bool {
        flags & BRIDGED != 0
    }
}

impl Default for DetectionMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            dropped: 0,
            detections: [Detection::default(); MAX_DETECTIONS],
            origin_flags: 0,
        }
    }
}

impl DetectionMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 2;

    /// Valid slice of detections (`&self.detections[..self.count]`).
    pub fn as_slice(&self) -> &[Detection] {
        let n = (self.count as usize).min(MAX_DETECTIONS);
        &self.detections[..n]
    }

    /// `true` when [`Self::dropped`] is non-zero — the frame carried more
    /// detections than the wire payload could hold.
    #[must_use]
    pub fn is_truncated(&self) -> bool {
        self.dropped > 0
    }

    /// Validate all active detections (up to `count`).
    ///
    /// Returns the first error found, or `Ok(())` on full validity.
    /// A count of zero is always valid.
    pub fn validate_detections(&self) -> Result<(), DetectionError> {
        let n = self.count as usize;
        if n > MAX_DETECTIONS {
            return Err(DetectionError::CountExceedsCapacity {
                count: self.count,
                max: MAX_DETECTIONS,
            });
        }
        for i in 0..n {
            self.detections[i].validate(i)?;
        }
        Ok(())
    }

    /// Clamp all active detections' confidence to `[0, 1]`.  Returns the
    /// number of detections that were clamped.
    pub fn clamp_confidence(&mut self) -> u32 {
        let mut clamped = 0u32;
        let n = (self.count as usize).min(MAX_DETECTIONS);
        for i in 0..n {
            if self.detections[i].clamp_confidence() {
                clamped += 1;
            }
        }
        clamped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_survives_byte_round_trip() {
        let mut msg = DetectionMsg {
            count: MAX_DETECTIONS as u32,
            dropped: 9,
            ..Default::default()
        };
        msg.detections[0].confidence = 0.5;

        let bytes = bytemuck::bytes_of(&msg);
        let restored: DetectionMsg = bytemuck::pod_read_unaligned(bytes);

        assert!(restored.is_truncated());
        assert_eq!(restored.dropped, 9);
        assert_eq!(restored.count as usize, MAX_DETECTIONS);
        assert_eq!(restored.detections[0].confidence, 0.5);
    }

    #[test]
    fn origin_flags_roundtrip() {
        let mut msg = DetectionMsg {
            count: 1,
            origin_flags: origin::LOCAL | origin::BRIDGED,
            ..Default::default()
        };
        msg.detections[0].confidence = 0.8;

        let bytes = bytemuck::bytes_of(&msg);
        let restored: DetectionMsg = bytemuck::pod_read_unaligned(bytes);

        assert!(origin::is_local(restored.origin_flags));
        assert!(origin::is_bridged(restored.origin_flags));
        assert_eq!(restored.origin_flags, origin::LOCAL | origin::BRIDGED);
        assert_eq!(restored.detections[0].confidence, 0.8);
    }

    #[test]
    fn schema_v2_rejects_v1_size() {
        // v1 had 24 fewer bytes (no origin_flags: u64).
        // Actually, v2 added 8 bytes (u64 origin_flags).
        // `check_schema` on a v1-sized buffer must reject it.
        use crate::payload::check_schema;
        let v1_size = core::mem::size_of::<DetectionMsg>() - 8;
        let short = vec![0u8; v1_size];
        assert!(check_schema::<DetectionMsg>(&short).is_err());
    }

    #[test]
    fn validate_accepts_valid_detection() {
        let d = Detection {
            class_id: 5,
            confidence: 0.75,
            bbox: [10.0, 20.0, 100.0, 200.0],
            ..Default::default()
        };
        assert!(d.validate(0).is_ok());
    }

    #[test]
    fn validate_rejects_confidence_out_of_range() {
        for bad in [f32::NAN, f32::INFINITY, -0.1, 1.1, 79.0] {
            let d = Detection {
                confidence: bad,
                bbox: [10.0, 20.0, 100.0, 200.0],
                ..Default::default()
            };
            let err = d.validate(3).unwrap_err();
            match err {
                DetectionError::ConfidenceOutOfRange { value, index: 3 } => {
                    if value.is_nan() {
                        assert!(bad.is_nan(), "unexpected NaN value for conf={bad}");
                    } else {
                        assert_eq!(value, bad, "unexpected value for conf={bad}");
                    }
                }
                other => panic!("unexpected error for conf={bad}: {other:?}"),
            }
        }
    }

    #[test]
    fn validate_rejects_bbox_non_finite() {
        let d = Detection {
            confidence: 0.5,
            bbox: [10.0, f32::NAN, 100.0, 200.0],
            ..Default::default()
        };
        assert!(matches!(
            d.validate(0).unwrap_err(),
            DetectionError::BboxNonFinite { index: 0 }
        ));
    }

    #[test]
    fn validate_rejects_bbox_degenerate() {
        for bad in [[10.0, 20.0, 10.0, 200.0], [10.0, 20.0, 5.0, 200.0], [10.0, 20.0, 100.0, 20.0]] {
            let d = Detection {
                confidence: 0.5,
                bbox: bad,
                ..Default::default()
            };
            assert!(matches!(
                d.validate(1).unwrap_err(),
                DetectionError::BboxDegenerate { index: 1 }
            ));
        }
    }

    #[test]
    fn clamp_confidence_normalizes_out_of_range() {
        for (raw, expected) in [
            (0.5, 0.5),
            (79.0, 1.0),
            (-0.1, 0.0),
            (1.5, 1.0),
            (f32::NAN, 0.0),
            (f32::INFINITY, 1.0),
        ] {
            let mut d = Detection {
                confidence: raw,
                ..Default::default()
            };
            let was_clamped = d.clamp_confidence();
            if (raw - expected).abs() < 1e-6 {
                assert!(!was_clamped, "conf={raw} should not clamp");
            } else {
                assert!(was_clamped, "conf={raw} should clamp");
            }
            assert!(
                (0.0..=1.0).contains(&d.confidence),
                "clamped conf={} still outside [0,1]", d.confidence
            );
        }
    }

    #[test]
    fn message_validate_detections_stops_at_first_error() {
        let mut msg = DetectionMsg { count: 3, ..Default::default() };
        msg.detections[0].confidence = 0.5;
        msg.detections[0].bbox = [10.0, 20.0, 100.0, 200.0];
        msg.detections[1].confidence = 1.5; // bad
        msg.detections[2].confidence = 0.3;
        let err = msg.validate_detections().unwrap_err();
        assert_eq!(err, DetectionError::ConfidenceOutOfRange { value: 1.5, index: 1 });
    }

    #[test]
    fn message_clamp_confidence_returns_count() {
        let mut msg = DetectionMsg { count: 3, ..Default::default() };
        msg.detections[0].confidence = 0.5;    // ok
        msg.detections[1].confidence = 79.0;   // bad
        msg.detections[2].confidence = -0.1;   // bad
        let n = msg.clamp_confidence();
        assert_eq!(n, 2);
        assert_eq!(msg.detections[0].confidence, 0.5);
        assert_eq!(msg.detections[1].confidence, 1.0);
        assert_eq!(msg.detections[2].confidence, 0.0);
    }
}
