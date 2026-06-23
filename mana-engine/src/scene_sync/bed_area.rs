use super::config::{CalibrationConfig, DisplacementConfig};

// ── BedArea — monotonic bed‑region integrator ────────────────────

#[derive(Debug, Clone)]
pub(super) struct BedArea {
    /// Union of all bed observations — grows, never shrinks.
    pub(super) region: [f32; 4],
    /// Cached centroid of region, for reference.
    pub(super) centroid: [f32; 2],
    /// Total frames elapsed since calibration started.
    total_frames: u32,
    /// Consecutive frames with <5% area expansion.
    stability_frames: u32,
    /// Most‑recent area, for expansion tracking.
    last_area: f32,
    /// Consecutive frames with significant displacement detected.
    displacement_frames: u32,
    /// Snapshot of config thresholds.
    min_frames: u32,
    stability_required: u32,
    expansion_threshold: f32,
    displ_min_conf: f32,
    displ_area_ratio: f32,
    displ_sustained: u32,
}

impl BedArea {
    pub(super) fn new(calib: &CalibrationConfig, displ: &DisplacementConfig) -> Self {
        Self {
            region: [0.0; 4],
            centroid: [0.0; 2],
            total_frames: 0,
            stability_frames: 0,
            last_area: 0.0,
            displacement_frames: 0,
            min_frames: calib.min_frames,
            stability_required: calib.stability_frames,
            expansion_threshold: calib.expansion_threshold,
            displ_min_conf: displ.min_confidence,
            displ_area_ratio: displ.area_ratio,
            displ_sustained: displ.sustained_frames,
        }
    }

    pub(super) fn area(bbox: &[f32; 4]) -> f32 {
        let w = (bbox[2] - bbox[0]).max(0.0);
        let h = (bbox[3] - bbox[1]).max(0.0);
        w * h
    }

    pub(super) fn centroid_xy(bbox: &[f32; 4]) -> (f32, f32) {
        ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
    }

    fn union_bbox(a: &[f32; 4], b: &[f32; 4]) -> [f32; 4] {
        [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]
    }

    fn area_outside(bbox: &[f32; 4], reference: &[f32; 4]) -> f32 {
        let x1o = bbox[0].max(reference[0]);
        let y1o = bbox[1].max(reference[1]);
        let x2o = bbox[2].min(reference[2]);
        let y2o = bbox[3].min(reference[3]);
        let overlap_area = ((x2o - x1o).max(0.0)) * ((y2o - y1o).max(0.0));
        Self::area(bbox) - overlap_area
    }

    pub(super) fn is_ready(&self) -> bool {
        self.total_frames >= self.min_frames
            && self.stability_frames >= self.stability_required
    }

    pub(super) fn observe(&mut self, bbox: &[f32; 4], confidence: f32, occluded_by_person: bool) -> bool {
        self.total_frames += 1;

        if self.region[2] <= self.region[0] || self.region[3] <= self.region[1] {
            self.region = *bbox;
            self.last_area = Self::area(bbox);
            self.centroid = [
                (bbox[0] + bbox[2]) / 2.0,
                (bbox[1] + bbox[3]) / 2.0,
            ];
            self.displacement_frames = 0;
            return false;
        }

        if self.is_ready() {
            if occluded_by_person {
                self.displacement_frames = 0;
                return false;
            }

            let outside = Self::area_outside(bbox, &self.region);
            let ref_area = Self::area(&self.region);
            if outside / ref_area.max(1.0) > self.displ_area_ratio
                && confidence >= self.displ_min_conf
            {
                self.displacement_frames += 1;
            } else {
                self.displacement_frames = 0;
            }

            if self.displacement_frames >= self.displ_sustained {
                self.region = *bbox;
                self.last_area = Self::area(bbox);
                self.centroid = [
                    (bbox[0] + bbox[2]) / 2.0,
                    (bbox[1] + bbox[3]) / 2.0,
                ];
                self.total_frames = 1;
                self.stability_frames = 0;
                self.displacement_frames = 0;
                return true;
            }
            return false;
        }

        // ── CALIBRATING phase ──────────────────────────────────
        // Guard: a person lying on the bed distorts the detection bbox.
        // Skip region integration so the union only captures clean bed shape.
        if occluded_by_person {
            return false;
        }

        self.region = Self::union_bbox(&self.region, bbox);
        self.centroid = [
            (self.region[0] + self.region[2]) / 2.0,
            (self.region[1] + self.region[3]) / 2.0,
        ];
        let new_area = Self::area(&self.region);
        let expansion = if self.last_area > 0.0 {
            (new_area - self.last_area) / self.last_area
        } else {
            1.0
        };

        if expansion < self.expansion_threshold {
            self.stability_frames += 1;
        } else {
            self.stability_frames = 0;
        }
        self.last_area = new_area;

        false
    }

    /// Evidence of displacement is being accumulated.
    pub(super) fn is_displacing(&self) -> bool {
        self.displacement_frames > 0
    }

    /// Bed area is still growing (calibration ongoing).
    pub(super) fn is_expanding(&self) -> bool {
        self.stability_frames == 0 && self.total_frames > 0
    }

    /// Region was seeded at least once.
    pub(super) fn is_seeded(&self) -> bool {
        self.region[2] > self.region[0] && self.region[3] > self.region[1]
    }

    /// Hot‑reload thresholds without resetting calibration state.
    pub(super) fn set_config(&mut self, calib: &CalibrationConfig, displ: &DisplacementConfig) {
        self.min_frames = calib.min_frames;
        self.stability_required = calib.stability_frames;
        self.expansion_threshold = calib.expansion_threshold;
        self.displ_min_conf = displ.min_confidence;
        self.displ_area_ratio = displ.area_ratio;
        self.displ_sustained = displ.sustained_frames;
    }
}

/// Squared centroid distance between a bbox and a point — tie breaker
/// for deduplicating duplicate bed detections.
pub(super) fn bbox_dist_sq(bbox: &[f32; 4], x: f32, y: f32) -> f32 {
    let (cx, cy) = BedArea::centroid_xy(bbox);
    (cx - x) * (cx - x) + (cy - y) * (cy - y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::test_utils::{make_entity, test_config};

    // ── BedArea tests ──────────────────────────────────────

    #[test]
    fn bed_area_seeds_on_first_observation() {
        let cfg = test_config();
        let mut bed = BedArea::new(&cfg.calibration, &cfg.displacement);
        assert!(!bed.is_ready());

        let detected = [100.0, 200.0, 500.0, 600.0];
        bed.observe(&detected, 0.85, false);

        assert_eq!(bed.region, detected);
        assert_eq!(bed.total_frames, 1);
    }

    #[test]
    fn bed_area_grows_monotonically_during_calibration() {
        let cfg = test_config();
        let mut bed = BedArea::new(&cfg.calibration, &cfg.displacement);

        bed.observe(&[100.0, 200.0, 300.0, 400.0], 0.9, false);
        let first_area = BedArea::area(&bed.region);

        bed.observe(&[150.0, 180.0, 320.0, 420.0], 0.9, false);
        let second_area = BedArea::area(&bed.region);

        assert!(second_area >= first_area);
    }

    #[test]
    fn bed_area_becomes_ready_after_enough_stable_frames() {
        let cfg = test_config();
        let mut bed = BedArea::new(&cfg.calibration, &cfg.displacement);
        let bbox = [100.0, 200.0, 500.0, 600.0];

        for _ in 0..210 {
            bed.observe(&bbox, 0.9, false);
        }

        assert!(bed.is_ready());
    }

    #[test]
    fn displacement_while_occluded_is_suppressed() {
        let cfg = test_config();
        let mut bed = BedArea::new(&cfg.calibration, &cfg.displacement);
        let original = [100.0, 200.0, 500.0, 600.0];

        for _ in 0..210 {
            bed.observe(&original, 0.9, false);
        }
        assert!(bed.is_ready());

        let displaced = [400.0, 500.0, 800.0, 900.0];
        let recalib = bed.observe(&displaced, 0.8, true);
        assert!(!recalib, "displacement suppressed when occluded");
        assert_eq!(bed.displacement_frames, 0);
    }

    #[test]
    fn sustained_displacement_triggers_recalibration() {
        let cfg = test_config();
        let mut bed = BedArea::new(&cfg.calibration, &cfg.displacement);
        let original = [100.0, 200.0, 500.0, 600.0];

        for _ in 0..210 {
            bed.observe(&original, 0.9, false);
        }
        assert!(bed.is_ready());

        let displaced = [400.0, 500.0, 800.0, 900.0];
        for i in 0..30 {
            let recalib = bed.observe(&displaced, 0.8, false);
            if i < 29 {
                assert!(!recalib, "not enough sustained frames yet");
            } else {
                assert!(recalib, "recalibration triggered at frame 30");
            }
        }

        assert_eq!(bed.total_frames, 1);
        assert!(!bed.is_ready());
    }
}
