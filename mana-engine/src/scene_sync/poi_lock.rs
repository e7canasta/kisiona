use crate::tracker::SmoothedEntity;
use mana_signal::bbox_iou_xyxy;
use super::config::PoiConfig;
use super::posture::{PostureAnalyzer, PostureOutput};

// ── PoiLock — Person‑of‑Interest carrier lock ────────────────────

/// The POI decision — clinical output consumed by SceneSync and the bridge.
#[derive(Debug, Clone, Copy)]
pub(super) struct PoiDecision {
    pub(super) poi_track_id: Option<u64>,
    pub(super) person_count: u32,
    pub(super) bed_occluded: bool,
}

/// Debug / diagnostic substate flags — consumed by compute_diag() for the TUI.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PoiDiagnostics {
    pub(super) spatial_passed: bool,
    pub(super) horizontal_passed: bool,
}

/// Combined output of one `PoiLock::observe()` call.
#[derive(Debug, Clone, Copy)]
pub(super) struct PoiObserve {
    pub(super) decision: PoiDecision,
    pub(super) diag: PoiDiagnostics,
}

#[derive(Debug, Clone)]
pub(super) struct PoiLock {
    poi_track_id: Option<u64>,
    in_bed_frames: u32,
    out_of_bed_frames: u32,
    candidate_id: Option<u64>,
    iou_threshold: f32,
    aspect_ratio: f32,
    lock_in: u32,
    lock_out: u32,
    occlusion_iou: f32,
    use_spatial: bool,
    use_pose: bool,
    use_aspect_ratio: bool,
    /// How many of the enabled secondary criteria must pass (IoU always required).
    min_consensus: u32,
    /// Posture sub‑system — spatial, pose, horizontal checks.
    posture: PostureAnalyzer,
}

impl PoiLock {
    pub(super) fn new(cfg: &PoiConfig) -> Self {
        Self {
            poi_track_id: None,
            in_bed_frames: 0,
            out_of_bed_frames: 0,
            candidate_id: None,
            iou_threshold: cfg.iou_threshold,
            aspect_ratio: cfg.aspect_ratio_horizontal,
            lock_in: cfg.lock_in_frames,
            lock_out: cfg.lock_out_frames,
            occlusion_iou: cfg.person_occlusion_iou,
            use_spatial: cfg.use_spatial_alignment,
            use_pose: cfg.use_pose_orientation,
            use_aspect_ratio: cfg.aspect_ratio_horizontal > 0.0,
            min_consensus: cfg.min_consensus,
            posture: PostureAnalyzer::new(super::posture::posture_config_from_poi(cfg)),
        }
    }

    /// Consensus gate: IoU must pass, then `min_consensus` secondary
    /// criteria must also pass.  Posture results are pre‑computed
    /// (one `analyze()` call per entity in `observe()`).
    fn is_in_bed(
        &self,
        e: &SmoothedEntity,
        bed_bbox: &[f32; 4],
        posture: &PostureOutput,
    ) -> bool {
        let iou = bbox_iou_xyxy(&e.bbox, bed_bbox);
        if iou < self.iou_threshold {
            return false;
        }
        let pw = e.bbox[2] - e.bbox[0];
        let ph = e.bbox[3] - e.bbox[1];
        if pw <= 0.0 || ph <= 0.0 {
            return false;
        }

        let mut votes: u32 = 0;
        let mut enabled: u32 = 0;

        if self.use_spatial {
            enabled += 1;
            if posture.spatial {
                votes += 1;
            }
        }

        if self.use_pose {
            enabled += 1;
            if posture.horizontal {
                votes += 1;
            }
        }

        if self.use_aspect_ratio {
            enabled += 1;
            if pw / ph > self.aspect_ratio {
                votes += 1;
            }
        }

        if self.min_consensus == 0 || enabled == 0 {
            true
        } else {
            votes >= self.min_consensus.min(enabled)
        }
    }

    /// Single‑pass entity scan: counts persons, detects bed
    /// occlusion, evaluates posture, and checks for in‑bed presence.
    /// POI state machine (hysteresis) updates at the end.
    pub(super) fn observe(
        &mut self,
        entities: &[SmoothedEntity],
        bed_bbox: Option<&[f32; 4]>,
        person_class: u16,
    ) -> PoiObserve {
        // Pre‑compute scene cardinality so posture gate sees the
        // final person_count, not a per‑entity running counter.
        let person_count = entities
            .iter()
            .filter(|e| e.class_id == person_class)
            .count() as u32;

        let mut bed_occluded = false;
        let mut in_bed_id: Option<u64> = None;
        let mut poi_in_bed = false;
        let mut spatial_any = false;
        let mut horizontal_any = false;

        for e in entities.iter().filter(|e| e.class_id == person_class) {
            if let Some(bed) = bed_bbox {
                let iou = bbox_iou_xyxy(&e.bbox, bed);
                if iou > self.occlusion_iou {
                    bed_occluded = true;
                }
                let p = self.posture.analyze(e, bed, person_count);
                spatial_any = spatial_any || p.spatial;
                horizontal_any = horizontal_any || p.horizontal;
                if self.is_in_bed(e, bed, &p) {
                    in_bed_id = Some(e.track_id);
                    if self.poi_track_id == Some(e.track_id) {
                        poi_in_bed = true;
                    }
                }
            }
        }

        let poi = match (self.poi_track_id, in_bed_id) {
            (Some(poi), _) if poi_in_bed => {
                self.in_bed_frames += 1;
                self.out_of_bed_frames = 0;
                self.candidate_id = Some(poi);
                Some(poi)
            }
            (Some(poi), Some(_)) => {
                self.candidate_id = self.poi_track_id;
                Some(poi)
            }
            (Some(poi), None) => {
                self.out_of_bed_frames += 1;
                self.in_bed_frames = 0;
                if self.out_of_bed_frames >= self.lock_out {
                    self.poi_track_id = None;
                    self.candidate_id = None;
                    None
                } else {
                    self.candidate_id = Some(poi);
                    Some(poi)
                }
            }
            (None, Some(candidate)) => {
                if self.candidate_id == Some(candidate) {
                    self.in_bed_frames += 1;
                } else {
                    self.in_bed_frames = 1;
                    self.candidate_id = Some(candidate);
                }
                self.out_of_bed_frames = 0;
                if self.in_bed_frames >= self.lock_in {
                    self.poi_track_id = Some(candidate);
                    Some(candidate)
                } else {
                    None
                }
            }
            (None, None) => {
                self.in_bed_frames = 0;
                self.out_of_bed_frames = 0;
                self.candidate_id = None;
                None
            }
        };

        PoiObserve {
            decision: PoiDecision {
                poi_track_id: poi,
                person_count,
                bed_occluded,
            },
            diag: PoiDiagnostics {
                spatial_passed: spatial_any,
                horizontal_passed: horizontal_any,
            },
        }
    }

    /// Is a candidate accumulating lock‑in frames?
    pub(super) fn is_acquiring(&self) -> bool {
        self.candidate_id.is_some()
            && self.poi_track_id.is_none()
            && self.in_bed_frames < self.lock_in
    }

    /// Is the POI in the out‑of‑bed grace period?
    pub(super) fn is_losing(&self) -> bool {
        self.poi_track_id.is_some() && self.out_of_bed_frames > 0
    }

    pub(super) fn is_locked(&self) -> bool {
        self.poi_track_id.is_some()
    }

    /// Hot‑reload thresholds from config without resetting state.
    /// Lock state and counters are preserved.
    pub(super) fn set_config(&mut self, cfg: &PoiConfig) {
        self.iou_threshold = cfg.iou_threshold;
        self.aspect_ratio = cfg.aspect_ratio_horizontal;
        self.lock_in = cfg.lock_in_frames;
        self.lock_out = cfg.lock_out_frames;
        self.occlusion_iou = cfg.person_occlusion_iou;
        self.use_spatial = cfg.use_spatial_alignment;
        self.use_pose = cfg.use_pose_orientation;
        self.use_aspect_ratio = cfg.aspect_ratio_horizontal > 0.0;
        self.min_consensus = cfg.min_consensus;

        let enabled = self.use_spatial as u32
            + self.use_pose as u32
            + self.use_aspect_ratio as u32;
        if self.min_consensus > 0 && enabled == 0 {
            tracing::warn!(
                "poi_lock: min_consensus={} but no posture criteria enabled \
                 (use_spatial=false, use_pose=false, use_aspect_ratio=false). \
                 is_in_bed() will accept everyone — gate is silently bypassed.",
                self.min_consensus,
            );
        }

        self.posture.set_config(super::posture::posture_config_from_poi(cfg));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::test_utils::{make_entity, test_config};

    // ── PoiLock tests ─────────────────────────────────────

    #[test]
    fn poi_lock_requires_30_frames_to_engage() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person = make_entity(0, 42, [120.0, 220.0, 480.0, 580.0]);
        let entities = [bed, person];
        let bed_bbox = &bed.bbox;

        for _ in 0..29 {
            let obs = poi.observe(&entities, Some(bed_bbox), 0);
            assert!(obs.decision.poi_track_id.is_none(), "not locked before frame 30");
        }

        let obs = poi.observe(&entities, Some(bed_bbox), 0);
        assert_eq!(obs.decision.poi_track_id, Some(42));
    }

    #[test]
    fn poi_lock_persists_during_temp_absence() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person_in_bed = make_entity(0, 42, [120.0, 220.0, 480.0, 580.0]);
        let person_outside = make_entity(0, 55, [30.0, 30.0, 60.0, 80.0]);

        for _ in 0..30 {
            poi.observe(&[bed, person_in_bed], Some(&bed.bbox), 0);
        }
        assert_eq!(
            poi.observe(&[bed, person_in_bed], Some(&bed.bbox), 0).decision.poi_track_id,
            Some(42)
        );

        for _ in 0..10 {
            let obs = poi.observe(&[bed, person_outside], Some(&bed.bbox), 0);
            assert_eq!(obs.decision.poi_track_id, Some(42), "lock holds during out-of-bed grace");
        }
    }

    #[test]
    fn poi_lock_drops_after_sustained_absence() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person = make_entity(0, 42, [120.0, 220.0, 480.0, 580.0]);

        for _ in 0..30 {
            poi.observe(&[bed, person], Some(&bed.bbox), 0);
        }

        for i in 0..60 {
            let obs = poi.observe(&[bed], Some(&bed.bbox), 0);
            if i < 59 {
                assert_eq!(obs.decision.poi_track_id, Some(42));
            } else {
                assert!(obs.decision.poi_track_id.is_none(), "lock drops at frame 60");
            }
        }
    }

    #[test]
    fn poi_lock_counts_persons_and_detects_occlusion() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person_on_bed = make_entity(0, 99, [100.0, 200.0, 500.0, 600.0]);
        let person_beside = make_entity(0, 88, [10.0, 10.0, 30.0, 30.0]);

        let obs = poi.observe(&[bed, person_on_bed, person_beside], Some(&bed.bbox), 0);
        assert_eq!(obs.decision.person_count, 2);
        assert!(obs.decision.bed_occluded, "person overlapping bed → bed occluded");
    }

    #[test]
    fn poi_lock_rejects_person_not_in_bed() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person_away = make_entity(0, 42, [10.0, 10.0, 30.0, 30.0]);

        for _ in 0..100 {
            let obs = poi.observe(&[bed, person_away], Some(&bed.bbox), 0);
            assert!(obs.decision.poi_track_id.is_none());
        }
    }

    // ── Consensus & criteria tests ────────────────────────────

    #[test]
    fn person_on_bed_locks_poi_with_spatial_consensus() {
        let mut cfg = test_config();
        cfg.poi.iou_threshold = 0.10;
        cfg.poi.lock_in_frames = 3;
        cfg.poi.min_consensus = 1;
        cfg.poi.use_spatial_alignment = true;
        cfg.poi.use_pose_orientation = false;
        cfg.poi.aspect_ratio_horizontal = 0.0;
        let mut poi = PoiLock::new(&cfg.poi);

        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person = make_entity(0, 42, [150.0, 220.0, 450.0, 590.0]);

        for _ in 0..3 {
            poi.observe(&[bed, person], Some(&bed.bbox), 0);
        }
        let obs = poi.observe(&[bed, person], Some(&bed.bbox), 0);
        assert_eq!(obs.decision.poi_track_id, Some(42),
            "person on bed with spatial check → POI locked");
    }

    #[test]
    fn person_standing_at_foot_does_not_lock_poi_despite_iou() {
        let mut cfg = test_config();
        cfg.poi.iou_threshold = 0.10;
        cfg.poi.lock_in_frames = 3;
        cfg.poi.min_consensus = 1;
        cfg.poi.use_spatial_alignment = true;
        cfg.poi.use_pose_orientation = false;
        cfg.poi.aspect_ratio_horizontal = 0.0;
        let mut poi = PoiLock::new(&cfg.poi);

        let bed = make_entity(1, 10, [100.0, 100.0, 500.0, 400.0]);
        let person = make_entity(0, 99, [200.0, 500.0, 300.0, 700.0]);

        for _ in 0..30 {
            let obs = poi.observe(&[bed, person], Some(&bed.bbox), 0);
            assert!(obs.decision.poi_track_id.is_none(),
                "standing person ≠ POI — spatial check fails");
        }
    }

    #[test]
    fn horizontal_posture_distinguishes_lying_from_sitting() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi); // aspect_ratio = 0.8

        // Wide bbox (w=200, h=100, ratio=2.0) → horizontal, passes.
        let person_lying = make_entity(0, 1, [100.0, 200.0, 300.0, 300.0]);
        let bed_bbox = [100.0, 200.0, 500.0, 600.0];
        let p = poi.posture.analyze(&person_lying, &bed_bbox, 1);
        assert!(p.horizontal, "wide bbox = lying down");

        // Tall bbox (w=50, h=200, ratio=0.25) → vertical, fails.
        let person_sitting = make_entity(0, 2, [100.0, 100.0, 150.0, 300.0]);
        let p = poi.posture.analyze(&person_sitting, &bed_bbox, 1);
        assert!(!p.horizontal, "tall bbox = sitting/standing");
    }

    #[test]
    fn posture_suppressed_in_multi_person_scene() {
        let mut cfg = test_config();
        cfg.poi.use_spatial_alignment = true;
        cfg.poi.use_pose_orientation = true;
        cfg.poi.suppress_on_multi_person = true;
        let mut poi = PoiLock::new(&cfg.poi);

        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person1 = make_entity(0, 42, [150.0, 220.0, 450.0, 590.0]);
        let person2 = make_entity(0, 99, [200.0, 100.0, 300.0, 300.0]);

        let obs = poi.observe(&[bed, person1, person2], Some(&bed.bbox), 0);
        assert!(!obs.diag.spatial_passed, "spatial suppressed in multi-person");
        assert!(!obs.diag.horizontal_passed, "horizontal suppressed in multi-person");
        assert_eq!(obs.decision.person_count, 2);
    }

    #[test]
    fn poi_survives_when_another_person_also_passes_in_bed() {
        let cfg = test_config();
        let mut poi = PoiLock::new(&cfg.poi);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let resident = make_entity(0, 42, [150.0, 220.0, 450.0, 590.0]);
        let visitor = make_entity(0, 99, [100.0, 200.0, 500.0, 600.0]);

        // Acquire lock on resident
        for _ in 0..31 {
            poi.observe(&[bed, resident], Some(&bed.bbox), 0);
        }
        assert!(poi.poi_track_id == Some(42));

        // Both persons in bed, resident after visitor in iteration
        // Resident should stay locked — poi_in_bed catches it independently
        for _ in 0..15 {
            let obs = poi.observe(&[bed, visitor, resident], Some(&bed.bbox), 0);
            assert_eq!(obs.decision.poi_track_id, Some(42),
                "POI survives when another person also overlaps bed");
        }
    }
}
