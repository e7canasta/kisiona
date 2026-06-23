//! Scene‑signal integrity layer — validates domain invariants
//! and identifies the Person of Interest (POI) before the signal
//! reaches the brain.
//!
//! This is **signal conditioning**, not clinical interpretation.
//! Like a PLL that maintains carrier lock or a CRC that validates
//! frame sync, this layer checks that the scene structure is
//! physically plausible before handing clean data to the consumer.
//!
//! # Responsibilities
//!
//! 1. **Bed cardinality lock** — exactly one bed.  0 = occluded,
//!    2 = noise.  The bed area is a monotonic integrator (never
//!    shrinks), frozen after calibration.
//! 2. **POI carrier lock** — once a person is in the bed for
//!    N frames, they are the Person of Interest.  Lock persists
//!    through temporary occlusion or multi‑person scenes.
//! 3. **Scene bandwidth management** — in multi‑person scenes,
//!    non‑POI persons are published with suppressed detail
//!    (bbox only).  The POI and furniture are always full.
//!
//! # Configuration
//!
//! All thresholds are deployment‑specific (camera angle, room
//! geometry, frame rate) and configurable via `[scene_sync]` in
//! the pipeline TOML.  Every field has a sensible default — see
//! [`SceneSyncConfig`].
//!
//! # Device lifecycle
//!
//! ```text
//! CALIBRATING  →  READY  →  CALIBRATING (re‑lock after camera move)
//! ```
//!
//! The device reports `vision_state` so the brain knows whether
//! the signal is trustworthy.
//!
//! # Performance
//!
//! Single‑pass entity scan.  `PoiLock::observe()` counts persons,
//! detects bed occlusion, and updates the POI state machine in one
//! iteration — no redundant `.filter(...)` calls elsewhere.

mod config;
mod bed_area;
mod poi_lock;
mod posture;
#[cfg(test)]
mod test_utils;

use crate::tracker::SmoothedEntity;
use bed_area::{BedArea, bbox_dist_sq};
use poi_lock::{PoiLock, PoiObserve};

pub use config::{
    SceneSyncConfig,
    CalibrationConfig,
    DisplacementConfig,
    PoiConfig,
    DeviceReadiness,
    RoomOccupancy,
};

// ── SceneSync — aggregator ───────────────────────────────────────

/// Per‑stream state for scene‑signal integrity.
#[derive(Debug, Clone)]
pub(crate) struct SceneSync {
    bed: BedArea,
    poi: PoiLock,
    vision_state: DeviceReadiness,
    person_class: u16,
    bed_class: u16,
}

/// Output of one `observe()` call — consumed by the bridge.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SceneSyncOutput {
    pub vision_state: u8,
    pub scene_mode: u8,
    pub poi_track_id: Option<u64>,
    pub person_count: u32,
    /// `true` when >1 person confirmed — non‑POI detail suppressed.
    pub is_idle: bool,
    /// HSM diagnostic flags — instant panel for the field technician.
    /// See [`diag`](mana_bus::payload::diag) for bit constants.
    pub diag_flags: u16,
    /// Published once when calibration completes (VisionState → Ready).
    /// The frozen bed region that the POI checks use thereafter.
    /// `None` during calibration or if the bed was never seeded.
    pub bed_calibrated_region: Option<[f32; 4]>,
}

impl SceneSync {
    pub fn new(cfg: &SceneSyncConfig) -> Self {
        Self {
            bed: BedArea::new(&cfg.calibration, &cfg.displacement),
            poi: PoiLock::new(&cfg.poi),
            vision_state: DeviceReadiness::Calibrating,
            person_class: cfg.person_class,
            bed_class: cfg.bed_class,
        }
    }

    /// Hot‑reload thresholds without resetting HSM state.
    /// Lock, calibration, and counters are preserved.
    pub fn set_config(&mut self, cfg: &SceneSyncConfig) {
        self.bed.set_config(&cfg.calibration, &cfg.displacement);
        self.poi.set_config(&cfg.poi);
        self.person_class = cfg.person_class;
        self.bed_class = cfg.bed_class;
    }

    /// Process one frame of smoothed entities.
    pub fn observe(&mut self, entities: &[SmoothedEntity]) -> SceneSyncOutput {
        // Bed cardinality: exactly one bed.  If the model produces
        // duplicate (noise) bed detections, pick the most plausible one:
        //   - calibrating → largest area (noisy detections are usually smaller)
        //   - ready → closest to the calibrated region's centroid
        let bed_candidates: Vec<&SmoothedEntity> = entities
            .iter()
            .filter(|e| e.class_id == self.bed_class)
            .collect();
        let bed_entity = if bed_candidates.is_empty() {
            None
        } else if bed_candidates.len() == 1 {
            Some(bed_candidates[0])
        } else if self.bed.is_seeded() {
            let cx = self.bed.centroid[0];
            let cy = self.bed.centroid[1];
            bed_candidates
                .into_iter()
                .min_by(|a, b| {
                    let da = bbox_dist_sq(&a.bbox, cx, cy);
                    let db = bbox_dist_sq(&b.bbox, cx, cy);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
        } else {
            bed_candidates
                .into_iter()
                .max_by(|a, b| {
                    let aa = BedArea::area(&a.bbox);
                    let ab = BedArea::area(&b.bbox);
                    aa.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
                })
        };
        let bed_bbox = bed_entity.map(|b| &b.bbox);

        // Once calibrated, use the frozen region for POI checks —
        // not the per-frame detection bbox (which may flicker).
        // The calibrated region is the canonical bed area.
        let poi_bed_bbox = if self.vision_state == DeviceReadiness::Ready && self.bed.is_seeded() {
            Some(&self.bed.region)
        } else {
            bed_bbox
        };

        let poi_obs = self.poi.observe(entities, poi_bed_bbox, self.person_class);

        if let Some(bed) = bed_entity {
            let recalibrating = self.bed.observe(
                &bed.bbox,
                bed.confidence,
                poi_obs.decision.bed_occluded,
            );
            if recalibrating {
                self.vision_state = DeviceReadiness::Calibrating;
            }
        }

        if self.vision_state == DeviceReadiness::Calibrating && self.bed.is_ready() {
            self.vision_state = DeviceReadiness::Ready;
        }

        // Domain event: BedCalibrated — published once when Ready is first reached.
        let bed_calibrated_region = if self.vision_state == DeviceReadiness::Ready {
            Some(self.bed.region)
        } else {
            None
        };

        let poi_track_id = if self.vision_state == DeviceReadiness::Ready {
            poi_obs.decision.poi_track_id
        } else {
            None
        };

        let scene_mode = match (self.vision_state, poi_obs.decision.person_count, poi_track_id) {
            (DeviceReadiness::Calibrating, _, _) => RoomOccupancy::BedMissing,
            (DeviceReadiness::Ready, 0, _) => RoomOccupancy::BedMissing,
            (DeviceReadiness::Ready, 1, Some(_)) => RoomOccupancy::SinglePoi,
            (DeviceReadiness::Ready, 1, None) => RoomOccupancy::BedEmpty,
            (DeviceReadiness::Ready, _, Some(_)) => RoomOccupancy::MultiPerson,
            (DeviceReadiness::Ready, _, None) => RoomOccupancy::BedEmpty,
        };

        SceneSyncOutput {
            vision_state: self.vision_state as u8,
            scene_mode: scene_mode.as_u8(),
            poi_track_id,
            person_count: poi_obs.decision.person_count,
            is_idle: poi_obs.decision.person_count > 1,
            diag_flags: self.compute_diag(poi_obs, bed_entity.is_some()),
            bed_calibrated_region,
        }
    }

    fn compute_diag(&self, poi_obs: PoiObserve, bed_visible: bool) -> u16 {
        let ready = self.vision_state == DeviceReadiness::Ready;
        let persons = poi_obs.decision.person_count > 0;
        let empty = persons && !bed_visible;
        let recalibrating = self.vision_state == DeviceReadiness::Calibrating
            && self.bed.is_seeded();

        // Bits from mana-contracts diag module constants
        let v: u16 = 0
            | ((ready as u16) << 0)                    // VISION_READY
            | ((self.poi.is_locked() as u16) << 1)      // POI_LOCKED
            | ((self.poi.is_acquiring() as u16) << 2)   // POI_ACQUIRING
            | ((self.poi.is_losing() as u16) << 3)      // POI_LOSING
            | ((poi_obs.decision.bed_occluded as u16) << 4) // BED_OCCLUDED
            | ((self.bed.is_displacing() as u16) << 5)   // BED_DISPLACING
            | ((poi_obs.decision.person_count > 1) as u16) << 6 // IDLE_MODE
            | ((poi_obs.decision.person_count == 1) as u16) << 7 // SINGLE_PERSON
            | ((persons as u16) << 8)                    // PERSONS_PRESENT
            | ((bed_visible as u16) << 9)                // BED_VISIBLE
            | ((!persons && !bed_visible) as u16) << 10  // SCENE_EMPTY
            | ((poi_obs.diag.spatial_passed as u16) << 11) // SPATIAL_PASSED
            | ((self.poi.is_locked() && poi_obs.decision.person_count > 1) as u16) << 12 // POI_SUPPRESSED
            | ((recalibrating as u16) << 13)                // RECALIBRATING
            | ((self.bed.is_expanding() as u16) << 14)      // BED_UNSTABLE
            | ((poi_obs.diag.horizontal_passed as u16) << 15); // POSE_HORIZONTAL

        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::test_utils::{make_entity, test_config};

    // ── SceneSync integration tests ────────────────────────

    #[test]
    fn scene_sync_starts_calibrating_with_bed_missing() {
        let cfg = test_config();
        let mut sync = SceneSync::new(&cfg);
        let out = sync.observe(&[]);
        assert_eq!(out.vision_state, 0); // Calibrating
        assert_eq!(out.scene_mode, 4);  // BedMissing
        assert_eq!(out.person_count, 0);
        assert!(!out.is_idle);
    }

    #[test]
    fn scene_sync_idle_flag_reflects_multi_person() {
        let cfg = test_config();
        let mut sync = SceneSync::new(&cfg);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let p1 = make_entity(0, 1, [120.0, 220.0, 480.0, 580.0]);
        let p2 = make_entity(0, 2, [30.0, 30.0, 60.0, 80.0]);

        for _ in 0..210 {
            sync.observe(&[bed]);
        }
        for _ in 0..30 {
            sync.observe(&[bed, p1]);
        }

        let out = sync.observe(&[bed, p1, p2]);
        assert_eq!(out.person_count, 2);
        assert!(out.is_idle, ">1 person → is_idle");
        assert!(out.poi_track_id.is_some(), "POI locked");
        assert_eq!(out.scene_mode, 2); // MultiPerson
    }

    #[test]
    fn config_defaults_match_original_constants() {
        let cfg = SceneSyncConfig::default();
        assert_eq!(cfg.person_class, 0);
        assert_eq!(cfg.bed_class, 1);
        assert_eq!(cfg.calibration.min_frames, 150);
        assert_eq!(cfg.calibration.stability_frames, 60);
        assert_eq!(cfg.calibration.expansion_threshold, 0.05);
        assert_eq!(cfg.displacement.min_confidence, 0.7);
        assert_eq!(cfg.displacement.area_ratio, 0.15);
        assert_eq!(cfg.displacement.sustained_frames, 30);
        assert_eq!(cfg.poi.iou_threshold, 0.25);
        assert_eq!(cfg.poi.aspect_ratio_horizontal, 0.8);
        assert_eq!(cfg.poi.lock_in_frames, 30);
        assert_eq!(cfg.poi.lock_out_frames, 60);
        assert_eq!(cfg.poi.person_occlusion_iou, 0.1);
        assert!(!cfg.poi.use_pose_orientation);
        assert_eq!(cfg.poi.pose_horizontal_tolerance_deg, 30.0);
        assert_eq!(cfg.poi.pose_bed_alignment_deg, 45.0);
        assert_eq!(cfg.poi.pose_kpt_min_conf, 0.3);
        assert_eq!(cfg.poi.pose_angle_ema_tau_ms, 0.0);
        assert!(!cfg.poi.use_spatial_alignment);
        assert_eq!(cfg.poi.spatial_base_tolerance, 0.3);
        assert_eq!(cfg.poi.spatial_height_ratio, 1.5);
    }

    #[test]
    fn custom_class_indices_work() {
        let mut cfg = SceneSyncConfig::default();
        cfg.person_class = 3;
        cfg.bed_class = 5;
        let mut sync = SceneSync::new(&cfg);

        let bed = make_entity(5, 10, [100.0, 200.0, 500.0, 600.0]);
        let person = make_entity(3, 42, [120.0, 220.0, 480.0, 580.0]);

        for _ in 0..210 { sync.observe(&[bed]); }
        for _ in 0..30 { sync.observe(&[bed, person]); }

        let out = sync.observe(&[bed, person]);
        assert_eq!(out.person_count, 1);
        assert_eq!(out.scene_mode, 1); // SinglePoi
    }

    #[test]
    fn diag_flags_reflects_hsm_substates() {
        let cfg = test_config();
        let mut sync = SceneSync::new(&cfg);
        let bed = make_entity(1, 10, [100.0, 200.0, 500.0, 600.0]);
        let person = make_entity(0, 42, [120.0, 220.0, 480.0, 580.0]);

        // Calibrating — expecting BED_UNSTABLE + RECALIBRATING (bed seeded, not ready)
        let out = sync.observe(&[bed]);
        assert_eq!(out.diag_flags & (1 << 14), 1 << 14, "bed unstable during calibration");
        assert_eq!(out.diag_flags & (1 << 13), 1 << 13, "recalibrating while settling");
        assert_eq!(out.diag_flags & (1 << 9), 1 << 9, "bed visible");

        // Ready after calibration
        for _ in 0..210 { sync.observe(&[bed]); }
        let out = sync.observe(&[bed]);
        assert_eq!(out.diag_flags & (1 << 0), 1 << 0, "vision ready");

        // POI locked + single person
        for _ in 0..30 { sync.observe(&[bed, person]); }
        let out = sync.observe(&[bed, person]);
        assert_eq!(out.diag_flags & (1 << 1), 1 << 1, "poi locked");
        assert_eq!(out.diag_flags & (1 << 7), 1 << 7, "single person");
        assert_eq!(out.diag_flags & (1 << 8), 1 << 8, "persons present");

        // Multi-person idle
        let person2 = make_entity(0, 55, [30.0, 30.0, 60.0, 80.0]);
        let out = sync.observe(&[bed, person, person2]);
        assert_eq!(out.diag_flags & (1 << 6), 1 << 6, "idle mode");
        assert_eq!(out.diag_flags & (1 << 12), 1 << 12, "poi suppressed in idle");

        // Zero — check SCENE_EMPTY on no entities
        let mut empty_sync = SceneSync::new(&cfg);
        let out = empty_sync.observe(&[]);
        assert_eq!(out.diag_flags & (1 << 10), 1 << 10, "scene empty");
    }
}
