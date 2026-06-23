//! Tracked-entity payload — consolidated, smoothed, identity-preserving
//! perception output for one frame.
//!
//! This is the **carrier signal** (señal portadora) published by the
//! inference fabric (`mana-engine`).  Unlike [`super::DetectionMsg`]
//! (raw per-frame bounding boxes), each [`TrackedEntity`] carries a
//! persistent `track_id`, a Kalman-smoothed bbox plus velocity, a
//! self-describing class name, and optionally COCO-17 keypoints and a
//! simplified contour.  The brain reads this as a *world model* — it
//! never needs to track or smooth again.
//!
//! Published on `mana/entities/{node_id}`.
//!
//! ## Domain
//!
//! The entity vocabulary is bounded by the deployment domain (geriatric
//! rooms: persons, beds, chairs, wheelchairs, walkers — never giraffes
//! or cars).  The struct is intentionally concrete (person-with-posture,
//! object-with-contour) rather than a generic NVR detection.  The
//! tracker + perception-bridge layer that feeds this message is the
//! swappable Fowler-style pipeline tail — swap it for a different domain
//! while the YOLO/DETR backend and postprocessor stay identical.

use super::truncate_into;

/// Maximum tracked entities in a single [`TrackedEntityMsg`].
///
/// Sized for typical room-monitoring deployments (1–4 persons, 1–3
/// furniture items) with generous headroom.
pub const MAX_TRACKED_ENTITIES: usize = 16;

/// Fixed byte length of a class name (e.g. `"person"`, `"wheelchair"`).
pub const CLASS_NAME_LEN: usize = 32;

/// Fixed byte length of a source / stream identifier.
pub const SOURCE_ID_LEN: usize = 48;

/// Maximum contour points packed into a [`TrackedEntity::contour`].
pub const MAX_CONTOUR_POINTS: usize = 48;

/// One 3‑D keypoint on the wire — `(x, y, confidence)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct KptWire {
    /// X coordinate in image pixels.
    pub x: f32,
    /// Y coordinate in image pixels.
    pub y: f32,
    /// Confidence / findable score in `[0, 1]`.
    pub conf: f32,
}

/// One point in a simplified contour — `(x, y)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ContourPoint {
    /// X coordinate in image pixels.
    pub x: f32,
    /// Y coordinate in image pixels.
    pub y: f32,
}

/// A single tracked entity — the perception subsystem's consolidated
/// view of one person or object across multiple frames.
///
/// Concrete, not generic: every entity *may* carry COCO‑17 keypoints
/// (posture for persons) and/or a simplified contour (segmentation for
/// furniture).  Flags encode which modalities are present.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TrackedEntity {
    /// Persistent track identity (monotonic per-pipeline, never reused).
    pub track_id: u64,

    /// Class index into the model's names array.
    pub class_id: u16,

    /// Bitflags:
    ///
    /// - `bit 0` — `has_keypoints` (COCO‑17 present)
    /// - `bit 1` — `has_contour` (simplified contour present)
    /// - `bits 2–6` — `keypoint_count` (0–31, saturating at 31)
    /// - `bits 7–10` — `contour_point_count` (0–15, saturating at
    ///   [`MAX_CONTOUR_POINTS`])
    /// - `bits 11–15` — reserved (must be 0)
    ///
    /// Semantic role (POI, suppressed, furniture) lives in
    /// [`Self::entity_role`] — the two fields encode different
    /// OSI layers (modality vs. semantics).
    pub flags: u16,

    /// Smoothed confidence in `[0, 1]`.
    pub confidence: f32,

    /// Self-describing class name, zero-padded UTF‑8
    /// (e.g. `"person"`, `"bed"`, `"wheelchair"`).
    /// Consumers do not need a lookup table.
    pub class_name: [u8; CLASS_NAME_LEN],

    /// Kalman-smoothed bounding box `(x1, y1, x2, y2)` in image pixels.
    pub bbox: [f32; 4],

    /// Velocity `(vx, vy)` in pixels/second from the Kalman filter.
    /// Zero when the track was just born or the entity is stationary.
    pub velocity: [f32; 2],

    /// COCO‑17 keypoints — only `keypoint_count` entries are valid,
    /// the rest are zero-filled.
    pub keypoints: [KptWire; 17],

    /// Simplified contour — only `contour_point_count` entries are
    /// valid, the rest are zero-filled.
    pub contour: [ContourPoint; MAX_CONTOUR_POINTS],

    /// Age in frames since this track was first observed.
    pub age_frames: u32,

    /// Consecutive frames since the last detection match (0 = fresh).
    pub missed_frames: u32,

    /// Semantic role in the SceneSync hierarchical state machine.
    ///
    /// Encodes the entity's position in the scene — resolved by the
    /// SceneSync layer, consumed by the brain without recomposition.
    ///
    /// | Value | Variant           | Meaning |
    /// |-------|-------------------|---------|
    /// | 0     | `Furniture`       | bed, chair, wheelchair — full detail |
    /// | 1     | `PersonActive`    | single person, no POI locked |
    /// | 2     | `PersonPoi`       | resident — full detail, drives FSM |
    /// | 3     | `PersonSuppressed`| person in multi‑scene, kpts/ctr zeroed |
    pub entity_role: u8,

    /// Explicit padding to 8-byte alignment.
    pub _pad: [u8; 3],
}

impl Default for TrackedEntity {
    fn default() -> Self {
        Self {
            track_id: 0,
            class_id: 0,
            flags: 0,
            confidence: 0.0,
            class_name: [0; CLASS_NAME_LEN],
            bbox: [0.0; 4],
            velocity: [0.0; 2],
            keypoints: [KptWire::default(); 17],
            contour: [ContourPoint::default(); MAX_CONTOUR_POINTS],
            age_frames: 0,
            missed_frames: 0,
            entity_role: EntityRole::Furniture as u8,
            _pad: [0; 3],
        }
    }
}

/// Semantic role constants for [`TrackedEntity::entity_role`].
///
/// These encode the output of the SceneSync hierarchical state machine.
/// States are mutually exclusive — a single `u8` carries the full role
/// without requiring bitfield composition on the consumer side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EntityRole {
    /// Bed, chair, wheelchair.  Always published with full detail.
    Furniture = 0,
    /// Person in a single‑person scene.  No POI has been locked yet.
    PersonActive = 1,
    /// Person of Interest — the locked resident in bed.  Full keypoints,
    /// contour, and posture.  The brain's FSM is driven by this entity.
    PersonPoi = 2,
    /// Person in a multi‑person scene who is NOT the POI.  Keypoints
    /// and contour are intentionally zeroed (idle‑mode suppression).
    /// The brain uses this entity only for occupancy counting.
    PersonSuppressed = 3,
}

impl TrackedEntity {
    /// Number of valid keypoints in [`Self::keypoints`].
    #[must_use]
    pub fn keypoint_count(&self) -> u8 {
        ((self.flags >> 2) & 0x1F) as u8
    }

    /// Whether COCO‑17 keypoints are present for this entity.
    #[must_use]
    pub fn has_keypoints(&self) -> bool {
        (self.flags & 0x01) != 0
    }

    /// Number of valid contour points in [`Self::contour`].
    #[must_use]
    pub fn contour_point_count(&self) -> u8 {
        ((self.flags >> 7) & 0x0F) as u8
    }

    /// Whether a simplified contour is present for this entity.
    #[must_use]
    pub fn has_contour(&self) -> bool {
        (self.flags & 0x02) != 0
    }

    /// Semantic role of this entity in the scene.
    #[must_use]
    pub fn entity_role(&self) -> EntityRole {
        match self.entity_role {
            0 => EntityRole::Furniture,
            1 => EntityRole::PersonActive,
            2 => EntityRole::PersonPoi,
            3 => EntityRole::PersonSuppressed,
            _ => EntityRole::Furniture, // unknown → Furniture (safe default)
        }
    }

    /// Set the semantic role on this entity.
    pub fn set_entity_role(&mut self, role: EntityRole) {
        self.entity_role = role as u8;
    }

    /// Class name as `&str`, dropping trailing zero bytes.
    #[must_use]
    pub fn class_name_str(&self) -> &str {
        crate::payload::read_str(&self.class_name)
    }

    /// Encode modality flags into the `flags` field.
    ///
    /// `kpt_count` is saturated at 31; `ctr_count` at
    /// [`MAX_CONTOUR_POINTS`] and truncated to 4 bits (0–15 range).
    pub fn set_flags(&mut self, has_kpts: bool, kpt_count: u8, has_ctr: bool, ctr_count: u8) {
        let mut f: u16 = 0;
        if has_kpts {
            f |= 0x01;
        }
        if has_ctr {
            f |= 0x02;
        }
        let kc = (kpt_count.min(31) as u16) << 2;
        let cc = ((ctr_count.min(MAX_CONTOUR_POINTS as u8) as u16).min(15)) << 7;
        self.flags = f | kc | cc;
    }

    /// Validate the tracked entity invariants.
    pub fn validate(&self, index: usize) -> Result<(), TrackedEntityError> {
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(TrackedEntityError::ConfidenceOutOfRange {
                value: self.confidence,
                index,
            });
        }
        if self.bbox.iter().any(|v| !v.is_finite()) {
            return Err(TrackedEntityError::BboxNonFinite { index });
        }
        if self.bbox[2] <= self.bbox[0] || self.bbox[3] <= self.bbox[1] {
            return Err(TrackedEntityError::BboxDegenerate { index });
        }
        Ok(())
    }
}

/// Why a [`TrackedEntity`] or [`TrackedEntityMsg`] failed validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrackedEntityError {
    ConfidenceOutOfRange { value: f32, index: usize },
    BboxNonFinite { index: usize },
    BboxDegenerate { index: usize },
    EntityCountExceedsCapacity { count: u32, max: usize },
}

impl core::fmt::Display for TrackedEntityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ConfidenceOutOfRange { value, index } => {
                write!(f, "tracked_entity[{index}] confidence {value} is outside [0, 1]")
            }
            Self::BboxNonFinite { index } => {
                write!(f, "tracked_entity[{index}] has non-finite bbox coordinates")
            }
            Self::BboxDegenerate { index } => {
                write!(f, "tracked_entity[{index}] has degenerate bbox (x2 <= x1 or y2 <= y1)")
            }
            Self::EntityCountExceedsCapacity { count, max } => {
                write!(f, "entity_count {count} exceeds MAX_TRACKED_ENTITIES {max}")
            }
        }
    }
}

/// All tracked entities produced by one frame — the consolidated,
/// identity-preserving carrier signal.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TrackedEntityMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since UNIX epoch when this message was assembled.
    pub timestamp_ns: u64,
    /// Origin flags — provenance bitmask.  See [`super::detection::origin`].
    pub origin_flags: u64,
    /// Original frame width.
    pub frame_w: u32,
    /// Original frame height.
    pub frame_h: u32,
    /// Number of valid entities in [`Self::entities`].
    pub entity_count: u32,
    /// Entities dropped because the frame exceeded [`MAX_TRACKED_ENTITIES`].
    pub dropped: u16,
    /// Diagnostic flags — instant snapshot of the SceneSync HSM.
    ///
    /// Bit-packed panel for the integrator / field technician.  Each
    /// bit is a boolean sub‑state of the BedArea, PoiLock, or Scene
    /// hierarchical state machine.  See [`diag`] for constants.
    pub diag_flags: u16,
    /// End-to-end pipeline latency for this frame in milliseconds
    /// (preprocess + inference + postprocess + tracking).
    pub duration_ms: f32,
    /// Source / stream identifier, zero-padded UTF‑8.
    pub source_id: [u8; SOURCE_ID_LEN],
    /// Signal‑conditioning profile active for this frame.
    ///
    /// `0` = unknown / default (manual TOML config).  Non‑zero values
    /// identify the scene profile the [`SceneGauge`] auto‑selected:
    ///
    /// | Value | Profile | Typical scene |
    /// |-------|---------|---------------|
    /// | 1     | Static  | Geriatric room at night — nobody moves |
    /// | 2     | Normal  | Moderate activity — default startup |
    /// | 3     | Dynamic | Person walking, nurse active |
    /// | 4     | Chaotic | Emergency, crowd, fall |
    ///
    /// The brain uses this to calibrate confidence margins:
    /// `Static` scenes tolerate tighter immobility predicates;
    /// `Chaotic` scenes widen them.
    pub profile_id: u8,
    /// Device‑level vision state (scene‑signal integrity layer).
    ///
    /// | Value | Name        | Meaning |
    /// |-------|-------------|---------|
    /// | 0     | Calibrating | Bed area integrating, signal not trustworthy |
    /// | 1     | Ready       | max_bbox frozen, full signal confidence |
    pub vision_state: u8,
    /// Per‑frame semantic scene mode.  Only meaningful when
    /// `vision_state == 1` (Ready).
    ///
    /// | Value | Name        | Condition |
    /// |-------|-------------|-----------|
    /// | 1     | SinglePoi   | 1 person, POI in bed |
    /// | 2     | MultiPerson | >1 person, idle mode |
    /// | 3     | BedEmpty    | Bed present, no POI |
    /// | 4     | BedMissing  | No bed, no persons |
    pub scene_mode: u8,
    /// Number of persons confirmed in this frame (post‑SceneSync).
    ///
    /// Unlike [`Self::entity_count`] which includes furniture, this
    /// counts only persons.  Used by the brain for occupancy logic
    /// without filtering by `class_id`.
    pub person_count: u8,
    /// Tracked entity slots — first [`Self::entity_count`] are valid.
    pub entities: [TrackedEntity; MAX_TRACKED_ENTITIES],
}

impl Default for TrackedEntityMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            origin_flags: super::detection::origin::LOCAL,
            frame_w: 0,
            frame_h: 0,
            entity_count: 0,
            dropped: 0,
            diag_flags: 0,
            duration_ms: 0.0,
            source_id: [0; SOURCE_ID_LEN],
            profile_id: 0,
            vision_state: 0,
            scene_mode: 0,
            person_count: 0,
            entities: [TrackedEntity::default(); MAX_TRACKED_ENTITIES],
        }
    }
}

/// Scene profile constants for [`TrackedEntityMsg::profile_id`].
pub mod profile {
    /// Unknown or default — tracker is using manual TOML config.
    pub const UNKNOWN: u8 = 0;
    /// All confirmed entities nearly still (motion energy ≤ 0.1).
    pub const STATIC: u8 = 1;
    /// Moderate activity — balanced smoothing (mfr. defaults).
    pub const NORMAL: u8 = 2;
    /// Clear locomotion — reduced smoothing for faster reaction.
    pub const DYNAMIC: u8 = 3;
    /// Rapid motion — minimal smoothing, high process noise.
    pub const CHAOTIC: u8 = 4;
}

/// Diagnostic flags for the integrator's field panel.
///
/// Each bit is a boolean sub‑state of the SceneSync hierarchical state
/// machine — BedArea, PoiLock, or Scene.  A `u16` carries the complete
/// HSM snapshot; the TUI renders it as labelled indicator LEDs.
///
/// | Bit | Constant              | Component  | Meaning |
/// |-----|----------------------|------------|---------|
/// | 0   | `VISION_READY`       | BedArea    | Calibration complete, signal trustworthy |
/// | 1   | `POI_LOCKED`         | PoiLock    | Resident identified in bed |
/// | 2   | `POI_ACQUIRING`      | PoiLock    | Candidate in bed, accumulating frames |
/// | 3   | `POI_LOSING`         | PoiLock    | POI out of bed, grace period active |
/// | 4   | `BED_OCCLUDED`       | BedArea    | Person overlaps bed detection (bbox unreliable) |
/// | 5   | `BED_DISPLACING`     | BedArea    | Camera displacement detected, evidence accumulating |
/// | 6   | `IDLE_MODE`          | Scene      | Multi‑person scene, non‑POI detail suppressed |
/// | 7   | `SINGLE_PERSON`      | Scene      | Exactly one person in scene |
/// | 8   | `PERSONS_PRESENT`    | Scene      | At least one confirmed person |
/// | 9   | `BED_VISIBLE`        | BedArea    | Bed detected this frame |
/// | 10  | `SCENE_EMPTY`        | Scene      | No entities at all (room empty / dark) |
/// | 11  | `SPATIAL_PASSED`     | PoiLock    | 2.5D base+height alignment OK |
/// | 12  | `POI_SUPPRESSED`     | PoiLock    | POI locked but idle mode active (multi‑person) |
/// | 13  | `RECALIBRATING`      | BedArea    | Recalibration in progress after camera moved |
/// | 14  | `BED_UNSTABLE`       | BedArea    | Bed area still expanding (calibration phase) |
/// | 15  | `POSE_HORIZONTAL`    | PoiLock    | Torso near‑horizontal (pose or aspect‑ratio) |
pub mod diag {
    // ── Bed state (high nibble: bits 13‑14) ──────────────────
    /// Device calibrated, signal trustworthy.
    pub const VISION_READY: u16 = 1 << 0;
    /// Person overlapping bed detection — bbox unreliable.
    pub const BED_OCCLUDED: u16 = 1 << 4;
    /// Camera displacement detected, evidence accumulating.
    pub const BED_DISPLACING: u16 = 1 << 5;
    /// Bed detected in current frame.
    pub const BED_VISIBLE: u16 = 1 << 9;
    /// Bed area still expanding, calibrating.
    pub const BED_UNSTABLE: u16 = 1 << 14;
    /// Re‑calibrating bed area after camera movement.
    pub const RECALIBRATING: u16 = 1 << 13;

    // ── POI / person state (bits 1‑3, 6‑8, 10, 11) ─────────
    /// Resident identified and locked in bed.
    pub const POI_LOCKED: u16 = 1 << 1;
    /// Candidate person in bed, accumulating lock‑in frames.
    pub const POI_ACQUIRING: u16 = 1 << 2;
    /// POI out of bed, lock‑drop grace period active.
    pub const POI_LOSING: u16 = 1 << 3;
    /// Multi‑person scene — non‑POI detail suppressed.
    pub const IDLE_MODE: u16 = 1 << 6;
    /// Exactly one confirmed person in scene.
    pub const SINGLE_PERSON: u16 = 1 << 7;
    /// At least one confirmed person present.
    pub const PERSONS_PRESENT: u16 = 1 << 8;
    /// Zero entities — room empty or camera dark.
    pub const SCENE_EMPTY: u16 = 1 << 10;
    /// POI locked but idle mode active (multi‑person).
    pub const POI_SUPPRESSED: u16 = 1 << 12;

    // ── Spatial / pose debug (bits 11, 15) ───────────────────
    /// Base‑edge + height containment passed (2.5D spatial check).
    pub const SPATIAL_PASSED: u16 = 1 << 11;
    /// Torso near‑horizontal (pose keypoints or aspect‑ratio fallback).
    pub const POSE_HORIZONTAL: u16 = 1 << 15;
}

impl TrackedEntityMsg {
    pub const SCHEMA_VERSION: u32 = 2;

    pub fn validate(&self) -> Result<(), TrackedEntityError> {
        if self.entity_count as usize > MAX_TRACKED_ENTITIES {
            return Err(TrackedEntityError::EntityCountExceedsCapacity {
                count: self.entity_count,
                max: MAX_TRACKED_ENTITIES,
            });
        }
        for i in 0..(self.entity_count as usize) {
            self.entities[i].validate(i)?;
        }
        Ok(())
    }

    pub fn clamp_confidence(&mut self) -> u32 {
        let mut clamped = 0u32;
        for i in 0..(self.entity_count as usize) {
            let e = &mut self.entities[i];
            if !e.confidence.is_finite() || !(0.0..=1.0).contains(&e.confidence) {
                e.confidence = if e.confidence.is_finite() {
                    e.confidence.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                clamped += 1;
            }
        }
        clamped
    }

    /// Bed‑side HSM substates packed into a single u8 for the TUI
    /// bed panel.  Same bits as `diag_flags`, re‑indexed.
    pub fn diag_bed_u8(&self) -> u8 {
        let f = self.diag_flags;
        ((f & diag::VISION_READY != 0) as u8) << 0
            | ((f & diag::BED_OCCLUDED != 0) as u8) << 1
            | ((f & diag::BED_DISPLACING != 0) as u8) << 2
            | ((f & diag::BED_VISIBLE != 0) as u8) << 3
            | ((f & diag::SCENE_EMPTY != 0) as u8) << 4
            | ((f & diag::IDLE_MODE != 0) as u8) << 5
            | ((f & diag::RECALIBRATING != 0) as u8) << 6
            | ((f & diag::BED_UNSTABLE != 0) as u8) << 7
    }

    /// Person / POI‑side HSM substates packed into a single u8.
    pub fn diag_person_u8(&self) -> u8 {
        let f = self.diag_flags;
        ((f & diag::POI_LOCKED != 0) as u8) << 0
            | ((f & diag::POI_ACQUIRING != 0) as u8) << 1
            | ((f & diag::POI_LOSING != 0) as u8) << 2
            | ((f & diag::SINGLE_PERSON != 0) as u8) << 3
            | ((f & diag::PERSONS_PRESENT != 0) as u8) << 4
            | ((f & diag::POI_SUPPRESSED != 0) as u8) << 5
            | ((f & diag::SPATIAL_PASSED != 0) as u8) << 6
            | ((f & diag::POSE_HORIZONTAL != 0) as u8) << 7
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::bytes_of;
    use core::mem::size_of;

    #[test]
    fn struct_size_is_abi_stable() {
        assert_eq!(size_of::<TrackedEntityMsg>(), 96 + 16 * 672);
        assert_eq!(size_of::<TrackedEntity>(), 672);
        assert_eq!(size_of::<KptWire>(), 12);
        assert_eq!(size_of::<ContourPoint>(), 8);
    }

    /// iceoryx2 shared-memory requires ≤ 16‑byte alignment.
    #[test]
    fn alignment_is_shmem_safe() {
        use core::mem::align_of;
        assert!(align_of::<TrackedEntityMsg>() <= 16, "header exceeds 16‑byte alignment");
        assert!(align_of::<TrackedEntity>() <= 16, "entity exceeds 16‑byte alignment");
        assert!(align_of::<KptWire>() <= 4, "KptWire alignment (f32×3)");
        assert!(align_of::<ContourPoint>() <= 4, "ContourPoint alignment (f32×2)");
    }

    #[test]
    fn default_is_schema_v2_empty() {
        let msg = TrackedEntityMsg::default();
        assert_eq!(msg.schema_version, 2);
        assert_eq!(msg.entity_count, 0);
    }

    #[test]
    fn entity_flags_roundtrip() {
        let mut e = TrackedEntity::default();
        e.set_flags(true, 17, true, 12);
        assert!(e.has_keypoints());
        assert!(e.has_contour());
        assert_eq!(e.keypoint_count(), 17);
        assert_eq!(e.contour_point_count(), 12);
    }

    #[test]
    fn entity_flags_saturate() {
        let mut e = TrackedEntity::default();
        e.set_flags(true, 200, true, 200);
        assert_eq!(e.keypoint_count(), 31);
        assert_eq!(e.contour_point_count(), 15);
    }

    #[test]
    fn class_name_roundtrip() {
        let mut e = TrackedEntity::default();
        truncate_into("wheelchair", &mut e.class_name);
        assert_eq!(e.class_name_str(), "wheelchair");
    }

    #[test]
    fn validate_rejects_non_finite_confidence() {
        let mut e = TrackedEntity::default();
        e.confidence = f32::NAN;
        assert!(e.validate(0).is_err());
    }

    #[test]
    fn clamp_confidence_fixes_out_of_range() {
        let mut msg = TrackedEntityMsg::default();
        msg.entity_count = 1;
        msg.entities[0].confidence = 1.5;
        let clamped = msg.clamp_confidence();
        assert_eq!(clamped, 1);
        assert_eq!(msg.entities[0].confidence, 1.0);
    }

    #[test]
    fn survives_byte_round_trip() {
        let mut msg = TrackedEntityMsg {
            frame_index: 42,
            timestamp_ns: 1234567,
            frame_w: 1920,
            frame_h: 1080,
            entity_count: 1,
            duration_ms: 35.2,
            vision_state: 1,
            scene_mode: 2,
            person_count: 3,
            diag_flags: diag::VISION_READY | diag::POI_LOCKED | diag::SINGLE_PERSON,
            ..Default::default()
        };
        truncate_into("cam_north", &mut msg.source_id);
        msg.entities[0].track_id = 99;
        msg.entities[0].class_id = 0;
        msg.entities[0].confidence = 0.95;
        msg.entities[0].bbox = [100.0, 200.0, 160.0, 350.0];
        msg.entities[0].velocity = [5.0, -2.0];
        msg.entities[0].set_flags(true, 17, false, 0);
        msg.entities[0].entity_role = EntityRole::PersonPoi as u8;
        msg.entities[0].keypoints[0] = KptWire { x: 120.0, y: 210.0, conf: 0.9 };
        msg.entities[0].age_frames = 150;
        truncate_into("person", &mut msg.entities[0].class_name);

        let bytes = bytes_of(&msg);
        let restored: TrackedEntityMsg = bytemuck::pod_read_unaligned(bytes);

        assert_eq!(restored.schema_version, 2);
        assert_eq!(restored.frame_index, 42);
        assert_eq!(restored.frame_w, 1920);
        assert_eq!(restored.frame_h, 1080);
        assert_eq!(restored.entity_count, 1);
        assert_eq!(restored.duration_ms, 35.2);
        assert_eq!(crate::payload::read_str(&restored.source_id), "cam_north");
        assert_eq!(restored.vision_state, 1);
        assert_eq!(restored.scene_mode, 2);
        assert_eq!(restored.person_count, 3);
        assert_eq!(restored.diag_flags, diag::VISION_READY | diag::POI_LOCKED | diag::SINGLE_PERSON);
        assert_eq!(restored.entities[0].track_id, 99);
        assert_eq!(restored.entities[0].class_id, 0);
        assert_eq!(restored.entities[0].confidence, 0.95);
        assert!(restored.entities[0].has_keypoints());
        assert_eq!(restored.entities[0].keypoint_count(), 17);
        assert_eq!(restored.entities[0].class_name_str(), "person");
        assert_eq!(restored.entities[0].keypoints[0].x, 120.0);
        assert_eq!(restored.entities[0].age_frames, 150);
        assert_eq!(restored.entities[0].velocity, [5.0, -2.0]);
        assert_eq!(restored.entities[0].entity_role(), EntityRole::PersonPoi);
    }

    #[test]
    fn entity_role_enum_roundtrip() {
        let mut e = TrackedEntity::default();
        assert_eq!(e.entity_role(), EntityRole::Furniture); // default

        e.set_entity_role(EntityRole::PersonActive);
        assert_eq!(e.entity_role(), EntityRole::PersonActive);
        assert_eq!(e.entity_role, 1u8);

        e.set_entity_role(EntityRole::PersonPoi);
        assert_eq!(e.entity_role(), EntityRole::PersonPoi);
        assert_eq!(e.entity_role, 2u8);

        e.set_entity_role(EntityRole::PersonSuppressed);
        assert_eq!(e.entity_role(), EntityRole::PersonSuppressed);
        assert_eq!(e.entity_role, 3u8);

        e.entity_role = 255; // invalid value — falls back to Furniture
        assert_eq!(e.entity_role(), EntityRole::Furniture);
    }
}
