// ── TOML‑deserializable configuration ────────────────────────────

/// Calibration thresholds for the bed‑region integrator.
///
/// TOML: `[scene_sync.calibration]`
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct CalibrationConfig {
    /// Minimum total frames before calibration is considered complete.
    #[serde(default = "default_calibration_min_frames")]
    pub min_frames: u32,
    /// Consecutive stable frames (<5% expansion) required to freeze region.
    #[serde(default = "default_calibration_stability_frames")]
    pub stability_frames: u32,
    /// Maximum area expansion ratio that still counts as "stable".
    #[serde(default = "default_calibration_expansion_threshold")]
    pub expansion_threshold: f32,
}

const fn default_calibration_min_frames() -> u32 { 150 }
const fn default_calibration_stability_frames() -> u32 { 60 }
const fn default_calibration_expansion_threshold() -> f32 { 0.05 }

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            min_frames: default_calibration_min_frames(),
            stability_frames: default_calibration_stability_frames(),
            expansion_threshold: default_calibration_expansion_threshold(),
        }
    }
}

/// Displacement‑detection thresholds.
///
/// TOML: `[scene_sync.displacement]`
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct DisplacementConfig {
    /// Minimum detection confidence for displacement evaluation.
    #[serde(default = "default_displacement_min_confidence")]
    pub min_confidence: f32,
    /// Ratio of detected area outside the reference region.
    #[serde(default = "default_displacement_area_ratio")]
    pub area_ratio: f32,
    /// Consecutive frames of sustained displacement before recalibration.
    #[serde(default = "default_displacement_sustained_frames")]
    pub sustained_frames: u32,
}

const fn default_displacement_min_confidence() -> f32 { 0.7 }
const fn default_displacement_area_ratio() -> f32 { 0.15 }
const fn default_displacement_sustained_frames() -> u32 { 30 }

impl Default for DisplacementConfig {
    fn default() -> Self {
        Self {
            min_confidence: default_displacement_min_confidence(),
            area_ratio: default_displacement_area_ratio(),
            sustained_frames: default_displacement_sustained_frames(),
        }
    }
}

/// Person‑of‑Interest lock thresholds.
///
/// TOML: `[scene_sync.poi]`
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct PoiConfig {
    /// Minimum IoU between person bbox and bed region.
    #[serde(default = "default_poi_iou_threshold")]
    pub iou_threshold: f32,
    /// Person bbox width/height ratio that indicates "lying down".
    #[serde(default = "default_poi_aspect_ratio")]
    pub aspect_ratio_horizontal: f32,
    /// Frames of sustained in‑bed presence to acquire lock.
    #[serde(default = "default_poi_lock_in")]
    pub lock_in_frames: u32,
    /// Frames of sustained out‑of‑bed absence to drop lock.
    #[serde(default = "default_poi_lock_out")]
    pub lock_out_frames: u32,
    /// Person‑bed IoU above which bed detection is considered
    /// occluded (displacement checks suppressed).
    #[serde(default = "default_person_occlusion_iou")]
    pub person_occlusion_iou: f32,
    /// When true, use COCO-17 keypoints (shoulder→hip vector) to
    /// determine body orientation instead of bbox aspect ratio.
    /// More robust with angled cameras or sitting-on-bed-edge.
    #[serde(default)]
    pub use_pose_orientation: bool,
    /// Max angle (°) from horizontal for a torso to be considered
    /// "lying down".  Only used when `use_pose_orientation = true`.
    #[serde(default = "default_pose_horizontal_tolerance_deg")]
    pub pose_horizontal_tolerance_deg: f32,
    /// Max angle (°) between torso orientation and bed orientation
    /// for the person to be considered "aligned" with the bed.
    #[serde(default = "default_pose_bed_alignment_deg")]
    pub pose_bed_alignment_deg: f32,
    /// EMA time constant (ms) for smoothing the torso‑angle signal.
    /// 0 = passthrough (no smoothing).  Larger values dampen brief
    /// posture changes (sitting up momentarily).
    #[serde(default)]
    pub pose_angle_ema_tau_ms: f32,
    /// Minimum keypoint confidence `[0,1]` for shoulder / hip
    /// keypoints to be used in orientation computation.
    #[serde(default = "default_pose_kpt_min_conf")]
    pub pose_kpt_min_conf: f32,
    /// Enable 2.5D spatial‑alignment checks (base edge + height
    /// containment).  Useful when the camera is at the foot of the
    /// bed — a standing person's base is on the floor, while a
    /// lying person's base aligns with the bed bottom edge.
    #[serde(default)]
    pub use_spatial_alignment: bool,
    /// Max fraction of the person's own height that their bottom
    /// edge can deviate from the bed's bottom edge.
    /// 0.3 = person bottom within 30% of person height from bed bottom.
    #[serde(default = "default_spatial_base_tolerance")]
    pub spatial_base_tolerance: f32,
    /// Max ratio (person_height / bed_height).  A person lying in
    /// bed should not exceed this multiple of the bed height.
    /// 1.5 = person can be up to 50% taller than the bed.
    #[serde(default = "default_spatial_height_ratio")]
    pub spatial_height_ratio: f32,
    /// Minimum number of enabled criteria that must pass (in
    /// addition to IoU) for a person to be considered in-bed.
    /// Default: 0 = IoU alone is sufficient (backward‑compat).
    /// Set to `1` to require at least one spatial/pose check.
    #[serde(default)]
    pub min_consensus: u32,
    /// Suppress spatial + pose posture checks when there are
    /// multiple persons in the room (person_count > 1).  Default
    /// true — multi‑person scenes introduce cross‑body bbox
    /// confusion that makes posture unreliable.
    #[serde(default = "default_suppress_on_multi_person")]
    pub suppress_on_multi_person: bool,
}

const fn default_poi_iou_threshold() -> f32 { 0.25 }
const fn default_poi_aspect_ratio() -> f32 { 0.8 }
const fn default_poi_lock_in() -> u32 { 30 }
const fn default_poi_lock_out() -> u32 { 60 }
const fn default_person_occlusion_iou() -> f32 { 0.1 }
const fn default_pose_horizontal_tolerance_deg() -> f32 { 30.0 }
const fn default_pose_bed_alignment_deg() -> f32 { 45.0 }
const fn default_pose_kpt_min_conf() -> f32 { 0.3 }
const fn default_spatial_base_tolerance() -> f32 { 0.3 }
const fn default_spatial_height_ratio() -> f32 { 1.5 }
const fn default_suppress_on_multi_person() -> bool { true }

impl Default for PoiConfig {
    fn default() -> Self {
        Self {
            iou_threshold: default_poi_iou_threshold(),
            aspect_ratio_horizontal: default_poi_aspect_ratio(),
            lock_in_frames: default_poi_lock_in(),
            lock_out_frames: default_poi_lock_out(),
            person_occlusion_iou: default_person_occlusion_iou(),
            use_pose_orientation: false,
            pose_horizontal_tolerance_deg: default_pose_horizontal_tolerance_deg(),
            pose_bed_alignment_deg: default_pose_bed_alignment_deg(),
            pose_angle_ema_tau_ms: 0.0,
            pose_kpt_min_conf: default_pose_kpt_min_conf(),
            use_spatial_alignment: false,
            spatial_base_tolerance: default_spatial_base_tolerance(),
            spatial_height_ratio: default_spatial_height_ratio(),
            min_consensus: 0,
            suppress_on_multi_person: default_suppress_on_multi_person(),
        }
    }
}

/// Top‑level scene‑signal integrity configuration.
///
/// TOML section: `[scene_sync]`.  Every field is optional —
/// sensible defaults apply when omitted.
///
/// ```toml
/// [scene_sync]
/// person_class = 0
/// bed_class = 1
///
/// [scene_sync.calibration]
/// min_frames = 150
/// stability_frames = 60
///
/// [scene_sync.displacement]
/// area_ratio = 0.15
/// sustained_frames = 30
///
/// [scene_sync.poi]
/// iou_threshold = 0.25
/// lock_in_frames = 30
/// lock_out_frames = 60
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct SceneSyncConfig {
    /// Class index for persons in the model's label set.
    #[serde(default = "default_person_class")]
    pub person_class: u16,
    /// Class index for beds in the model's label set.
    #[serde(default = "default_bed_class")]
    pub bed_class: u16,
    /// Bed‑region calibration thresholds.
    #[serde(default)]
    pub calibration: CalibrationConfig,
    /// Camera‑displacement detection thresholds.
    #[serde(default)]
    pub displacement: DisplacementConfig,
    /// POI lock thresholds.
    #[serde(default)]
    pub poi: PoiConfig,
}

const fn default_person_class() -> u16 { 0 }
const fn default_bed_class() -> u16 { 1 }

impl Default for SceneSyncConfig {
    fn default() -> Self {
        Self {
            person_class: default_person_class(),
            bed_class: default_bed_class(),
            calibration: CalibrationConfig::default(),
            displacement: DisplacementConfig::default(),
            poi: PoiConfig::default(),
        }
    }
}

// ── Device vision state ──────────────────────────────────────────

/// Published in `TrackedEntityMsg.vision_state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DeviceReadiness {
    /// Integrating bed max_bbox — signal not yet trustworthy.
    Calibrating = 0,
    /// max_bbox frozen, signal reliable.
    Ready = 1,
}

impl Default for DeviceReadiness {
    fn default() -> Self { Self::Calibrating }
}

// ── Per‑frame scene mode ─────────────────────────────────────────

/// Published in `TrackedEntityMsg.scene_mode`.
/// Only meaningful when `vision_state == Ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RoomOccupancy {
    /// 1 person, POI identified and in bed.
    SinglePoi = 1,
    /// >1 person, POI maintained.  Non‑POI detail suppressed.
    MultiPerson = 2,
    /// Bed present, no POI (person not yet in bed or already left).
    BedEmpty = 3,
    /// No bed, no persons.  Nothing to monitor.
    BedMissing = 4,
}

impl RoomOccupancy {
    pub fn as_u8(self) -> u8 { self as u8 }
}
