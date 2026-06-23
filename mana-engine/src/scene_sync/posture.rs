//! PostureAnalyzer — spatial, pose, and horizontal‑posture checks.
//!
//! This is the sub‑system that answers "is this person lying down,
//! aligned with the bed?" using base‑edge alignment (2.5D), COCO‑17
//! torso keypoints, and bbox aspect ratio as fallback.
//!
//! It is a separate module so it can grow independently — Cap 2
//! (keypoint‑to‑quadrant) and Cap 3 (posture‑gated occlusion) will
//! live here without polluting the PoiLock hysteresis machine.
//!
//! # Posture as trigger, not continuous check
//!
//! The brain uses posture to *acquire* the POI lock ("se acostó").
//! Once locked, brief angle drift from a restless resident is
//! tolerated — the lock is held until sustained IoU loss.

use crate::tracker::SmoothedEntity;

// ── Configuration ──────────────────────────────────────────────

/// Build [`PostureConfig`] from the posture‑relevant fields of a
/// [`super::PoiConfig`].  This is the single source of truth for
/// the mapping — both `PoiLock::new()` and `PoiLock::set_config()`
/// call it, so a new config field is wired in exactly one place.
pub(super) fn posture_config_from_poi(cfg: &super::config::PoiConfig) -> PostureConfig {
    PostureConfig {
        use_pose: cfg.use_pose_orientation,
        pose_horizontal_tol_deg: cfg.pose_horizontal_tolerance_deg,
        pose_alignment_deg: cfg.pose_bed_alignment_deg,
        pose_kpt_min_conf: cfg.pose_kpt_min_conf,
        pose_angle_ema_tau_ms: cfg.pose_angle_ema_tau_ms,
        use_spatial: cfg.use_spatial_alignment,
        spatial_base_tol: cfg.spatial_base_tolerance,
        spatial_height_ratio: cfg.spatial_height_ratio,
        use_aspect_ratio: cfg.aspect_ratio_horizontal > 0.0,
        aspect_ratio: cfg.aspect_ratio_horizontal,
        suppress_on_multi_person: cfg.suppress_on_multi_person,
    }
}

/// Posture‑analysis configuration — a subset of the fields in
/// [`super::PoiConfig`] that drive spatial and horizontal checks.
#[derive(Debug, Clone, Copy)]
pub(super) struct PostureConfig {
    pub(super) use_pose: bool,
    pub(super) pose_horizontal_tol_deg: f32,
    pub(super) pose_alignment_deg: f32,
    pub(super) pose_kpt_min_conf: f32,
    pub(super) pose_angle_ema_tau_ms: f32,
    pub(super) use_spatial: bool,
    pub(super) spatial_base_tol: f32,
    pub(super) spatial_height_ratio: f32,
    pub(super) use_aspect_ratio: bool,
    pub(super) aspect_ratio: f32,
    /// Suppress spatial + pose checks when `person_count > 1`.
    /// Multi‑person scenes introduce cross‑body bbox confusion and
    /// partial occlusion; posture evaluation is deferred until the
    /// room returns to single‑person.
    pub(super) suppress_on_multi_person: bool,
}

impl Default for PostureConfig {
    fn default() -> Self {
        Self {
            use_pose: false,
            pose_horizontal_tol_deg: 30.0,
            pose_alignment_deg: 45.0,
            pose_kpt_min_conf: 0.3,
            pose_angle_ema_tau_ms: 0.0,
            use_spatial: false,
            spatial_base_tol: 0.3,
            spatial_height_ratio: 1.5,
            use_aspect_ratio: false,
            aspect_ratio: 0.8,
            suppress_on_multi_person: true,
        }
    }
}

// ── Output ─────────────────────────────────────────────────────

/// The result of one posture‑analysis pass over a single entity.
///
/// This is the contract between [`PostureAnalyzer`] and [`PoiLock`]:
/// PoiLock reads `spatial` and `horizontal` as consensus votes;
/// `confidence` and `degraded_reason` flow through to the TUI for
/// operator visibility.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PostureOutput {
    /// Base‑edge alignment + height containment passed.
    pub(super) spatial: bool,
    /// Horizontal posture passed (pose keypoints or aspect‑ratio fallback).
    pub(super) horizontal: bool,
    /// Confidence 0.0–1.0.  1.0 = fully evaluated, 0.0 = suppressed.
    pub(super) confidence: f32,
    /// Why the result was degraded, if any.
    pub(super) degraded_reason: Option<PostureDegradation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PostureDegradation {
    /// Posture suppressed — multi‑person scene, cross‑body confusion.
    MultiPerson,
    /// COCO keypoints below confidence threshold, fell back to aspect ratio.
    LowKeypoints,
}

// ── COCO‑17 keypoint indices ───────────────────────────────────

const KP_LEFT_SHOULDER: usize = 5;
const KP_RIGHT_SHOULDER: usize = 6;
const KP_LEFT_HIP: usize = 11;
const KP_RIGHT_HIP: usize = 12;

/// Compute torso angle from hip‑centre → shoulder‑centre vector.
///
/// Returns angle in radians: 0 = horizontal (lying), π/2 = vertical
/// (standing).  Returns `None` if any required keypoint is below
/// `min_conf`.
fn torso_angle_rad(kpts: &[[f32; 3]; 17], min_conf: f32) -> Option<f32> {
    let ls = kpts[KP_LEFT_SHOULDER];
    let rs = kpts[KP_RIGHT_SHOULDER];
    let lh = kpts[KP_LEFT_HIP];
    let rh = kpts[KP_RIGHT_HIP];
    if ls[2] < min_conf || rs[2] < min_conf || lh[2] < min_conf || rh[2] < min_conf {
        return None;
    }
    let shx = (ls[0] + rs[0]) / 2.0;
    let shy = (ls[1] + rs[1]) / 2.0;
    let hpx = (lh[0] + rh[0]) / 2.0;
    let hpy = (lh[1] + rh[1]) / 2.0;
    let dx = shx - hpx;
    let dy = shy - hpy;
    if dx.abs() < 0.001 && dy.abs() < 0.001 {
        return None;
    }
    Some(dy.atan2(dx).abs())
}

/// Bed orientation from its bbox: angle of the long edge.
/// 0 = horizontal, π/2 = vertical.
fn bed_orientation_rad(bbox: &[f32; 4]) -> f32 {
    let w = bbox[2] - bbox[0];
    let h = bbox[3] - bbox[1];
    if w > h { 0.0 } else { std::f32::consts::FRAC_PI_2 }
}

fn ema_update(prev: f32, next: f32, tau_ms: f32, dt_s: f32) -> f32 {
    if tau_ms <= 0.0 || dt_s <= 0.0 {
        return next;
    }
    let alpha = 1.0 - (-dt_s * 1000.0 / tau_ms).exp();
    prev + alpha * (next - prev)
}

// ── PostureAnalyzer ────────────────────────────────────────────

#[derive(Debug, Clone)]
pub(super) struct PostureAnalyzer {
    pub(super) cfg: PostureConfig,
    /// EMA‑smoothed torso angle in radians (0 = horizontal, π/2 = vertical).
    torso_angle_ema: Option<f32>,
}

impl PostureAnalyzer {
    pub(super) fn new(cfg: PostureConfig) -> Self {
        Self {
            cfg,
            torso_angle_ema: None,
        }
    }

    /// Run spatial + horizontal posture checks on one entity.
    ///
    /// When `person_count > 1` and `suppress_on_multi_person` is set,
    /// both checks are skipped — the output is `{false, false}` with
    /// `confidence = 0.0` and reason `MultiPerson`.
    pub(super) fn analyze(
        &mut self,
        e: &SmoothedEntity,
        bed_bbox: &[f32; 4],
        person_count: u32,
    ) -> PostureOutput {
        // ── Gate: suppress on multi‑person ──────────────────────
        if person_count > 1 && self.cfg.suppress_on_multi_person {
            return PostureOutput {
                spatial: false,
                horizontal: false,
                confidence: 0.0,
                degraded_reason: Some(PostureDegradation::MultiPerson),
            };
        }

        let spatial = self.compute_spatial(&e.bbox, bed_bbox);
        let (horizontal, kpt_degraded) = self.compute_horizontal(e, bed_bbox);

        PostureOutput {
            spatial,
            horizontal,
            confidence: if kpt_degraded { 0.5 } else { 1.0 },
            degraded_reason: if kpt_degraded {
                Some(PostureDegradation::LowKeypoints)
            } else {
                None
            },
        }
    }

    // ── private helpers ────────────────────────────────────────

    /// 2.5D spatial check: base‑edge alignment + height containment.
    fn compute_spatial(&self, p_bbox: &[f32; 4], bed_bbox: &[f32; 4]) -> bool {
        if !self.cfg.use_spatial {
            return false;
        }
        let ph = (p_bbox[3] - p_bbox[1]).max(1.0);
        let bed_h = (bed_bbox[3] - bed_bbox[1]).max(1.0);
        let p_bottom = p_bbox[3];
        let b_bottom = bed_bbox[3];
        let base_ok = (p_bottom - b_bottom).abs() < self.cfg.spatial_base_tol * ph;
        let height_ok = ph < bed_h * self.cfg.spatial_height_ratio;
        base_ok && height_ok
    }

    /// Horizontal‑posture check: COCO‑17 torso keypoints with EMA
    /// smoothing, fallback to bbox aspect ratio.
    ///
    /// Returns `(passed, degraded)` — `degraded` is true when the
    /// check fell through pose (keypoints missing/low‑conf) to the
    /// aspect‑ratio fallback, indicating a lower‑confidence result.
    fn compute_horizontal(
        &mut self,
        e: &SmoothedEntity,
        bed_bbox: &[f32; 4],
    ) -> (bool, bool) {
        if self.cfg.use_pose {
            if let Some(angle_rad) = torso_angle_rad(&e.keypoints, self.cfg.pose_kpt_min_conf) {
                let angle = if self.cfg.pose_angle_ema_tau_ms > 0.0 {
                    if let Some(prev) = self.torso_angle_ema {
                        ema_update(prev, angle_rad, self.cfg.pose_angle_ema_tau_ms, 0.067)
                    } else {
                        angle_rad
                    }
                } else {
                    angle_rad
                };
                self.torso_angle_ema = Some(angle);

                let horizontal = angle <= self.cfg.pose_horizontal_tol_deg.to_radians();
                if !horizontal {
                    return (false, false);
                }

                if self.cfg.pose_alignment_deg > 0.0 {
                    let bed_angle = bed_orientation_rad(bed_bbox);
                    let diff = (angle - bed_angle).abs();
                    let diff = diff.min(std::f32::consts::PI - diff);
                    if diff > self.cfg.pose_alignment_deg.to_radians() {
                        return (false, false);
                    }
                }
                return (true, false);
            }
            // Keypoints unavailable — fall through to aspect ratio.
        }

        // Fallback: aspect ratio
        let pw = e.bbox[2] - e.bbox[0];
        let ph = e.bbox[3] - e.bbox[1];
        if pw <= 0.0 || ph <= 0.0 {
            return (false, false);
        }
        let passed = pw / ph > self.cfg.aspect_ratio;
        // Mark as degraded if we landed here after failing pose.
        (passed, self.cfg.use_pose)
    }

    /// Hot‑reload thresholds without resetting the EMA state.
    pub(super) fn set_config(&mut self, cfg: PostureConfig) {
        self.cfg = cfg;
    }
}
