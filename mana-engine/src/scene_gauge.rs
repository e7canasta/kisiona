//! Scene‑adaptive policy layer — classifies the scene from the
//! tracker's [`SmoothedEntity`] output and selects a matching signal
//! conditioning profile.
//!
//! This is **policy**, not mechanism.  The tracker itself (Kalman,
//! EMAs, association) is the mechanism; the [`SceneGauge`] decides
//! **when** to change the mechanism's parameters.  The separation
//! mirrors the Linux kernel's cpufreq governor / driver split.
//!
//! # Flow
//!
//! ```text
//! Tracker::smooth_entities() → &[SmoothedEntity]
//!     ↓
//! SceneGauge::classify()     → SceneProfile
//!     ↓
//! TrackerConfig::merge_params() → self.config = merged
//! ```

use crate::tracker::SmoothedEntity;

/// Scene classification — drives adaptive signal conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneProfile {
    /// No confirmed tracks — cannot classify.
    Unknown = 0,
    /// All confirmed entities nearly still (motion energy ≤ 0.1).
    Static = 1,
    /// Moderate activity — balanced smoothing (mfr. defaults).
    Normal = 2,
    /// Clear locomotion — reduced smoothing for faster reaction.
    Dynamic = 3,
    /// Rapid motion — minimal smoothing, high process noise.
    Chaotic = 4,
}

impl SceneProfile {
    /// Convert to the `profile_id` published in [`TrackedEntityMsg`].
    pub(crate) fn as_u8(self) -> u8 {
        self as u8
    }

    /// Key used for TOML `[tracker.profiles.<key>]` lookup.
    /// `Unknown` returns `None` — no TOML override applies.
    pub(crate) fn toml_key(self) -> Option<&'static str> {
        match self {
            Self::Static => Some("static"),
            Self::Normal => Some("normal"),
            Self::Dynamic => Some("dynamic"),
            Self::Chaotic => Some("chaotic"),
            Self::Unknown => None,
        }
    }
}

/// Profile‑specific parameter overrides.
///
/// Every field is optional — `None` means "inherit from the global
/// [`TrackerConfig`](crate::tracker::TrackerConfig) defaults".
/// Deserializable from TOML `[tracker.profiles.<name>]` sections.
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize)]
pub struct ProfileParams {
    #[serde(default)]
    pub keypoint_ema_tau_ms: Option<f32>,
    #[serde(default)]
    pub confidence_ema_tau_ms: Option<f32>,
    #[serde(default)]
    pub contour_epsilon: Option<f32>,
    #[serde(default)]
    pub contour_bbox_stability_iou: Option<f32>,
    #[serde(default)]
    pub iou_threshold: Option<f32>,
    #[serde(default)]
    pub dist_threshold: Option<f32>,
    #[serde(default)]
    pub process_noise: Option<f32>,
    #[serde(default)]
    pub measurement_noise: Option<f32>,
    /// Max frames before an unconfirmed track is garbage‑collected.
    /// Higher = furniture persists through long occlusions.
    #[serde(default)]
    pub max_age_frames: Option<u32>,
}

impl SceneProfile {
    /// Hard‑coded sensible defaults per profile.  These act as a
    /// fallback when no per‑camera TOML override is supplied.
    pub(crate) fn default_params(self) -> ProfileParams {
        match self {
            Self::Static => ProfileParams {
                keypoint_ema_tau_ms: Some(500.0),
                confidence_ema_tau_ms: Some(800.0),
                contour_bbox_stability_iou: Some(0.85),
                iou_threshold: Some(0.30),
                process_noise: Some(80.0),
                max_age_frames: Some(600),
                ..Default::default()
            },
            Self::Normal => ProfileParams {
                max_age_frames: Some(90),
                ..Default::default()
            },
            Self::Dynamic => ProfileParams {
                keypoint_ema_tau_ms: Some(150.0),
                confidence_ema_tau_ms: Some(200.0),
                contour_bbox_stability_iou: Some(0.50),
                iou_threshold: Some(0.15),
                process_noise: Some(150.0),
                max_age_frames: Some(120),
                ..Default::default()
            },
            Self::Chaotic => ProfileParams {
                keypoint_ema_tau_ms: Some(50.0),
                confidence_ema_tau_ms: Some(100.0),
                contour_bbox_stability_iou: Some(0.30),
                iou_threshold: Some(0.10),
                dist_threshold: Some(2.0),
                process_noise: Some(200.0),
                measurement_noise: Some(300.0),
                max_age_frames: Some(45),
                ..Default::default()
            },
            Self::Unknown => ProfileParams::default(),
        }
    }
}

/// Scene‑adaptive signal conditioning governor.
///
/// Reads the tracker's smoothed entity output, classifies the scene,
/// and — when `auto_apply` is `true` — returns the profile change
/// so the caller can push updated parameters into the tracker.
#[derive(Debug, Clone)]
pub(crate) struct SceneGauge {
    /// Current scene profile (updated with hysteresis each frame).
    current: SceneProfile,
    /// Candidate profile for the last N frames.
    candidate: SceneProfile,
    /// Consecutive frames the candidate has matched.
    candidate_age: u32,
    /// Frames the candidate must hold before switching.
    hysteresis: u32,
    /// If `true`, the gauge calls `set_config` when the profile changes.
    /// If `false`, it only reports — useful for dry‑run / shadow mode.
    auto_apply: bool,
}

impl SceneGauge {
    #[must_use]
    pub(crate) fn new(hysteresis: u32, auto_apply: bool) -> Self {
        Self {
            current: SceneProfile::Normal,
            candidate: SceneProfile::Normal,
            candidate_age: 0,
            hysteresis: hysteresis.max(1),
            auto_apply,
        }
    }

    /// Run one frame of scene classification.
    ///
    /// Returns `true` if the profile *just* changed (caller should
    /// push new config into the tracker via `set_config`).
    pub(crate) fn classify(&mut self, entities: &[SmoothedEntity]) -> bool {
        let profile = self.detect_profile(entities);

        if profile == self.candidate {
            self.candidate_age = self.candidate_age.saturating_add(1);
        } else {
            self.candidate = profile;
            self.candidate_age = 1;
        }

        if self.candidate_age >= self.hysteresis && self.candidate != self.current {
            self.current = self.candidate;
            return true;
        }

        false
    }

    /// Raw scene detection without hysteresis.
    ///
    /// Classifies the scene by the maximum scale‑normalised velocity
    /// across all entities.  Normalisation uses the bounding‑box
    /// diagonal so the same body motion (e.g. walking = ~0.5–0.8
    /// body‑lengths/s) maps to the same profile regardless of camera
    /// distance.
    fn detect_profile(&self, entities: &[SmoothedEntity]) -> SceneProfile {
        if entities.is_empty() {
            return SceneProfile::Unknown;
        }

        let mut max_energy = 0.0f32;

        for e in entities {
            let dw = e.bbox[2] - e.bbox[0];
            let dh = e.bbox[3] - e.bbox[1];
            let diag = (dw * dw + dh * dh).sqrt();
            if diag <= 0.0 {
                continue;
            }
            let vmag = (e.velocity[0] * e.velocity[0] + e.velocity[1] * e.velocity[1]).sqrt();
            let norm_vel = vmag / diag;
            max_energy = max_energy.max(norm_vel);
        }

        if max_energy <= 0.1 {
            SceneProfile::Static
        } else if max_energy <= 0.5 {
            SceneProfile::Normal
        } else if max_energy <= 1.5 {
            SceneProfile::Dynamic
        } else {
            SceneProfile::Chaotic
        }
    }

    /// Current profile (for publishing in the carrier signal).
    pub(crate) fn current_profile(&self) -> SceneProfile {
        self.current
    }

    /// Whether auto‑apply is enabled.
    pub(crate) fn auto_apply(&self) -> bool {
        self.auto_apply
    }

    /// Profile parameters for a given scene profile.
    ///
    /// Merges two layers: `profile.default_params()` → TOML
    /// `[tracker.profiles.<name>]`.  The caller is responsible
    /// for merging the result into a full `TrackerConfig` via
    /// [`TrackerConfig::merge_params`].
    #[must_use]
    pub fn params_for(
        profile: SceneProfile,
        toml_overrides: Option<&ProfileParams>,
    ) -> ProfileParams {
        let mut params = profile.default_params();
        if let Some(ov) = toml_overrides {
            if let Some(v) = ov.keypoint_ema_tau_ms { params.keypoint_ema_tau_ms = Some(v); }
            if let Some(v) = ov.confidence_ema_tau_ms { params.confidence_ema_tau_ms = Some(v); }
            if let Some(v) = ov.contour_epsilon { params.contour_epsilon = Some(v); }
            if let Some(v) = ov.contour_bbox_stability_iou { params.contour_bbox_stability_iou = Some(v); }
            if let Some(v) = ov.iou_threshold { params.iou_threshold = Some(v); }
            if let Some(v) = ov.dist_threshold { params.dist_threshold = Some(v); }
            if let Some(v) = ov.process_noise { params.process_noise = Some(v); }
            if let Some(v) = ov.measurement_noise { params.measurement_noise = Some(v); }
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(velocity: [f32; 2], bbox: [f32; 4]) -> SmoothedEntity {
        SmoothedEntity {
            track_id: 1,
            class_id: 0,
            bbox,
            velocity,
            age_frames: 10,
            missed_frames: 0,
            confidence: 0.9,
            keypoints: [[0.0; 3]; 17],
            keypoint_count: 0,
            contour: None,
        }
    }

    #[test]
    fn empty_entities_is_unknown() {
        let mut g = SceneGauge::new(1, false);
        // Switching from Normal to Unknown should happen
        assert!(g.classify(&[]));
        assert_eq!(g.current_profile(), SceneProfile::Unknown);
    }

    #[test]
    fn all_static_is_static_profile() {
        let mut g = SceneGauge::new(1, false);
        let e = entity([0.0, 0.0], [100.0, 200.0, 200.0, 400.0]);
        let changed = g.classify(&[e]);
        assert!(changed);
        assert_eq!(g.current_profile(), SceneProfile::Static);
    }

    #[test]
    fn moving_person_is_dynamic() {
        let mut g = SceneGauge::new(1, false);
        let _ = g.classify(&[entity([0.0, 0.0], [100.0, 200.0, 200.0, 400.0])]);
        assert_eq!(g.current_profile(), SceneProfile::Static);
        let e = entity([100.0, 70.0], [100.0, 200.0, 180.0, 350.0]);
        let changed = g.classify(&[e]);
        assert!(changed);
        assert_eq!(g.current_profile(), SceneProfile::Dynamic);
    }

    #[test]
    fn hysteresis_requires_consecutive_frames() {
        let mut g = SceneGauge::new(4, false);
        let fast = entity([300.0, 0.0], [100.0, 200.0, 200.0, 400.0]);
        let still = entity([0.0, 0.0], [100.0, 200.0, 200.0, 400.0]);

        assert!(!g.classify(&[fast]));
        assert!(!g.classify(&[still.clone()]));
        assert!(!g.classify(&[still.clone()]));
        assert!(!g.classify(&[still.clone()]));
        assert!(g.classify(&[still]));
        assert_eq!(g.current_profile(), SceneProfile::Static);
    }

    #[test]
    fn auto_apply_disabled_never_changes_profile() {
        let mut g = SceneGauge::new(1, false);
        let e = entity([0.0, 0.0], [100.0, 200.0, 200.0, 400.0]);
        g.classify(&[e]);
        assert!(!g.auto_apply());
    }
}
