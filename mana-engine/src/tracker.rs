//! Object tracker — associates raw detections across frames,
//! smooths bounding boxes via a Kalman filter, and confirms
//! persistent entities via M‑de‑N frame‑counter windows.
//!
//! This is the **mechanism** layer.  Policy (thresholds, class‑
//! level distinctions, what counts as "confirmed") comes from
//! [`TrackerConfig`].
//!
//! # Design (Torvalds‑grade)
//!
//! - `Vec<Track>` with linear scan, not `HashMap`.  At N ≤ 10 the
//!   O(n) scan is faster than hashing and has better cache locality.
//! - Killed tracks are removed eagerly via `retain()` — no unbounded
//!   growth.
//! - `ConfidenceGate` runs **before** Kalman so garbage is never fed
//!   to the filter.

use mana_signal::{
    alpha_for_rate_ms, bbox_iou, bbox_iou_xyxy, polygon_area, simplify_polyline,
    BboxKalman, ConfirmCounter, ConfidenceGate, Ema, KalmanConfig,
};
use mana_core::Results;
use crate::scene_gauge::{ProfileParams, SceneGauge};
use std::collections::HashMap;

/// Per‑class tracking thresholds — mechanism, not policy.
///
/// Directly deserializable from TOML `[tracker]`.  Every field has
/// a sensible default suitable for 1–4 fps geriatric room monitoring.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct TrackerConfig {
    /// Minimum detector confidence to consider a detection for tracking.
    #[serde(default = "default_confidence")]
    pub confidence_floor: f32,
    /// IoU above this threshold → detection belongs to the same entity.
    #[serde(default = "default_iou")]
    pub iou_threshold: f32,
    /// Normalised centroid‑distance fallback threshold
    /// (`distance / bbox_diagonal`).
    #[serde(default = "default_dist")]
    pub dist_threshold: f32,
    /// Kalman process‑noise (px²).
    #[serde(default = "default_process_noise")]
    pub process_noise: f32,
    /// Kalman measurement‑noise (px²).
    #[serde(default = "default_measurement_noise")]
    pub measurement_noise: f32,
    /// Initial state uncertainty.
    #[serde(default = "default_initial_uncertainty")]
    pub initial_uncertainty: f32,
    /// Velocity decay.
    #[serde(default = "default_velocity_decay")]
    pub velocity_decay: f32,
    /// M‑de‑N window size.
    #[serde(default = "default_confirm_window")]
    pub confirm_window: u32,
    /// Minimum positive observations within the window.
    #[serde(default = "default_confirm_min_present")]
    pub confirm_min_present: u32,
    /// Consecutive misses after which a confirmed track becomes unconfirmed.
    #[serde(default = "default_confirm_max_misses")]
    pub confirm_max_misses: u32,
    /// Maximum age in frames before an unconfirmed track is garbage‑collected.
    #[serde(default = "default_max_age")]
    pub max_age_frames: u32,
    /// Keypoint EMA time constant in milliseconds.  0 = passthrough (raw).
    #[serde(default = "default_kpt_ema_tau")]
    pub keypoint_ema_tau_ms: f32,
    /// RDP simplification epsilon in pixels for contour polygon.
    #[serde(default = "default_contour_epsilon")]
    pub contour_epsilon: f32,
    /// Minimum IoU between the track's Kalman bbox and the
    /// canonical contour's snapshot bbox to consider them "the same
    /// place".  Values below this trigger a canonical reset.
    #[serde(default = "default_contour_stability_iou")]
    pub contour_bbox_stability_iou: f32,
    /// Confidence EMA time constant in milliseconds.  0 = passthrough.
    #[serde(default = "default_confidence_ema_tau")]
    pub confidence_ema_tau_ms: f32,
    /// When `true`, the [`SceneGauge`] auto‑selects a signal
    /// conditioning profile based on observed scene motion and
    /// pushes new parameters via [`set_config`](Tracker::set_config).
    #[serde(default)]
    pub auto_profile: bool,
    /// Consecutive frames the candidate profile must hold before
    /// the gauge switches (hysteresis).  Default: 4.
    #[serde(default = "default_profile_hysteresis")]
    pub profile_hysteresis: u32,
    /// Per‑profile overrides from `[tracker.profiles.<name>]` TOML
    /// sections.  Keys are profile names (`"static"`, `"dynamic"`, …).
    /// Values override the hard‑coded defaults in
    /// [`SceneProfile::default_params`].
    #[serde(default)]
    pub profiles: HashMap<String, ProfileParams>,
    /// Per‑stream profile assignments from `[tracker.streams]`.
    /// Keys are `source_id` values, values are profile names.
    /// When set, the `SceneGauge` uses the assigned profile
    /// instead of auto‑classifying the scene.
    #[serde(default)]
    pub streams: HashMap<String, String>,
    /// Class index for beds in the model's label set.  Used
    /// by the cardinality guard (`retain()`) to prevent bed
    /// tracks from being garbage‑collected while persons are
    /// present.  Propagated from `[scene_sync].bed_class` by
    /// the builder.
    #[serde(default = "default_bed_class")]
    pub bed_class: u16,
}

fn default_confidence() -> f32 { 0.25 }
fn default_iou() -> f32 { 0.2 }
fn default_dist() -> f32 { 1.5 }
fn default_process_noise() -> f32 { 100.0 }
fn default_measurement_noise() -> f32 { 500.0 }
fn default_initial_uncertainty() -> f32 { 0.5 }
fn default_velocity_decay() -> f32 { 2.0 }
fn default_confirm_window() -> u32 { 5 }
fn default_confirm_min_present() -> u32 { 3 }
fn default_confirm_max_misses() -> u32 { 2 }
fn default_max_age() -> u32 { 30 }
fn default_kpt_ema_tau() -> f32 { 300.0 }
fn default_contour_epsilon() -> f32 { 2.0 }
fn default_contour_stability_iou() -> f32 { 0.7 }
fn default_confidence_ema_tau() -> f32 { 500.0 }
fn default_profile_hysteresis() -> u32 { 4 }
fn default_bed_class() -> u16 { 1 }

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            confidence_floor: default_confidence(),
            iou_threshold: default_iou(),
            dist_threshold: default_dist(),
            process_noise: default_process_noise(),
            measurement_noise: default_measurement_noise(),
            initial_uncertainty: default_initial_uncertainty(),
            velocity_decay: default_velocity_decay(),
            confirm_window: default_confirm_window(),
            confirm_min_present: default_confirm_min_present(),
            confirm_max_misses: default_confirm_max_misses(),
            max_age_frames: default_max_age(),
            keypoint_ema_tau_ms: default_kpt_ema_tau(),
            contour_epsilon: default_contour_epsilon(),
            contour_bbox_stability_iou: default_contour_stability_iou(),
            confidence_ema_tau_ms: default_confidence_ema_tau(),
            auto_profile: false,
            profile_hysteresis: default_profile_hysteresis(),
            profiles: HashMap::new(),
            streams: HashMap::new(),
            bed_class: default_bed_class(),
        }
    }
}

impl TrackerConfig {
    #[must_use]
    pub fn kalman_config(&self) -> KalmanConfig {
        KalmanConfig::new(
            self.process_noise,
            self.measurement_noise,
            self.initial_uncertainty,
            self.velocity_decay,
        )
    }

    /// Merge a [`ProfileParams`] override over this base config,
    /// returning a new config with overridden fields.  Fields not set
    /// in `overrides` keep their current values.
    #[must_use]
    pub fn merge_params(&self, overrides: &ProfileParams) -> TrackerConfig {
        TrackerConfig {
            keypoint_ema_tau_ms: overrides.keypoint_ema_tau_ms.unwrap_or(self.keypoint_ema_tau_ms),
            confidence_ema_tau_ms: overrides.confidence_ema_tau_ms.unwrap_or(self.confidence_ema_tau_ms),
            contour_epsilon: overrides.contour_epsilon.unwrap_or(self.contour_epsilon),
            contour_bbox_stability_iou: overrides.contour_bbox_stability_iou.unwrap_or(self.contour_bbox_stability_iou),
            iou_threshold: overrides.iou_threshold.unwrap_or(self.iou_threshold),
            dist_threshold: overrides.dist_threshold.unwrap_or(self.dist_threshold),
            process_noise: overrides.process_noise.unwrap_or(self.process_noise),
            measurement_noise: overrides.measurement_noise.unwrap_or(self.measurement_noise),
            max_age_frames: overrides.max_age_frames.unwrap_or(self.max_age_frames),
            ..self.clone()
        }
    }
}

/// A raw detection from the postprocessor — what the tracker receives
/// each frame.
#[derive(Debug, Clone, Copy)]
pub struct RawDetection {
    pub class_id: usize,
    pub confidence: f32,
    pub bbox: [f32; 4], // xyxy
}

/// Per‑keypoint (x, y, conf) EMA state — 17 COCO‑17 keypoints,
/// each with three independent EMA filters.
///
/// Seeded lazily: `seeded = false` until the first keypoint observation.
/// After that, every frame feeds raw detector values through the EMA
/// and returns smoothed `[[x, y, conf]; 17]`.
#[derive(Clone)]
struct KeypointSmoother {
    emas: [[Ema; 3]; 17],
    alpha: f32,
    seeded: bool,
}

impl KeypointSmoother {
    fn new() -> Self {
        Self {
            emas: [[Ema::new(0.3); 3]; 17],
            alpha: 0.3,
            seeded: false,
        }
    }

    fn is_seeded(&self) -> bool {
        self.seeded
    }

    fn seed(&mut self, raw: &[f32], step: usize, nkp: usize, tau_ms: f32, dt: f32) -> [[f32; 3]; 17] {
        let alpha = alpha_for_rate_ms(tau_ms, dt);
        self.alpha = alpha;
        let mut out = [[0.0f32; 3]; 17];
        for k in 0..nkp.min(17) {
            let off = k * step;
            let x = raw.get(off).copied().unwrap_or(0.0);
            let y = raw.get(off + 1).copied().unwrap_or(0.0);
            let c = raw.get(off + 2).copied().unwrap_or(0.0);
            self.emas[k][0] = Ema::new_seeded(alpha, x);
            self.emas[k][1] = Ema::new_seeded(alpha, y);
            self.emas[k][2] = Ema::new_seeded(alpha, c);
            out[k] = [x, y, c];
        }
        self.seeded = true;
        out
    }

    fn smooth(&mut self, raw: &[f32], step: usize, nkp: usize, tau_ms: f32, dt: f32) -> [[f32; 3]; 17] {
        let alpha = alpha_for_rate_ms(tau_ms, dt);
        let alpha_changed = (self.alpha - alpha).abs() > f32::EPSILON;
        if alpha_changed {
            for k in 0..nkp.min(17) {
                for d in 0..3 {
                    self.emas[k][d].set_alpha(alpha);
                }
            }
            self.alpha = alpha;
        }

        let mut out = [[0.0f32; 3]; 17];
        for k in 0..nkp.min(17) {
            let off = k * step;
            for d in 0..3 {
                let raw_val = raw.get(off + d).copied().unwrap_or(0.0);
                out[k][d] = self.emas[k][d].update(raw_val);
            }
        }
        out
    }
}

/// Storage for the "best polygon ever seen" for a static object.
///
/// For static classes (bed, chair, wheelchair) the contour is not
/// published per-frame but as the canonical maximum-area observation,
/// reset only when the Kalman bbox moves significantly.
#[derive(Debug, Clone)]
struct CanonicalContour {
    points: [[f32; 2]; 48],
    point_count: u8,
    area: f32,
    bbox_snapshot: [f32; 4],
}

/// Named container for a canonical contour — eliminates the
/// anonymous `([[f32; 2]; 48], u8)` tuple.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContourData {
    pub points: [[f32; 2]; 48],
    pub count: u8,
}

/// Fully‑resolved entity ready for wire translation.
///
/// This is the boundary between the **tracker bounded context**
/// (smoothing, persistence, gating) and the **wire translation
/// layer** ([`perception_bridge`](crate::perception_bridge)).
/// The bridge never sees raw detections, EMAs, or canonical gates —
/// it only converts `SmoothedEntity → TrackedEntity`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SmoothedEntity {
    pub track_id: u64,
    pub class_id: u16,
    pub bbox: [f32; 4],
    pub velocity: [f32; 2],
    pub age_frames: u32,
    pub missed_frames: u32,
    pub confidence: f32,
    pub keypoints: [[f32; 3]; 17],
    pub keypoint_count: u8,
    pub contour: Option<ContourData>,
}

/// Per‑entity tracker state.
pub(crate) struct Track {
    id: u64,
    class_id: usize,
    kalman: BboxKalman,
    confirm: ConfirmCounter,
    gate: ConfidenceGate,
    age_frames: u32,
    missed_frames: u32,
    /// Detection index from the current frame (if matched).
    matched_idx: Option<usize>,
    /// Per-keypoint EMA state — seeded on first keypoint observation.
    kpt_smoother: KeypointSmoother,
    /// Best contour ever observed for this track (gate: bbox stability).
    canonical_contour: Option<CanonicalContour>,
    /// Smoothed confidence via EMA.
    confidence_ema: Ema,
}

/// The tracker — accumulates entity state across frames.
pub(crate) struct Tracker {
    tracks: Vec<Track>,
    next_id: u64,
    config: TrackerConfig,
    last_update: Option<std::time::Instant>,
    last_dt: f32,
    smoothed: Vec<SmoothedEntity>,
    gauge: SceneGauge,
}

impl Tracker {
    #[must_use]
    pub fn new(config: TrackerConfig) -> Self {
        let auto = config.auto_profile;
        let hysteresis = config.profile_hysteresis.max(1);
        Self {
            tracks: Vec::with_capacity(16),
            next_id: 1,
            config,
            last_update: None,
            last_dt: 0.5,
            smoothed: Vec::with_capacity(16),
            gauge: SceneGauge::new(hysteresis, auto),
        }
    }

    /// Feed one frame of detections.  Associates with existing tracks,
    /// updates Kalman filters, creates new tracks, coasts unmatched ones,
    /// and garbage‑collects stale tracks.
    ///
    /// `dt` is the time since the last update in seconds.  On the first
    /// call it is ignored (Kalman filters are seeded from the initial
    /// measurement).
    /// Feed one frame of detections using wall‑clock dt.
    pub fn update(&mut self, detections: &[RawDetection]) {
        let now = std::time::Instant::now();
        let dt = self
            .last_update
            .map(|prev| now.duration_since(prev).as_secs_f32())
            .unwrap_or(0.5);
        self.last_update = Some(now);
        self.update_with_dt(detections, dt);
    }

    /// Feed one frame of detections with explicit `dt` in seconds.
    pub fn update_with_dt(&mut self, detections: &[RawDetection], dt: f32) {
        let mut matched_det = vec![false; detections.len()];

        // ── Predict all tracks forward ─────────────────────────
        for track in &mut self.tracks {
            track.kalman.predict(dt);
            track.matched_idx = None;
        }

        // ── Associate: for each track, find best-matching detection ──
        for ti in 0..self.tracks.len() {
            let (px, py, pw, ph) = self.tracks[ti].kalman.bbox();
            let pdiag = pw.hypot(ph);

            let mut best_idx: Option<usize> = None;
            let mut best_score = 0.0f32;

            for (di, det) in detections.iter().enumerate() {
                if matched_det[di] {
                    continue;
                }
                if self.tracks[ti].class_id != det.class_id {
                    continue;
                }
                let iou = bbox_iou(px, py, pw, ph, det.bbox[0], det.bbox[1], det.bbox[2], det.bbox[3]);
                let score = if iou > 0.0 {
                    iou
                } else {
                    let cx = px + pw / 2.0;
                    let cy = py + ph / 2.0;
                    let mx = det.bbox[0] + (det.bbox[2] - det.bbox[0]) / 2.0;
                    let my = det.bbox[1] + (det.bbox[3] - det.bbox[1]) / 2.0;
                    let dist = ((cx - mx) * (cx - mx) + (cy - my) * (cy - my)).sqrt();
                    let norm_dist = dist / pdiag.max(1.0);
                    if norm_dist < self.config.dist_threshold {
                        1.0 - norm_dist
                    } else {
                        0.0
                    }
                };
                if score > best_score {
                    best_score = score;
                    best_idx = Some(di);
                }
            }

            let matched = best_score > self.config.iou_threshold;
            if matched {
                if let Some(di) = best_idx {
                    matched_det[di] = true;
                    self.tracks[ti].matched_idx = Some(di);
                }
            }
        }

        // ── Update matched tracks, coast unmatched ─────────────
        for ti in 0..self.tracks.len() {
            let track = &mut self.tracks[ti];

            if let Some(di) = track.matched_idx {
                let det = &detections[di];

                let passed_gate = track.gate.filter(dt, det.confidence).is_some();
                if passed_gate {
                    track.kalman.update(det.bbox[0], det.bbox[1], det.bbox[2], det.bbox[3]);
                    track.confirm.observe(true);
                    track.missed_frames = 0;
                } else {
                    track.kalman.coast(dt);
                    track.confirm.observe(false);
                    track.missed_frames = track.missed_frames.saturating_add(1);
                }
            } else {
                track.kalman.coast(dt);
                track.confirm.observe(false);
                track.missed_frames = track.missed_frames.saturating_add(1);
            }

            track.age_frames = track.age_frames.saturating_add(1);
        }

        // ── Create new tracks for unmatched detections ─────────
        for (di, det) in detections.iter().enumerate() {
            if matched_det[di] {
                continue;
            }
            if det.confidence < self.config.confidence_floor {
                continue;
            }
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            let mut confirm = ConfirmCounter::new(
                self.config.confirm_window,
                self.config.confirm_min_present,
                self.config.confirm_max_misses,
            );
            confirm.observe(true); // first observation

            self.tracks.push(Track {
                id,
                class_id: det.class_id,
                kalman: BboxKalman::new(
                    self.config.kalman_config(),
                    det.bbox[0],
                    det.bbox[1],
                    det.bbox[2],
                    det.bbox[3],
                ),
                confirm,
                gate: ConfidenceGate::new(self.config.confidence_floor),
                age_frames: 1,
                missed_frames: 0,
                matched_idx: Some(di),
                kpt_smoother: KeypointSmoother::new(),
                canonical_contour: None,
                confidence_ema: Ema::new_seeded(0.3, det.confidence),
            });
        }

        // ── Garbage‑collect stale tracks ───────────────────────
        let has_confirmed_person = self.tracks.iter().any(|t| {
            t.class_id == 0 && t.confirm.is_confirmed()
        });
        self.tracks.retain(|t| {
            if t.confirm.is_confirmed() || t.age_frames < self.config.max_age_frames {
                return true;
            }
            // Bed cardinality invariant: never drop the bed if
            // persons are present (bed is occluded, not absent).
            t.class_id == self.config.bed_class as usize && has_confirmed_person
        });

        self.last_dt = dt;
    }

    /// All currently confirmed tracks (immutable).
    #[cfg(test)]
    pub fn confirmed(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|t| t.confirm.is_confirmed())
    }

    /// All currently confirmed tracks (mutable — for keypoint/contour smoothing).
    pub(crate) fn confirmed_mut(&mut self) -> impl Iterator<Item = &mut Track> {
        self.tracks
            .iter_mut()
            .filter(|t| t.confirm.is_confirmed())
    }

    /// Wall-clock seconds since last `update()` call.
    #[allow(dead_code)] // used in tests; in prod accessed directly in smooth_entities
    pub(crate) fn last_dt(&self) -> f32 {
        self.last_dt
    }

    /// Read the current configuration.
    #[allow(dead_code)] // used via direct field access in smooth_entities
    pub(crate) fn config(&self) -> &TrackerConfig {
        &self.config
    }

    /// Run all smoothing stages for confirmed tracks and cache the
    /// results as [`SmoothedEntity`]s.  Call once per frame between
    /// [`update`](Self::update) and the bridge.
    ///
    /// This is where keypoint EMA, confidence EMA, and canonical
    /// contour gating live — the bridge never touches raw detector
    /// output.
    pub(crate) fn smooth_entities(&mut self, results: &Results) {
        let dt = self.last_dt;
        let frame_w = results.orig_shape.w;
        let frame_h = results.orig_shape.h;
        let conf_tau = self.config.confidence_ema_tau_ms;
        let kpt_tau = self.config.keypoint_ema_tau_ms;
        let ctr_epsilon = self.config.contour_epsilon;
        let ctr_stability = self.config.contour_bbox_stability_iou;

        let mut entities: Vec<SmoothedEntity> = Vec::with_capacity(self.tracks.len());

        for track in self.confirmed_mut() {
            let track_class = track.class_id();
            let bbox = track.bbox_clamped(frame_w, frame_h);

            let confidence = match track
                .matched_idx()
                .and_then(|di| {
                    results.boxes.as_ref().and_then(|b| {
                        if di < b.len() { Some(b.conf()[di]) } else { None }
                    })
                }) {
                Some(raw) => track.smooth_confidence(raw, conf_tau, dt),
                None => track.smoothed_confidence(),
            };

            let (keypoints, kpt_count) = track
                .matched_idx()
                .and_then(|di| {
                    results.keypoints.as_ref().and_then(|kpts| {
                        if di >= kpts.len() {
                            return None;
                        }
                        let row = kpts.data.row(di);
                        let nk = kpts.num_keypoints.min(17);
                        let step = kpts.dim_per_kpt;
                        let raw = row.as_slice().unwrap_or(&[]);
                        let arr = if track.has_kpt_state() {
                            track.smooth_keypoints(raw, step, nk, kpt_tau, dt)
                        } else {
                            track.seed_keypoints(raw, step, nk, kpt_tau, dt)
                        };
                        Some((arr, nk as u8))
                    })
                })
                .unwrap_or(([[0.0f32; 3]; 17], 0));

            let contour = results
                .polygons
                .as_ref()
                .and_then(|polys| {
                    let best = polys
                        .items
                        .iter()
                        .filter(|p| p.class == track_class)
                        .max_by(|a, b| {
                            let ba: [f32; 4] = [a.bbox.x1, a.bbox.y1, a.bbox.x2, a.bbox.y2];
                            let bb: [f32; 4] = [b.bbox.x1, b.bbox.y1, b.bbox.x2, b.bbox.y2];
                            bbox_iou_xyxy(&bbox, &ba)
                                .total_cmp(&bbox_iou_xyxy(&bbox, &bb))
                        });
                    if let Some(poly) = best {
                        let simplified = simplify_polyline(&poly.points, ctr_epsilon);
                        track.update_canonical_contour(&simplified, bbox, ctr_stability);
                    }
                    track.canonical_contour()
                });

            entities.push(SmoothedEntity {
                track_id: track.id(),
                class_id: track_class as u16,
                bbox,
                velocity: [track.vx(), track.vy()],
                age_frames: track.age_frames(),
                missed_frames: track.missed_frames(),
                confidence,
                keypoints,
                keypoint_count: kpt_count,
                contour,
            });
        }

        self.smoothed = entities;
    }

    /// Immutable slice of the last [`smooth_entities`](Self::smooth_entities) output.
    pub(crate) fn smoothed_entities(&self) -> &[SmoothedEntity] {
        &self.smoothed
    }

    /// Classify the current scene from the cached smoothed entities
    /// and, if `auto_profile` is enabled and the profile just changed,
    /// push new parameters into the tracker via [`set_config`](Self::set_config).
    ///
    /// Returns the current profile id for the bridge to publish.
    pub(crate) fn update_profile(&mut self) -> u8 {
        let changed = self.gauge.classify(&self.smoothed);
        if changed && self.gauge.auto_apply() {
            let profile = self.gauge.current_profile();
            let toml_override = profile
                .toml_key()
                .and_then(|key| self.config.profiles.get(key));
            let overrides = SceneGauge::params_for(profile, toml_override);
            let merged = self.config.merge_params(&overrides);
            self.config = merged;
        }
        self.gauge.current_profile().as_u8()
    }

    /// All tracks (including unconfirmed), for debugging.
    #[allow(dead_code)]
    pub fn all(&self) -> &[Track] {
        &self.tracks
    }

    /// Number of active tracks.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    /// Replace the tracker configuration without resetting track
    /// identities.  Kalman parameters affect the next measurement.
    pub fn set_config(&mut self, config: TrackerConfig) {
        self.config = config;
    }
}

impl Track {
    pub fn id(&self) -> u64 { self.id }
    pub fn class_id(&self) -> usize { self.class_id }
    pub fn bbox(&self) -> (f32, f32, f32, f32) { self.kalman.bbox() }
    pub fn vx(&self) -> f32 { self.kalman.vx() }
    pub fn vy(&self) -> f32 { self.kalman.vy() }
    pub fn age_frames(&self) -> u32 { self.age_frames }
    pub fn missed_frames(&self) -> u32 { self.missed_frames }
    pub fn is_confirmed(&self) -> bool { self.confirm.is_confirmed() }
    pub fn matched_idx(&self) -> Option<usize> { self.matched_idx }

    /// Whether this track has seeded keypoint EMA state.
    pub(crate) fn has_kpt_state(&self) -> bool {
        self.kpt_smoother.is_seeded()
    }

    /// Seed keypoint EMA filters from the first raw observation.
    /// Returns the raw values as `[[x, y, conf]; 17]`.
    ///
    /// `raw` is the flat row from `ndarray`, `step` is `dim_per_kpt`
    /// (usually 3 or 4), `nkp` is the number of keypoints in the model.
    pub(crate) fn seed_keypoints(
        &mut self,
        raw: &[f32],
        step: usize,
        nkp: usize,
        tau_ms: f32,
        dt: f32,
    ) -> [[f32; 3]; 17] {
        self.kpt_smoother.seed(raw, step, nkp, tau_ms, dt)
    }

    /// Smooth the raw keypoint row through per-keypoint EMAs.
    /// Returns `[[x, y, conf]; 17]` — caller converts to `KptWire`.
    ///
    /// # Panics
    /// Panics if `has_kpt_state()` is false. Call `seed_keypoints` first.
    pub(crate) fn smooth_keypoints(
        &mut self,
        raw: &[f32],
        step: usize,
        nkp: usize,
        tau_ms: f32,
        dt: f32,
    ) -> [[f32; 3]; 17] {
        self.kpt_smoother.smooth(raw, step, nkp, tau_ms, dt)
    }

    /// Update the confidence EMA and return the smoothed value.
    pub(crate) fn smooth_confidence(&mut self, raw: f32, tau_ms: f32, dt: f32) -> f32 {
        let alpha = alpha_for_rate_ms(tau_ms, dt);
        self.confidence_ema.set_alpha(alpha);
        self.confidence_ema.update(raw)
    }

    /// Current smoothed confidence.
    pub(crate) fn smoothed_confidence(&self) -> f32 {
        self.confidence_ema.value()
    }

    /// Whether this track holds a canonical contour.
    pub(crate) fn has_canonical_contour(&self) -> bool {
        self.canonical_contour.is_some()
    }

    /// The canonical contour as a named [`ContourData`] struct.
    pub(crate) fn canonical_contour(&self) -> Option<ContourData> {
        self.canonical_contour.as_ref().map(|c| ContourData {
            points: c.points,
            count: c.point_count,
        })
    }

    /// Feed a raw polygon to the canonical contour gate.
    ///
    /// If the bbox hasn't moved (IoU ≥ stability threshold) and the new
    /// area is larger, the canonical contour is replaced.  If the bbox
    /// moved, the canonical is reset and re-seeded from this polygon.
    ///
    /// `raw_points` should already be RDP-simplified.
    pub(crate) fn update_canonical_contour(
        &mut self,
        raw_points: &[(f32, f32)],
        track_bbox: [f32; 4],
        stability_iou: f32,
    ) {
        if raw_points.len() < 3 {
            return;
        }

        let area = polygon_area(raw_points);
        let mut points = [[0.0f32; 2]; 48];
        let n = raw_points.len().min(48);
        for (i, &(x, y)) in raw_points.iter().take(n).enumerate() {
            points[i] = [x, y];
        }

        let should_replace = match &self.canonical_contour {
            None => true,
            Some(ref c) => {
                let iou = bbox_iou_xyxy(&track_bbox, &c.bbox_snapshot);
                if iou < stability_iou {
                    true
                } else {
                    area > c.area
                }
            }
        };

        if should_replace {
            self.canonical_contour = Some(CanonicalContour {
                points,
                point_count: n as u8,
                area,
                bbox_snapshot: track_bbox,
            });
        }
    }

    /// Clamp bbox to image bounds. Returns `[x1, y1, x2, y2]` in image coords.
    pub fn bbox_clamped(&self, frame_w: u32, frame_h: u32) -> [f32; 4] {
        let (x1, y1, x2, y2) = self.bbox();
        [
            x1.max(0.0).min(frame_w as f32),
            y1.max(0.0).min(frame_h as f32),
            x2.max(0.0).min(frame_w as f32),
            y2.max(0.0).min(frame_h as f32),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TrackerConfig {
        TrackerConfig {
            confidence_floor: 0.3,
            iou_threshold: 0.2,
            dist_threshold: 1.5,
            ..Default::default()
        }
    }

    #[test]
    fn single_detection_creates_track() {
        let mut tracker = Tracker::new(config());
        let dets = &[RawDetection {
            class_id: 0,
            confidence: 0.9,
            bbox: [100.0, 200.0, 160.0, 350.0],
        }];
        tracker.update_with_dt(dets, 0.5);
        assert_eq!(tracker.len(), 1);
    }

    #[test]
    fn track_persists_across_static_frames() {
        let mut tracker = Tracker::new(config());
        // Feed the same detection repeatedly until confirmed
        for _ in 0..6 {
            tracker.update_with_dt(
                &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] }],
                0.5,
            );
        }
        let confirmed: Vec<_> = tracker.confirmed().collect();
        assert!(!confirmed.is_empty(), "track should be confirmed after 6 frames");
        let id = confirmed[0].id();
        // One more frame
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] }],
            0.5,
        );
        let confirmed: Vec<_> = tracker.confirmed().collect();
        assert_eq!(confirmed[0].id(), id, "track id should persist");
    }

    #[test]
    fn bbox_is_smoothed_for_moving_entity() {
        let mut tracker = Tracker::new(config());
        // First frame at origin
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [0.0, 0.0, 50.0, 80.0] }],
            0.5,
        );
        // Rapidly confirm
        for _ in 0..5 {
            tracker.update_with_dt(
                &[RawDetection { class_id: 0, confidence: 0.9, bbox: [0.0, 0.0, 50.0, 80.0] }],
                0.5,
            );
        }
        // Now jump to new position
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [10.0, 10.0, 60.0, 90.0] }],
            0.5,
        );
        let confirmed: Vec<_> = tracker.confirmed().collect();
        let (x, y, _w, _h) = confirmed[0].bbox();
        // Smoothed position should be between 0 and 10, not raw 10
        assert!(x > 0.0 && x < 10.0, "bbox should be smoothed, got x={x}");
        assert!(y > 0.0 && y < 10.0, "bbox should be smoothed, got y={y}");
    }

    #[test]
    fn low_confidence_detections_do_not_create_tracks() {
        let mut tracker = Tracker::new(config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.1, bbox: [0.0; 4] }],
            0.5,
        );
        assert_eq!(tracker.len(), 0);
    }

    #[test]
    fn two_distinct_entities_get_different_ids() {
        let mut tracker = Tracker::new(config());
        let dets = &[
            RawDetection { class_id: 0, confidence: 0.9, bbox: [0.0, 0.0, 50.0, 80.0] },
            RawDetection { class_id: 0, confidence: 0.9, bbox: [200.0, 200.0, 250.0, 280.0] },
        ];
        for _ in 0..6 {
            tracker.update_with_dt(dets, 0.5);
        }
        let confirmed: Vec<_> = tracker.confirmed().collect();
        assert_eq!(confirmed.len(), 2, "should have two confirmed entities");
        assert_ne!(confirmed[0].id(), confirmed[1].id(), "ids must differ");
    }

    #[test]
    fn coast_keeps_track_alive_without_detection() {
        let mut tracker = Tracker::new(config());
        // Confirm a track
        for _ in 0..6 {
            tracker.update_with_dt(
                &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] }],
                0.5,
            );
        }
        let id = tracker.confirmed().next().unwrap().id();
        // One frame without detection — coast should keep it alive
        tracker.update_with_dt(&[], 0.5);
        let confirmed: Vec<_> = tracker.confirmed().collect();
        assert!(!confirmed.is_empty(), "coast should keep confirmed track alive");
        assert_eq!(confirmed[0].id(), id);
    }

    #[test]
    fn stale_unconfirmed_tracks_are_collected() {
        let mut tracker = Tracker::new(TrackerConfig {
            max_age_frames: 3,
            ..config()
        });
        // One detection creates a track but it's not confirmed
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [0.0; 4] }],
            0.5,
        );
        assert_eq!(tracker.len(), 1);
        // No more matches — after max_age_frames, the track should be removed
        for _ in 0..4 {
            tracker.update_with_dt(&[], 0.5);
        }
        assert_eq!(tracker.len(), 0, "stale track should be garbage-collected");
    }

    // ── Keypoint smoothing ──────────────────────────────────────

    fn quick_config() -> TrackerConfig {
        TrackerConfig {
            confidence_floor: 0.3,
            iou_threshold: 0.2,
            dist_threshold: 1.5,
            confirm_window: 1,
            confirm_min_present: 1,
            confirm_max_misses: 1,
            ..Default::default()
        }
    }

    #[test]
    fn keypoint_ema_seeds_and_smooths() {
        let mut tracker = Tracker::new(quick_config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] }],
            0.5,
        );
        assert!(tracker.len() > 0, "should have at least one track");

        // Simulate keypoint row with 2 keypoints, dim_per_kpt=3
        let raw: &[f32] = &[10.0, 20.0, 0.9, 30.0, 40.0, 0.8];
        let dt = tracker.last_dt();

        // Seed
        let mut track = tracker.confirmed_mut().next().unwrap();
        assert!(!track.has_kpt_state());
        track.seed_keypoints(raw, 3, 2, 300.0, dt);
        assert!(track.has_kpt_state());

        // Smooth with same values
        let smoothed = track.smooth_keypoints(raw, 3, 2, 300.0, dt);
        assert!((smoothed[0][0] - 10.0).abs() < 1.0, "smoothing should converge near 10.0");
        assert!((smoothed[0][1] - 20.0).abs() < 1.0);

        // Smooth converges toward constant
        for _ in 0..20 {
            track.smooth_keypoints(raw, 3, 2, 300.0, dt);
        }
        let converged = track.smooth_keypoints(raw, 3, 2, 300.0, dt);
        assert!((converged[0][0] - 10.0).abs() < 0.1, "should converge after many iterations");
    }

    #[test]
    fn keypoint_ema_tau_zero_is_passthrough() {
        let mut tracker = Tracker::new(quick_config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [0.0; 4] }],
            0.5,
        );
        let dt = tracker.last_dt();

        let raw: &[f32] = &[100.0, 200.0, 0.95, 300.0, 400.0, 0.85];
        let mut track = tracker.confirmed_mut().next().unwrap();
        track.seed_keypoints(raw, 3, 2, 0.0, dt); // tau=0 → passthrough
        let smoothed = track.smooth_keypoints(&[150.0, 250.0, 0.5, 350.0, 450.0, 0.4], 3, 2, 0.0, dt);
        // alpha=1.0 → output = raw input
        assert!((smoothed[0][0] - 150.0).abs() < 0.01);
        assert!((smoothed[0][1] - 250.0).abs() < 0.01);
        assert!((smoothed[0][2] - 0.5).abs() < 0.01);
    }

    // ── Canonical contour ───────────────────────────────────────

    #[test]
    fn canonical_contour_seeds_and_takes_larger() {
        let mut tracker = Tracker::new(quick_config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 200.0, 400.0] }],
            0.5,
        );

        let mut track = tracker.confirmed_mut().next().unwrap();
        let bbox = [100.0f32, 200.0, 200.0, 400.0];

        // First polygon — seeds canonical
        let poly1: Vec<(f32, f32)> = vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)];
        track.update_canonical_contour(&poly1, bbox, 0.7);
        assert!(track.has_canonical_contour());
        let c1 = track.canonical_contour().unwrap();
        assert_eq!(c1.count, 4);
        assert!((c1.points[0][0] - 0.0).abs() < 0.01 && (c1.points[0][1] - 0.0).abs() < 0.01);
        let _area1 = polygon_area(&poly1);

        // Larger polygon with same bbox — canonical replaced
        let poly2: Vec<(f32, f32)> = vec![(0.0, 0.0), (100.0, 0.0), (100.0, 200.0), (0.0, 200.0)];
        track.update_canonical_contour(&poly2, bbox, 0.7);
        let area2 = polygon_area(&poly2);
        let c2 = track.canonical_contour().unwrap();
        assert_eq!(c2.count, 4);
        let canon_area = polygon_area(
            &c2.points[..c2.count as usize]
                .iter()
                .map(|p| (p[0], p[1]))
                .collect::<Vec<_>>(),
        );
        assert!((canon_area - area2).abs() < 1.0);
    }

    #[test]
    fn canonical_contour_ignores_smaller_with_stable_bbox() {
        let mut tracker = Tracker::new(quick_config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 200.0, 400.0] }],
            0.5,
        );

        let mut track = tracker.confirmed_mut().next().unwrap();
        let bbox = [100.0f32, 200.0, 200.0, 400.0];

        // Seed with large polygon
        let large: Vec<(f32, f32)> = vec![(0.0, 0.0), (100.0, 0.0), (100.0, 200.0), (0.0, 200.0)];
        track.update_canonical_contour(&large, bbox, 0.7);
        let area_large = polygon_area(&large);

        // Smaller polygon (overlap scenario) — canonical unchanged
        let small: Vec<(f32, f32)> = vec![(10.0, 10.0), (90.0, 10.0), (90.0, 50.0)];
        track.update_canonical_contour(&small, bbox, 0.7);
        let c = track.canonical_contour().unwrap();
        // Verify area stayed at the large polygon's value
        let canon_area = polygon_area(
            &c.points[..c.count as usize]
                .iter()
                .map(|p| (p[0], p[1]))
                .collect::<Vec<_>>(),
        );
        assert!((canon_area - area_large).abs() < 1.0);
    }

    #[test]
    fn canonical_contour_resets_when_bbox_moves() {
        let mut tracker = Tracker::new(quick_config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 200.0, 400.0] }],
            0.5,
        );

        let mut track = tracker.confirmed_mut().next().unwrap();

        // Seed canonical at position A
        let poly_at_a: Vec<(f32, f32)> = vec![(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)];
        track.update_canonical_contour(&poly_at_a, [100.0, 200.0, 200.0, 400.0], 0.7);
        let c1 = track.canonical_contour().unwrap();
        assert!((c1.points[0][0] - 0.0).abs() < 0.01);

        // Move to position B (bbox far away — IoU < 0.7)
        let poly_at_b: Vec<(f32, f32)> = vec![(500.0, 500.0), (600.0, 500.0), (600.0, 600.0)];
        track.update_canonical_contour(&poly_at_b, [500.0, 500.0, 600.0, 600.0], 0.7);
        let c2 = track.canonical_contour().unwrap();
        assert!((c2.points[0][0] - 500.0).abs() < 0.01, "canonical should reset to new position");
    }

    // ── Confidence EMA ──────────────────────────────────────────

    #[test]
    fn confidence_ema_smooths_toward_constant() {
        let mut tracker = Tracker::new(quick_config());
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.9, bbox: [0.0; 4] }],
            0.5,
        );
        let dt = tracker.last_dt();

        let mut track = tracker.confirmed_mut().next().unwrap();

        // First smooth_confidence returns near the seeded value (0.9)
        let initial = track.smooth_confidence(0.85, 500.0, dt);
        assert!(initial > 0.8, "initial confidence should not diverge far");

        // Many iterations toward constant 0.85
        for _ in 0..50 {
            track.smooth_confidence(0.85, 500.0, dt);
        }
        let converged = track.smoothed_confidence();
        assert!((converged - 0.85).abs() < 0.05, "confidence EMA should converge to constant");
    }
}
