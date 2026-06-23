//! Pipeline configuration — deserializable from TOML.

use serde::{Deserialize, Deserializer, Serialize};
use std::ops::Deref;

/// Top-level pipeline configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Frame sources. Accepts both legacy `[source]` (single table)
    /// and `[[source]]` (array of tables) TOML forms.
    #[serde(default, rename = "source")]
    pub sources: SourceList,
    /// Model name, directory, precision.
    pub model: ModelConfig,
    /// Inference backend + device.
    pub inference: BackendConfig,
    /// Additional model branches fed by the same preprocessed tensor.
    #[serde(default)]
    pub branches: Vec<BranchConfig>,
    /// Preprocessing strategy.
    #[serde(default)]
    pub preprocess: PreprocessConfig,
    /// Postprocessing thresholds.
    #[serde(default)]
    pub postprocess: PostprocessConfig,
    /// Output options.
    #[serde(default)]
    pub output: OutputConfig,
    /// Entity tracker (Kalman smoothing, M‑de‑N persistence).
    #[serde(default)]
    pub tracker: TrackerConfig,
    /// Scene‑signal integrity (cardinality, POI lock, scene mode).
    #[serde(default)]
    pub scene_sync: SceneSyncConfig,
}

/// Ordered list of frame sources.
///
/// Deserializes from both legacy `[source]` (single table) and
/// `[[source]]` (array of tables) TOML forms.  Derefs to `[SourceConfig]`
/// so callers use `.first()`, `.len()`, `.is_empty()` as usual.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SourceList(Vec<SourceConfig>);

impl<'de> Deserialize<'de> for SourceList {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value: toml::Value = Deserialize::deserialize(d)?;
        match value {
            toml::Value::Array(arr) => arr
                .into_iter()
                .map(|v| SourceConfig::deserialize(v).map_err(serde::de::Error::custom))
                .collect::<Result<Vec<_>, _>>()
                .map(SourceList),
            _ => {
                let single = SourceConfig::deserialize(value).map_err(serde::de::Error::custom)?;
                Ok(SourceList(vec![single]))
            }
        }
    }
}

impl Deref for SourceList {
    type Target = [SourceConfig];
    fn deref(&self) -> &[SourceConfig] {
        &self.0
    }
}

/// Where frames come from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceConfig {
    /// Source identifier for multi-source pipelines (e.g. `"cam_north"`).
    /// Attached to every frame's metadata.
    #[serde(default)]
    pub id: Option<String>,
    /// Source type: "image", "directory", "video", "video-vaapi", "rtsp"
    #[serde(rename = "type")]
    pub source_type: String,
    /// Path to image, directory, or video file. Optional for RTSP sources.
    #[serde(default)]
    pub path: Option<String>,
    /// Per-source batch scheduling constraints.
    #[serde(default)]
    pub timing: Option<SourceTimingConfig>,
}

/// Per-source timing constraints for opportunistic batch scheduling.
///
/// When a frame from this source has waited longer than `max_latency_ms`
/// the batch is flushed immediately so realtime guarantees are met.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SourceTimingConfig {
    /// Maximum extra latency this source tolerates beyond its natural
    /// frame rate.  `None` means no deadline — the batch drains whenever
    /// convenient for throughput.
    #[serde(default)]
    pub max_latency_ms: Option<u64>,
}

/// Model selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Model name in the registry (e.g. "yolo11x-seg")
    pub name: String,
    /// Path to models directory.
    pub dir: String,
    /// Precision: "fp16" or "fp32"
    #[serde(default = "default_precision")]
    pub precision: String,
}

/// Inference backend + device selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendConfig {
    /// Backend: "openvino" (future: "onnx")
    #[serde(default = "default_backend")]
    pub backend: String,
    /// Device: "cpu", "gpu", "auto"
    #[serde(default = "default_device")]
    pub device: String,
    /// Batch configuration for multi-source pipelines.
    #[serde(default)]
    pub batch: Option<BatchConfig>,
}

/// Batched inference configuration.
///
/// When multiple sources feed frames faster than a single-source inference
/// cycle, the pipeline groups them into one GPU invocation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BatchConfig {
    /// Maximum frames in one batch. Caps GPU memory and protects
    /// realtime latency when a source comes back online after a stall.
    #[serde(default = "default_batch_max")]
    pub max_size: usize,
    /// Time in milliseconds to wait after the first frame for additional
    /// sources to produce their next frame.  The drain loop polls via
    /// `try_next_frame()` with 1 ms sleeps until the deadline.
    ///
    /// Zero (default) means drain only what is already available
    /// (NAPI-style, no waiting).
    #[serde(default)]
    pub timeout_ms: u64,
    /// When `true`, the pipeline selects a batch model variant
    /// (`{model_name}-batch{max_size}`) from the registry.  When
    /// `false` (default), frames are collected but inferred
    /// sequentially with the base model — better for integrated GPUs
    /// like Iris Xe where batch models don't scale.
    #[serde(default)]
    pub gpu_batch: bool,
}

fn default_batch_max() -> usize {
    8
}

/// Additional model branch sharing the primary ROI and tensor.
///
/// Each branch has independent model version, precision, backend, device and
/// postprocess thresholds. The shared-preprocess path only requires that the
/// branch model input size matches the primary model input size.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchConfig {
    /// Stable identifier used in logs and JSON (e.g. `"pose"`).
    pub id: String,
    /// Model selection for this branch.
    pub model: ModelConfig,
    /// Backend and device for this branch.
    pub inference: BackendConfig,
    /// Independent postprocessing thresholds.
    #[serde(default)]
    pub postprocess: PostprocessConfig,
}

/// Preprocessing strategy.
///
/// Resizing is always letterbox + normalize in Rust (see `mana-preprocess`);
/// the only configurable knob today is an optional pre-letterbox crop.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreprocessConfig {
    /// Optional centred crop applied before letterbox.
    #[serde(default)]
    pub crop: Option<CropConfig>,

    /// When `true`, crop the largest centred 1:1 square from the image BEFORE
    /// letterboxing.  Because the crop is square and the model input is square,
    /// letterbox reduces to a plain resize (zero padding).  This eliminates
    /// gray bars and dedicates all pixels to image content.  DETR-family models
    /// (``format = "detr"``) expect this; YOLO models can use either mode.
    #[serde(default)]
    pub square_crop: bool,

    /// Horizontal offset for the square crop in pixels.
    ///
    /// Positive values shift the crop to the right; negative values shift left.
    /// The crop is clamped so it never exceeds image bounds.
    /// Default is `0` (centred).
    #[serde(default)]
    pub square_crop_offset_x: i32,

    /// Vertical offset for the square crop in pixels.
    ///
    /// Positive values shift the crop down; negative values shift up.
    /// The crop is clamped so it never exceeds image bounds.
    /// Default is `0` (centred).
    #[serde(default)]
    pub square_crop_offset_y: i32,
}

/// Centred crop applied before letterbox/resize.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CropConfig {
    /// Aspect ratio as `[width, height]`. E.g. `[1, 1]` for a square crop.
    /// The largest centred rectangle with this aspect ratio is used.
    pub aspect: [u32; 2],

    /// Horizontal offset in pixels.
    ///
    /// Positive = right, negative = left.
    /// Clamped so the crop stays within image bounds.
    #[serde(default)]
    pub offset_x: i32,

    /// Vertical offset in pixels.
    ///
    /// Positive = down, negative = up.
    /// Clamped so the crop stays within image bounds.
    #[serde(default)]
    pub offset_y: i32,
}

/// Entity tracker configuration.
///
/// Controls the Kalman filter, IoU‑based association, M‑de‑N
/// persistence, and garbage collection.
///
/// The tracker runs after postprocessing and before the bus: it
/// smooths bounding boxes, assigns persistent track ids, and publishes
/// the consolidated carrier signal.  Every field has sensible defaults.

pub use crate::tracker::TrackerConfig;
pub use crate::scene_sync::SceneSyncConfig;

/// Postprocessing thresholds.
///
/// Every numeric filter below is an `Option`.  When a field is `None`
/// (either omitted from the `[postprocess]` TOML section or explicitly
/// absent), its filter is **disabled** — the corresponding check becomes
/// a no‑op and does not discard any detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostprocessConfig {
    /// Confidence threshold (0.0–1.0).
    /// Detections whose score is ≤ this value are discarded at the
    /// detection‑head stage, before any mask processing.
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// IoU threshold for NMS (0.0–1.0).  Used by the YOLO head path
    /// only; the DETR path does not run NMS.
    #[serde(default = "default_iou")]
    pub iou: f32,
    /// Maximum detections per image **after** confidence filtering.
    #[serde(default = "default_max_det")]
    pub max_det: usize,
    /// Minimum foreground pixels for a connected component in a
    /// segmentation mask (inference‑space pixels).
    ///
    /// Components smaller than this area are discarded before contour
    /// extraction.  **Omit this key** (or set it to `null` / remove it)
    /// to disable the area filter entirely.
    #[serde(default)]
    pub min_component_area: Option<u64>,
    /// Minimum width **and** minimum height (original‑image pixels) for
    /// a polygon's tight bounding box.  Both dimensions must be below
    /// the threshold simultaneously for the polygon to be discarded.
    ///
    /// **Omit this key** to disable the bbox‑dimension filter entirely.
    #[serde(default)]
    pub min_bbox_dim: Option<f32>,
    /// Minimum keypoint findable confidence (0.0–1.0).
    /// Keypoints whose findable score is below this threshold are
    /// zeroed out (position set to (0,0), confidence to 0).
    ///
    /// **Omit this key** to keep all keypoints regardless of confidence.
    #[serde(default)]
    pub keypoint_confidence: Option<f32>,
    /// Minimum keypoint visibility score (0.0–1.0).
    /// Only effective for DETR-family models (which provide the `visible`
    /// channel).  Keypoints whose visibility is below this threshold are
    /// zeroed out.
    ///
    /// **Omit this key** to disable the visibility filter.
    #[serde(default)]
    pub keypoint_visibility: Option<f32>,
    /// Class IDs to keep (allowlist).  All other classes are discarded.
    ///
    /// **Omit this key** to keep all classes.
    #[serde(default)]
    pub classes: Option<Vec<usize>>,
}

/// Output options.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OutputConfig {
    /// Save annotated frames.
    #[serde(default)]
    pub save: bool,
    /// Save JSON annotations.
    #[serde(default)]
    pub save_json: bool,
    /// Save intermediate mask bitmaps as PNG for visual debugging (segment task).
    #[serde(default)]
    pub debug_masks: bool,
    /// When set, save only every Nth frame (1 = every frame, same as unchecked).
    #[serde(default)]
    pub save_every_n: Option<u32>,
    /// When true, save only when `diag_flags` bitmap changes (e.g. POI lock/unlock).
    /// Falls back to `save_every_n` if `diag_flags` is not set by the engine.
    #[serde(default)]
    pub save_on_state_change: bool,
    /// Output base directory.
    #[serde(default = "default_output_dir")]
    pub dir: String,
    /// Draw polygon outlines (segment task).
    #[serde(default = "default_draw_polygons")]
    pub draw_polygons: bool,
}

fn default_precision() -> String {
    "fp16".into()
}

fn default_backend() -> String {
    "openvino".into()
}

fn default_device() -> String {
    "cpu".into()
}

fn default_confidence() -> f32 {
    0.25
}

fn default_iou() -> f32 {
    0.7
}

fn default_max_det() -> usize {
    300
}

fn default_output_dir() -> String {
    "outputs/run".into()
}

fn default_draw_polygons() -> bool {
    true
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            confidence: default_confidence(),
            iou: default_iou(),
            max_det: default_max_det(),
            min_component_area: None,
            min_bbox_dim: None,
            keypoint_confidence: None,
            keypoint_visibility: None,
            classes: None,
        }
    }
}

impl PipelineConfig {
    /// Load and parse a TOML file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, mana_core::ManaError> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| mana_core::ManaError::io(format!("read {path:?}: {e}")))?;
        toml::from_str(&content)
            .map_err(|e| mana_core::ManaError::config(format!("parse {path:?}: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_shared_input_branch() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "segment"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "gpu"

            [[branches]]
            id = "pose"

            [branches.model]
            name = "yolo11s-pose"
            dir = "models"
            precision = "fp16"

            [branches.inference]
            backend = "openvino"
            device = "cpu"
            "#,
        )
        .unwrap();

        assert_eq!(config.branches.len(), 1);
        assert_eq!(config.branches[0].id, "pose");
        assert_eq!(config.inference.device, "gpu");
        assert_eq!(config.branches[0].model.name, "yolo11s-pose");
        assert_eq!(config.branches[0].model.precision, "fp16");
        assert_eq!(config.branches[0].inference.backend, "openvino");
        assert_eq!(config.branches[0].inference.device, "cpu");
    }

    #[test]
    fn parses_postprocess_class_filter() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [postprocess]
            classes = [0, 1, 3]
            "#,
        )
        .unwrap();

        let cls = config.postprocess.classes.unwrap();
        assert_eq!(cls, vec![0usize, 1, 3]);
    }

    #[test]
    fn postprocess_defaults_to_none() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"
            "#,
        )
        .unwrap();

        assert!(config.postprocess.confidence > 0.0); // derived default
        assert!(config.postprocess.iou > 0.0); // derived default
        assert!(config.postprocess.classes.is_none());
        assert!(config.postprocess.min_component_area.is_none());
        assert!(config.postprocess.min_bbox_dim.is_none());
        assert!(config.postprocess.keypoint_confidence.is_none());
        assert!(config.postprocess.keypoint_visibility.is_none());
    }

    #[test]
    fn parses_keypoint_thresholds() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "pose-model"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [postprocess]
            keypoint_confidence = 0.5
            keypoint_visibility = 0.3
            "#,
        )
        .unwrap();

        assert_eq!(config.postprocess.keypoint_confidence, Some(0.5));
        assert_eq!(config.postprocess.keypoint_visibility, Some(0.3));
    }

    #[test]
    fn postprocess_empty_classes_is_valid() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [postprocess]
            classes = []
            "#,
        )
        .unwrap();

        assert_eq!(
            config.postprocess.classes,
            Some(Vec::new()),
            "empty classes list must deserialize"
        );
    }

    #[test]
    fn tracker_defaults_are_sensible() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"
            "#,
        )
        .unwrap();

        let t = &config.tracker;
        assert!((t.confidence_floor - 0.25).abs() < 0.01);
        assert!((t.iou_threshold - 0.2).abs() < 0.01);
        assert_eq!(t.confirm_window, 5);
        assert_eq!(t.confirm_min_present, 3);
        assert_eq!(t.confirm_max_misses, 2);
        assert_eq!(t.max_age_frames, 30);
        assert!((t.keypoint_ema_tau_ms - 300.0).abs() < 0.01);
        assert!((t.contour_epsilon - 2.0).abs() < 0.01);
        assert!((t.contour_bbox_stability_iou - 0.7).abs() < 0.01);
        assert!((t.confidence_ema_tau_ms - 500.0).abs() < 0.01);
    }

    #[test]
    fn parses_tracker_overrides() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [tracker]
            confidence_floor = 0.4
            iou_threshold = 0.3
            confirm_window = 7
            max_age_frames = 60
            keypoint_ema_tau_ms = 150.0
            contour_epsilon = 3.0
            contour_bbox_stability_iou = 0.85
            confidence_ema_tau_ms = 200.0
            "#,
        )
        .unwrap();

        let t = &config.tracker;
        assert!((t.confidence_floor - 0.4).abs() < 0.01);
        assert!((t.iou_threshold - 0.3).abs() < 0.01);
        assert_eq!(t.confirm_window, 7);
        assert_eq!(t.max_age_frames, 60);
        // Unspecified keys keep defaults
        assert_eq!(t.confirm_min_present, 3);
        assert!((t.dist_threshold - 1.5).abs() < 0.01);
        // New fields
        assert!((t.keypoint_ema_tau_ms - 150.0).abs() < 0.01);
        assert!((t.contour_epsilon - 3.0).abs() < 0.01);
        assert!((t.contour_bbox_stability_iou - 0.85).abs() < 0.01);
        assert!((t.confidence_ema_tau_ms - 200.0).abs() < 0.01);
    }

    #[test]
    fn tracker_auto_profile_defaults_to_false() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"
            "#,
        )
        .unwrap();

        assert!(!config.tracker.auto_profile);
        assert_eq!(config.tracker.profile_hysteresis, 4);
    }

    #[test]
    fn tracker_auto_profile_with_hysteresis() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [tracker]
            auto_profile = true
            profile_hysteresis = 6
            "#,
        )
        .unwrap();

        assert!(config.tracker.auto_profile);
        assert_eq!(config.tracker.profile_hysteresis, 6);
    }

    #[test]
    fn parses_per_profile_toml_overrides() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [tracker]
            auto_profile = true

            [tracker.profiles.static]
            keypoint_ema_tau_ms = 500.0
            confidence_ema_tau_ms = 800.0
            contour_bbox_stability_iou = 0.85

            [tracker.profiles.dynamic]
            keypoint_ema_tau_ms = 150.0
            process_noise = 180.0
            "#,
        )
        .unwrap();

        assert!(config.tracker.auto_profile);
        let static_profile = config.tracker.profiles.get("static").unwrap();
        assert_eq!(static_profile.keypoint_ema_tau_ms, Some(500.0));
        assert_eq!(static_profile.confidence_ema_tau_ms, Some(800.0));
        assert_eq!(static_profile.contour_bbox_stability_iou, Some(0.85));
        assert_eq!(static_profile.process_noise, None); // not set → None → inherit from defaults

        let dyn_profile = config.tracker.profiles.get("dynamic").unwrap();
        assert_eq!(dyn_profile.keypoint_ema_tau_ms, Some(150.0));
        assert_eq!(dyn_profile.process_noise, Some(180.0));
        assert_eq!(dyn_profile.confidence_ema_tau_ms, None); // not set
    }

    #[test]
    fn parses_stream_profile_assignments() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "yolo"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "cpu"

            [tracker]
            auto_profile = true

            [tracker.streams]
            "cam_north" = "static"
            "hallway" = "dynamic"
            "#,
        )
        .unwrap();

        assert_eq!(config.tracker.streams.get("cam_north").unwrap(), "static");
        assert_eq!(config.tracker.streams.get("hallway").unwrap(), "dynamic");
        assert!(config.tracker.streams.get("unknown_cam").is_none());
    }
}
