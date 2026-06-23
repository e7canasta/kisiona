//! Model metadata extracted from OpenVINO IR metadata.yaml files.
//!
//! Enables automatic discovery of model task, class names, input size,
//! and other export-time parameters without user configuration.

use crate::dims::Dims;
use crate::task::Task;
use serde::{Deserialize, Serialize};

/// Recommended postprocessing thresholds bundled with a model.
///
/// Loaded from `<model_dir>/postprocess.yaml`.  Every field is `Option`
/// so a model can ship only the thresholds it cares about (e.g. a
/// keypoint model omits `min_component_area`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PostprocessDefaults {
    /// Detection confidence threshold (0.0–1.0).
    pub confidence: Option<f32>,
    /// IoU threshold for NMS (0.0–1.0).
    pub iou: Option<f32>,
    /// Maximum detections per frame.
    pub max_det: Option<usize>,
    /// Mask connected-component minimum area (inference-space pixels).
    pub min_component_area: Option<u64>,
    /// Polygon bounding-box minimum dimension (original-image pixels).
    pub min_bbox_dim: Option<f32>,
    /// Minimum keypoint findable confidence.
    pub keypoint_confidence: Option<f32>,
    /// Minimum keypoint visibility (DETR-family only).
    pub keypoint_visibility: Option<f32>,
    /// Class IDs to keep (allowlist).  None = keep all.
    pub classes: Option<Vec<usize>>,
}

impl PostprocessDefaults {
    /// Resolve a value: TOML override first, then model default.
    ///
    /// Returns `None` when neither source provides a value.
    fn pick<T>(toml: Option<T>, model: Option<T>) -> Option<T> {
        toml.or(model)
    }

    /// Merge model defaults with user overrides from `PostprocessConfig`.
    ///
    /// The caller passes the TOML fields as named arguments (avoiding a
    /// dependency on `mana-engine`'s `PostprocessConfig`).  Each field
    /// resolves to the TOML value if provided, falling back to the model
    /// default, then to a hard-coded sentinel.
    #[must_use]
    pub fn merge(
        &self,
        toml_confidence: f32,
        toml_iou: f32,
        toml_max_det: usize,
        toml_min_component_area: Option<u64>,
        toml_min_bbox_dim: Option<f32>,
        toml_keypoint_confidence: Option<f32>,
        toml_keypoint_visibility: Option<f32>,
        toml_classes: Option<Vec<usize>>,
    ) -> MergedPostprocess {
        MergedPostprocess {
            confidence: self.confidence.unwrap_or(toml_confidence),
            iou: self.iou.unwrap_or(toml_iou),
            max_det: self.max_det.unwrap_or(toml_max_det),
            min_component_area: Self::pick(toml_min_component_area, self.min_component_area),
            min_bbox_dim: Self::pick(toml_min_bbox_dim, self.min_bbox_dim),
            keypoint_confidence: Self::pick(toml_keypoint_confidence, self.keypoint_confidence)
                .unwrap_or(0.0),
            keypoint_visibility: Self::pick(toml_keypoint_visibility, self.keypoint_visibility)
                .unwrap_or(0.0),
            classes: Self::pick(toml_classes, self.classes.clone()),
        }
    }
}

/// Resolved postprocessing parameters after merging model defaults with
/// user overrides.
#[derive(Debug, Clone)]
pub struct MergedPostprocess {
    /// Detection confidence threshold.
    pub confidence: f32,
    /// IoU threshold for NMS.
    pub iou: f32,
    /// Maximum detections per frame.
    pub max_det: usize,
    /// Mask connected-component minimum area.
    pub min_component_area: Option<u64>,
    /// Polygon bbox minimum dimension.
    pub min_bbox_dim: Option<f32>,
    /// Minimum keypoint findable confidence (0.0 = disabled).
    pub keypoint_confidence: f32,
    /// Minimum keypoint visibility (0.0 = disabled).
    pub keypoint_visibility: f32,
    /// Class IDs to keep (allowlist).  None = keep all.
    pub classes: Option<Vec<usize>>,
}

/// Metadata extracted from an OpenVINO IR model's `metadata.yaml`.
///
/// Contains the model's task type, input dimensions, class name mapping,
/// and export parameters. Populated by [`from_yaml`](Self::from_yaml)
/// or constructed manually via [`new`](Self::new).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// YOLO task type (detect, segment, pose).
    pub task: Task,
    /// Expected input dimensions `(height, width)`.
    pub imgsz: Dims,
    /// Model stride (controls feature map grid size).
    pub stride: u32,
    /// Class ID → class name mapping. Index `i` gives the name for class `i`.
    /// Unknown classes fall back to `"object"`.
    pub names: Vec<String>,
    /// Model was exported with half-precision weights.
    pub half: bool,
    /// Model uses end-to-end (NMS-free) output format.
    pub end2end: bool,
    /// Pose keypoint dimensions `(num_keypoints, dims_per_kpt)`.
    /// `None` for non-pose tasks. COCO models use `(17, 3)`.
    pub kpt_shape: Option<(usize, usize)>,
    /// Number of mask coefficients in the output.
    /// Defaults to 32 (YOLO convention) when not specified in metadata.
    pub nm: usize,
    /// Output format family: `"yolo"` (default) or `"detr"`.
    /// Determines postprocessor selection and tensor layout.
    pub format: Option<String>,
    /// Human-readable model name (e.g. `"yolo11x-seg"`).
    pub model_name: String,
    /// Recommended postprocessing thresholds shipped with the model.
    /// Loaded from `<model_dir>/postprocess.yaml` alongside `metadata.yaml`.
    pub postprocess_defaults: Option<PostprocessDefaults>,
}

impl ModelMetadata {
    /// Create metadata manually with sensible defaults.
    ///
    /// Use [`from_yaml`](Self::from_yaml) for production metadata parsing.
    #[must_use]
    pub fn new(task: Task, imgsz: Dims) -> Self {
        Self {
            task,
            imgsz,
            stride: 32,
            names: vec!["object".to_string()],
            half: false,
            end2end: false,
            kpt_shape: None,
            nm: 32,
            format: None,
            model_name: String::new(),
            postprocess_defaults: None,
        }
    }

    /// Parse metadata from a `metadata.yaml` string (Ultralytics format).
    ///
    /// Only available with the `yaml` feature flag.
    ///
    /// The parser handles both `half` at top level and inside the `args`
    /// block (different Ultralytics versions place it in different locations).
    #[cfg(feature = "yaml")]
    pub fn from_yaml(yaml: &str) -> Result<Self, crate::error::ManaError> {
        use serde::Deserialize;

        #[derive(Deserialize)]
        struct YamlArgs {
            #[serde(default)]
            half: bool,
        }

        #[allow(dead_code)] // fields below are read by serde, not Rust code
        #[derive(Deserialize)]
        struct YamlMeta {
            task: Option<String>,
            imgsz: Option<Vec<u32>>,
            stride: Option<u32>,
            names: Option<std::collections::HashMap<usize, String>>,
            #[serde(default)]
            half: bool,
            #[serde(default)]
            end2end: bool,
            kpt_shape: Option<Vec<usize>>,
            #[serde(default)]
            nm: Option<usize>,
            #[serde(default)]
            format: Option<String>,
            #[serde(default)]
            args: Option<YamlArgs>,
            // Fields below are parsed only so serde doesn't reject third-party
            // metadata keys.  They carry no semantics for the engine.
            #[serde(default)]
            description: Option<String>,
            #[serde(default)]
            channels: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            batch: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            kpt_names: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            version: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            license: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            docs: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            author: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            date: Option<serde::de::IgnoredAny>,
        }

        let raw: YamlMeta = serde_yaml::from_str(yaml)
            .map_err(|e| crate::error::ManaError::Config(format!("invalid metadata yaml: {e}")))?;

        let task: Task = raw
            .task
            .as_deref()
            .unwrap_or("detect")
            .parse()
            .unwrap_or(Task::Detect);

        let imgsz: Dims = raw.imgsz.map_or(Dims::new(640, 640), |v| {
            Dims::new(
                v.first().copied().unwrap_or(640),
                v.get(1).copied().unwrap_or(640),
            )
        });

        let names_vec = {
            let m = raw.names.unwrap_or_default();
            if m.is_empty() {
                vec!["object".to_string()]
            } else {
                let max_idx = m.keys().max().copied().unwrap_or(0);
                let mut v = vec!["object".to_string(); max_idx + 1];
                for (k, name) in m {
                    v[k] = name;
                }
                v
            }
        };

        let kpt_shape = raw.kpt_shape.and_then(|v| {
            if v.len() >= 2 {
                Some((v[0], v[1]))
            } else {
                None
            }
        });

        let half = raw.half || raw.args.as_ref().is_some_and(|a| a.half);

        Ok(Self {
            task,
            imgsz,
            stride: raw.stride.unwrap_or(32),
            names: names_vec,
            half,
            end2end: raw.end2end,
            kpt_shape,
            nm: raw.nm.unwrap_or(32),
            format: raw.format,
            model_name: String::new(),
            postprocess_defaults: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_prefers_toml_when_present() {
        let defaults = PostprocessDefaults {
            confidence: Some(0.3),
            iou: None,
            max_det: None,
            min_component_area: None,
            min_bbox_dim: None,
            keypoint_confidence: Some(0.4),
            keypoint_visibility: None,
            classes: None,
        };
        let merged = defaults.merge(0.25, 0.7, 300, None, None, Some(0.5), Some(0.6), None);


        assert!((merged.confidence - 0.3).abs() < 1e-6); // model default, TOML not overridden
        assert!((merged.iou - 0.7).abs() < 1e-6); // TOML used since model has no iou default
        assert!((merged.keypoint_confidence - 0.5).abs() < 1e-6); // TOML overrides model 0.4
        assert!((merged.keypoint_visibility - 0.6).abs() < 1e-6); // TOML set, model had None
    }

    #[test]
    fn merge_falls_back_to_toml_when_model_empty() {
        let defaults = PostprocessDefaults::default();
        let merged = defaults.merge(0.5, 0.3, 100, None, None, None, None, None);


        assert!((merged.confidence - 0.5).abs() < 1e-6);
        assert!((merged.iou - 0.3).abs() < 1e-6);
        assert_eq!(merged.max_det, 100);
        assert!((merged.keypoint_confidence - 0.0).abs() < 1e-6);
        assert!((merged.keypoint_visibility - 0.0).abs() < 1e-6);
    }

    #[test]
    fn merge_keypoint_defaults_when_toml_absent() {
        let defaults = PostprocessDefaults {
            keypoint_confidence: Some(0.3),
            keypoint_visibility: Some(0.5),
            ..Default::default()
        };
        let merged = defaults.merge(0.25, 0.7, 300, None, None, None, None, None);


        assert!((merged.keypoint_confidence - 0.3).abs() < 1e-6);
        assert!((merged.keypoint_visibility - 0.5).abs() < 1e-6);
    }
}
