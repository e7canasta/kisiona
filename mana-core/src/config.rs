//! Inference configuration and hardware device selection.
//!
//! [`InferenceConfig`] uses a builder pattern for ergonomic construction.
//! [`NmsParams`] is a value object extracted for postprocess isolation.
//! [`Device`] maps directly to OpenVINO device strings and supports
//! compound modes for heterogeneous and multi-device execution.

use crate::metadata::ModelMetadata;
use serde::{Deserialize, Serialize};

/// Non-Maximum Suppression parameters.
///
/// Extracted from [`InferenceConfig`] so postprocessing doesn't depend
/// on the full inference config. Keeps bounded contexts clean.
#[derive(Debug, Clone, Copy)]
pub struct NmsParams {
    /// Minimum confidence score for detections (0.0–1.0).
    pub confidence_threshold: f32,
    /// IoU threshold for NMS (0.0–1.0). Lower = more suppression.
    pub iou_threshold: f32,
    /// Maximum number of detections to return per frame.
    pub max_det: usize,
}

impl Default for NmsParams {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.25,
            iou_threshold: 0.7,
            max_det: 300,
        }
    }
}

impl From<&InferenceConfig> for NmsParams {
    fn from(c: &InferenceConfig) -> Self {
        Self {
            confidence_threshold: c.confidence_threshold,
            iou_threshold: c.iou_threshold,
            max_det: c.max_det,
        }
    }
}

/// Configuration for YOLO inference.
///
/// Controls detection thresholds, input size, device selection, and
/// output saving behavior. Uses a builder pattern.
///
/// # Defaults
///
/// | Field | Default |
/// |-------|---------|
/// | `confidence_threshold` | 0.25 |
/// | `iou_threshold` | 0.7 |
/// | `max_det` | 300 |
/// | `imgsz` | model metadata (or 640) |
/// | `half` | model metadata (or false) |
/// | `device` | [`Device::Cpu`] |
/// | `save` | true |
/// | `save_json` | false |
///
/// # Example
///
/// ```
/// use mana_core::{InferenceConfig, Device};
///
/// let config = InferenceConfig::new()
///     .with_confidence(0.5)
///     .with_device(Device::Gpu)
///     .with_half(true);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    /// Minimum confidence score for detections (0.0–1.0).
    /// Boxes below this threshold are discarded before NMS.
    #[serde(default = "default_conf")]
    pub confidence_threshold: f32,
    /// `IoU` threshold for Non-Maximum Suppression (0.0–1.0).
    /// Lower values suppress more overlapping boxes.
    #[serde(default = "default_iou")]
    pub iou_threshold: f32,
    /// Maximum number of detections to return per image.
    #[serde(default = "default_max_det")]
    pub max_det: usize,
    /// Explicit input image size `(height, width)`.
    /// When `None`, the model's metadata size is used.
    pub imgsz: Option<(u32, u32)>,
    /// User-requested half-precision inference.
    /// Overrides model metadata when `true`. Use [`resolve_half`](Self::resolve_half)
    /// as the single source of truth for runtime precision.
    #[serde(default)]
    pub half: bool,
    /// Hardware device for inference.
    #[serde(default)]
    pub device: Device,
    /// Save annotated images to `runs/<task>/predict/`.
    #[serde(default)]
    pub save: bool,
    /// Save per-frame JSON annotation files alongside images.
    #[serde(default)]
    pub save_json: bool,
    /// When `true`, mask fragments that do not intersect any other
    /// detection's bounding box are discarded as isolated decoder noise.
    #[serde(default)]
    pub filter_isolated_fragments: bool,
}

fn default_conf() -> f32 {
    0.25
}
fn default_iou() -> f32 {
    0.7
}
fn default_max_det() -> usize {
    300
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.25,
            iou_threshold: 0.7,
            max_det: 300,
            imgsz: None,
            half: false,
            device: Device::default(),
            save: true,
            save_json: false,
            filter_isolated_fragments: false,
        }
    }
}

impl InferenceConfig {
    /// Create a new config with all defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a config seeded from NMS parameters.
    #[must_use]
    pub fn from_nms(nms: NmsParams) -> Self {
        Self {
            confidence_threshold: nms.confidence_threshold,
            iou_threshold: nms.iou_threshold,
            max_det: nms.max_det,
            ..Self::default()
        }
    }

    /// Set the confidence threshold.
    #[must_use]
    pub fn with_confidence(mut self, v: f32) -> Self {
        self.confidence_threshold = v;
        self
    }

    /// Set the IoU threshold for NMS.
    #[must_use]
    pub fn with_iou(mut self, v: f32) -> Self {
        self.iou_threshold = v;
        self
    }

    /// Set the maximum number of detections.
    #[must_use]
    pub fn with_max_det(mut self, v: usize) -> Self {
        self.max_det = v;
        self
    }

    /// Set the input image size.
    #[must_use]
    pub fn with_imgsz(mut self, h: u32, w: u32) -> Self {
        self.imgsz = Some((h, w));
        self
    }

    /// Enable or disable half-precision inference.
    #[must_use]
    pub fn with_half(mut self, v: bool) -> Self {
        self.half = v;
        self
    }

    /// Set the hardware device.
    #[must_use]
    pub fn with_device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }

    /// Enable or disable saving annotated images.
    #[must_use]
    pub fn with_save(mut self, v: bool) -> Self {
        self.save = v;
        self
    }

    /// Enable or disable JSON annotation export.
    #[must_use]
    pub fn with_save_json(mut self, v: bool) -> Self {
        self.save_json = v;
        self
    }

    /// Enable filtering of isolated mask fragments during segmentation.
    #[must_use]
    pub fn with_filter_isolated_fragments(mut self, v: bool) -> Self {
        self.filter_isolated_fragments = v;
        self
    }

    /// Resolve the effective half-precision setting.
    ///
    /// The model's metadata declares how it was exported; the user config
    /// can force FP16 on regardless. This is the single source of truth:
    ///
    /// ```text
    /// config.half || metadata.half
    /// ```
    ///
    /// Always use this method rather than reading either field directly.
    #[must_use]
    pub fn resolve_half(&self, metadata: &ModelMetadata) -> bool {
        self.half || metadata.half
    }
}

/// Hardware device for inference.
///
/// Maps directly to OpenVINO device strings. Supports simple devices
/// (`CPU`, `GPU`, `NPU`) and compound modes.
///
/// # Parsing
///
/// ```
/// use std::str::FromStr;
/// use mana_core::Device;
///
/// assert_eq!(Device::from_str("cpu").unwrap(), Device::Cpu);
/// assert_eq!(Device::from_str("gpu:1").unwrap(), Device::GpuId(1));
/// assert_eq!(Device::from_str("hetero:CPU,GPU").unwrap(),
///            Device::Hetero("CPU,GPU".into()));
/// ```
///
/// # OpenVINO mapping
///
/// | Variant | OV string | CLI shorthand |
/// |---------|-----------|---------------|
/// | [`Cpu`](Device::Cpu) | `CPU` | `cpu` |
/// | [`Gpu`](Device::Gpu) | `GPU` | `gpu` |
/// | [`GpuId(n)`](Device::GpuId) | `GPU` | `gpu:n` |
/// | [`Npu`](Device::Npu) | `NPU` | `npu` |
/// | [`Hetero(s)`](Device::Hetero) | `s` | `hetero:CPU,GPU` |
/// | [`Auto`](Device::Auto) | `AUTO` | `auto` |
/// | [`Multi(s)`](Device::Multi) | `s` | `multi:GPU,CPU` |
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum Device {
    /// CPU device.
    #[default]
    Cpu,
    /// Integrated or discrete GPU with automatic device index.
    Gpu,
    /// GPU with an explicit device index (e.g. `GPU.1`).
    GpuId(usize),
    /// Neural Processing Unit (Intel NPU / Meteor Lake).
    Npu,
    /// Heterogeneous execution: splits layers across specified devices.
    Hetero(String),
    /// Automatic device selection by the OpenVINO runtime.
    Auto,
    /// Multi-device execution with load balancing across specified devices.
    Multi(String),
}

impl Device {
    /// OpenVINO device string for `compile_model`.
    ///
    /// Compound devices (`Hetero`, `Auto`, `Multi`) return `"CPU"` here;
    /// use [`display_name`](Self::display_name) for the full string.
    pub fn to_openvino_str(&self) -> &str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu | Self::GpuId(_) => "GPU",
            Self::Npu => "NPU",
            Self::Hetero(_) | Self::Auto | Self::Multi(_) => "CPU",
        }
    }

    /// Full device string including compound specifiers.
    ///
    /// ```
    /// use mana_core::Device;
    /// assert_eq!(Device::Cpu.display_name(), "CPU");
    /// assert_eq!(Device::GpuId(1).display_name(), "GPU.1");
    /// assert_eq!(Device::Hetero("CPU,GPU".into()).display_name(), "HETERO:CPU,GPU");
    /// ```
    #[must_use]
    pub fn display_name(&self) -> String {
        match self {
            Self::Cpu => "CPU".into(),
            Self::Gpu => "GPU".into(),
            Self::GpuId(i) => format!("GPU.{i}"),
            Self::Npu => "NPU".into(),
            Self::Hetero(s) => format!("HETERO:{s}"),
            Self::Auto => "AUTO".into(),
            Self::Multi(s) => format!("MULTI:{s}"),
        }
    }

    /// Short label for JSON annotations and CLI output.
    #[must_use]
    pub fn short_name(&self) -> &str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu | Self::GpuId(_) => "GPU",
            Self::Npu => "NPU",
            Self::Hetero(_) => "HETERO",
            Self::Auto => "AUTO",
            Self::Multi(_) => "MULTI",
        }
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Gpu => write!(f, "gpu"),
            Self::GpuId(i) => write!(f, "gpu:{i}"),
            Self::Npu => write!(f, "npu"),
            Self::Hetero(s) => write!(f, "hetero:{s}"),
            Self::Auto => write!(f, "auto"),
            Self::Multi(s) => write!(f, "multi:{s}"),
        }
    }
}

impl std::str::FromStr for Device {
    type Err = String;

    /// Parse from CLI-style device strings.
    ///
    /// - `cpu`, `gpu`, `npu`, `auto`
    /// - `gpu:0`, `gpu:1`
    /// - `hetero:CPU,GPU`
    /// - `multi:GPU,CPU`
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let lower = s.to_lowercase();
        match lower.as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            "auto" => Ok(Self::Auto),
            other if other.starts_with("gpu:") => {
                let idx: usize = other[4..]
                    .parse()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?;
                Ok(Self::GpuId(idx))
            }
            other if other.starts_with("hetero:") => Ok(Self::Hetero(s[7..].to_string())),
            other if other.starts_with("multi:") => Ok(Self::Multi(s[6..].to_string())),
            _ => Err(format!("unknown device: {s}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dims;
    use std::str::FromStr;

    #[test]
    fn test_device_from_str() {
        assert_eq!(Device::from_str("cpu").unwrap().display_name(), "CPU");
        assert_eq!(Device::from_str("gpu").unwrap().display_name(), "GPU");
        assert_eq!(Device::from_str("gpu:1").unwrap().display_name(), "GPU.1");
        assert_eq!(Device::from_str("npu").unwrap().display_name(), "NPU");
        assert_eq!(
            Device::from_str("hetero:CPU,GPU").unwrap().display_name(),
            "HETERO:CPU,GPU"
        );
        assert!(Device::from_str("xbox").is_err());
    }

    #[test]
    fn test_config_defaults() {
        let c = InferenceConfig::default();
        assert!((c.confidence_threshold - 0.25).abs() < f32::EPSILON);
        assert!((c.iou_threshold - 0.7).abs() < f32::EPSILON);
        assert_eq!(c.max_det, 300);
        assert!(c.save);
        assert!(!c.save_json);
        assert!(!c.half);
        assert!(c.imgsz.is_none());
    }

    #[test]
    fn test_config_builder() {
        let c = InferenceConfig::new()
            .with_confidence(0.5)
            .with_iou(0.6)
            .with_imgsz(320, 320)
            .with_half(true)
            .with_device(Device::Npu);

        assert!((c.confidence_threshold - 0.5).abs() < f32::EPSILON);
        assert_eq!(c.imgsz, Some((320, 320)));
        assert!(c.half);
        assert_eq!(c.device.display_name(), "NPU");
    }

    #[test]
    fn test_resolve_half() {
        let meta_no = ModelMetadata::new(crate::Task::Detect, Dims::new(640, 640));
        let meta_yes = ModelMetadata {
            half: true,
            ..ModelMetadata::new(crate::Task::Detect, Dims::new(640, 640))
        };

        let config = InferenceConfig::default();
        assert!(!config.resolve_half(&meta_no));
        assert!(config.resolve_half(&meta_yes));

        let config_f16 = InferenceConfig::new().with_half(true);
        assert!(config_f16.resolve_half(&meta_no));
    }
}
