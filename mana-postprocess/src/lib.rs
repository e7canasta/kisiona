#![warn(missing_docs)]

//! Post-processing for YOLO model outputs.
//!
//! Dispatches by task type to extract bounding boxes, segmentation polygons,
//! and pose keypoints from raw model output tensors.  Uses per-class NMS
//! from `mana_geometry` and contour extraction from `mana_image`.

mod detect;
mod detr;
mod end2end;
mod extract;
mod mask;
mod pose;
mod segment;
mod shape;

use mana_core::results::Results;
use mana_core::task::Task;
use mana_core::Dims;
use mana_core::NmsParams;
use mana_geometry::Transform;
use std::path::PathBuf;
use std::sync::Arc;

pub use mask::{combine_proto_logits, decode_inference_mask, decode_original_mask, ProtoTensor, ProtoTensorOwned};

/// Public diagnostics surface — per-instance segmentation masks/contours for
/// debugging tools. Gated behind the `diagnostics` feature.
#[cfg(feature = "diagnostics")]
pub use mask::SegmentMaskDiagnostic;
#[cfg(feature = "diagnostics")]
pub use segment::postprocess_segment_with_diagnostics;

/// Coordinate and resolution context shared by mask-decoding operations.
///
/// Bundles the letterbox [`Transform`] and inference-space dimensions into a
/// single `Copy` value object.  Functions that only need the spatial
/// mapping (like [`decode_inference_mask`] and [`decode_original_mask`])
/// take this instead of the full [`PostprocessInput`], making their bounded
/// context explicit.
#[derive(Debug, Clone, Copy)]
pub struct SpatialContext {
    /// Letterbox coordinate transform (inference ↔ original).
    pub transform: Transform,
    /// Inference tensor dimensions `(height, width)` after letterboxing.
    pub inference_shape: Dims,
}

impl SpatialContext {
    /// Create a new spatial context.
    #[must_use]
    pub const fn new(transform: Transform, inference_shape: Dims) -> Self {
        Self {
            transform,
            inference_shape,
        }
    }
}

impl From<&PostprocessInput> for SpatialContext {
    fn from(input: &PostprocessInput) -> Self {
        Self {
            transform: input.transform,
            inference_shape: input.inference_shape,
        }
    }
}

/// One raw detection candidate extracted from the model output.
///
/// Shared by detect, segment, and pose paths.  Task-specific extra data
/// is stored inline — the empty-`Vec` overhead is negligible for the
/// typical 0–300 candidate count.
#[derive(Debug, Clone)]
pub(crate) struct Detection {
    /// Corner-form bounding box in letterboxed inference space.
    pub inference_bbox: mana_core::Bbox,
    /// Corner-form bounding box in original-image space.
    pub bbox: mana_core::Bbox,
    /// Detection confidence score.
    pub score: f32,
    /// Class index.
    pub class: usize,
    /// Mask coefficients (segment task).  Empty for detect and pose.
    pub mask_coeffs: Vec<f32>,
    /// Keypoint triplets `(x, y, confidence)`.  Empty for detect and segment.
    pub keypoints: Vec<[f32; 3]>,
}

impl Detection {
    fn new(inference_bbox: [f32; 4], bbox: [f32; 4], score: f32, class: usize) -> Self {
        Self {
            inference_bbox: mana_core::Bbox::from(inference_bbox),
            bbox: mana_core::Bbox::from(bbox),
            score,
            class,
            mask_coeffs: Vec::new(),
            keypoints: Vec::new(),
        }
    }

    fn as_nms_tuple(&self) -> ([f32; 4], f32, usize) {
        (self.bbox.as_array(), self.score, self.class)
    }
}

/// Format-specific output tensors from model inference.
///
/// Each variant carries exactly the data needed by its postprocessor.
/// No `Option` fields — the variant fully describes the tensor layout.
#[derive(Debug, Clone)]
pub enum OutputTensors {
    /// YOLO-family output: dense feature maps with optional proto tensor.
    Yolo {
        /// Flat feature map `[1, channels, anchors]`.
        feature_map: Vec<f32>,
        /// Feature map shape.
        feature_shape: Vec<usize>,
        /// Proto tensor for segment models `[1, nm, mh, mw]`.
        /// `None` for detect/pose-only models.
        proto: Option<ProtoTensorOwned>,
    },
    /// YOLO end-to-end output: NMS already applied, decoded x1y1x2y2 rows.
    /// Output shape: `(batch, num_detections, 6+N)` where N is task-specific.
    ///   detect:  6 (x1,y1,x2,y2,score,class)
    ///   segment: 38 = 6 + 32 mask coeffs + protos `(batch, 32, H, W)`
    ///   pose:    57 = 6 + 17*3 keypoints
    YoloEnd2End {
        /// Flat output rows `[num_detections * feat_count]`.
        output: Vec<f32>,
        /// Tensor shape `[batch, num_detections, feat_count]`.
        output_shape: Vec<usize>,
        /// Proto tensor for segment models `[batch, nm, mh, mw]`.
        /// `None` for detect/pose-only models.
        proto: Option<ProtoTensorOwned>,
    },
    /// DETR-family output: per-query boxes and logits with optional masks/keypoints.
    Detr {
        /// Class logits `[1, Q, C]` (sigmoid → per-class scores).
        labels: Vec<f32>,
        /// Labels tensor shape.
        labels_shape: Vec<usize>,
        /// Bounding box coordinates `[1, Q, 4]` in cxcywh normalised [0,1].
        dets_data: Vec<f32>,
        /// Bounding box tensor shape.
        dets_shape: Vec<usize>,
        /// Per-query mask logits for segmentation `[1, Q, Hm, Wm]`.
        mask_logits_data: Option<Vec<f32>>,
        /// Mask logits tensor shape.
        mask_logits_shape: Option<Vec<usize>>,
        /// Per-query keypoint predictions for pose `[1, Q, Kp, 8]`.
        keypoints_data: Option<Vec<f32>>,
        /// Keypoints tensor shape.
        keypoints_shape: Option<Vec<usize>>,
    },
}

impl Default for OutputTensors {
    fn default() -> Self {
        Self::Yolo {
            feature_map: Vec::new(),
            feature_shape: Vec::new(),
            proto: None,
        }
    }
}

/// Bundled inputs for [`postprocess`].
#[derive(Debug, Clone)]
pub struct PostprocessInput {
    /// Model-specific output tensors (YOLO or DETR layout).
    pub tensors: OutputTensors,
    /// YOLO task type.
    pub task: Task,
    /// Model emits decoded end-to-end rows instead of the classic YOLO head.
    pub end2end: bool,
    /// `(num_keypoints, dims_per_kpt)` for pose models.
    pub kpt_shape: Option<(usize, usize)>,
    /// Number of mask coefficients for segment models (default 32).
    pub nm: usize,
    /// Coordinate transform for mapping inference boxes → original image space.
    pub transform: Transform,
    /// Inference tensor dimensions `(height, width)` after letterboxing.
    pub inference_shape: Dims,
    /// Confidence / IoU / max-det thresholds.
    pub nms: NmsParams,
    /// Class ID → class name mapping.
    pub names: Arc<[String]>,
    /// Source image path.
    pub path: String,
    /// When `true`, child mask fragments that do not spatially overlap any
    /// other detection's bounding box are discarded as isolated decoder noise.
    pub filter_isolated_fragments: bool,
    /// When `true`, save a combined grayscale mask debug image to
    /// `debug_output_dir / {stem}_masks.png`.  Each instance is rendered at
    /// a different gray level.
    pub debug_masks: bool,
    /// Output directory for mask debug images (typically the run's output dir).
    /// Only meaningful when `debug_masks` is `true`.
    pub debug_output_dir: Option<PathBuf>,
    /// Minimum foreground pixels for a mask connected component (inference space).
    pub min_component_area: u64,
    /// Minimum bbox dimension for a polygon in original-image pixels.
    pub min_bbox_dim: f32,
    /// Minimum keypoint findable confidence (0.0 = disabled).
    /// Keypoints with findable < this are zeroed.
    pub keypoint_confidence_threshold: f32,
    /// Minimum keypoint visibility (0.0 = disabled).  Only meaningful for
    /// DETR-family pose models that output the `visible` channel.
    pub keypoint_visibility_threshold: f32,
    /// Class IDs to keep (allowlist).  `None` = keep all.
    pub classes: Option<Vec<usize>>,
}

impl PostprocessInput {
    /// Minimal valid input for unit tests.
    #[must_use]
    pub fn for_test(task: Task) -> Self {
        Self {
            tensors: OutputTensors::Yolo {
                feature_map: Vec::new(),
                feature_shape: vec![1, 0, 0],
                proto: None,
            },
            task,
            end2end: false,
            kpt_shape: None,
            nm: 32,
            transform: Transform::identity(Dims::new(640, 640)),
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: Arc::from(vec!["object".into()]),
            path: "test".into(),
            filter_isolated_fragments: false,
            debug_masks: false,
            debug_output_dir: None,
            min_component_area: 10,
            min_bbox_dim: 2.0,
            keypoint_confidence_threshold: 0.0,
            keypoint_visibility_threshold: 0.0,
            classes: None,
        }
    }

    /// Create a builder pre-filled with pipeline defaults.
    ///
    /// The builder is constructed once per pipeline and reused for every
    /// frame — only the frame-specific fields (tensors, transform, path)
    /// are set at each call site.
    #[must_use]
    pub fn builder() -> PostprocessInputBuilder {
        PostprocessInputBuilder::default()
    }

    /// Return a [`SpatialContext`] view of the coordinate and resolution data.
    #[must_use]
    pub fn spatial(&self) -> SpatialContext {
        SpatialContext {
            transform: self.transform,
            inference_shape: self.inference_shape,
        }
    }
}

/// Builder for [`PostprocessInput`] that captures pipeline-level defaults.
///
/// Construct via [`PostprocessInput::builder`], configure once with the
/// pipeline settings, and call [`Self::build`] for each frame.
#[derive(Debug, Clone)]
pub struct PostprocessInputBuilder {
    names: Arc<[String]>,
    filter_isolated_fragments: bool,
    debug_masks: bool,
    debug_output_dir: Option<PathBuf>,
    min_component_area: u64,
    min_bbox_dim: f32,
    keypoint_confidence_threshold: f32,
    keypoint_visibility_threshold: f32,
    classes: Option<Vec<usize>>,
}

impl Default for PostprocessInputBuilder {
    fn default() -> Self {
        Self {
            names: Arc::from([]),
            filter_isolated_fragments: false,
            debug_masks: false,
            debug_output_dir: None,
            min_component_area: 0,
            min_bbox_dim: 0.0,
            keypoint_confidence_threshold: 0.0,
            keypoint_visibility_threshold: 0.0,
            classes: None,
        }
    }
}

impl PostprocessInputBuilder {
    #[must_use]
    pub fn names(mut self, names: Arc<[String]>) -> Self { self.names = names; self }
    #[must_use]
    pub fn filter_isolated_fragments(mut self, v: bool) -> Self { self.filter_isolated_fragments = v; self }
    #[must_use]
    pub fn debug_masks(mut self, v: bool) -> Self { self.debug_masks = v; self }
    #[must_use]
    pub fn debug_output_dir(mut self, d: Option<PathBuf>) -> Self { self.debug_output_dir = d; self }
    #[must_use]
    pub fn min_component_area(mut self, v: u64) -> Self { self.min_component_area = v; self }
    #[must_use]
    pub fn min_bbox_dim(mut self, v: f32) -> Self { self.min_bbox_dim = v; self }
    #[must_use]
    pub fn keypoint_confidence_threshold(mut self, v: f32) -> Self { self.keypoint_confidence_threshold = v; self }
    #[must_use]
    pub fn keypoint_visibility_threshold(mut self, v: f32) -> Self { self.keypoint_visibility_threshold = v; self }
    #[must_use]
    pub fn classes(mut self, c: Option<Vec<usize>>) -> Self { self.classes = c; self }

    /// Assemble a [`PostprocessInput`] from the builder defaults and
    /// frame-specific data.  The `nms` parameter overrides the initial
    /// NMS default (e.g. for hot-reconfig).
    #[must_use]
    pub fn build(
        &self,
        tensors: OutputTensors,
        task: Task,
        end2end: bool,
        kpt_shape: Option<(usize, usize)>,
        nm: usize,
        transform: Transform,
        inference_shape: Dims,
        path: String,
        nms: NmsParams,
    ) -> PostprocessInput {
        PostprocessInput {
            tensors,
            task,
            end2end,
            kpt_shape,
            nm,
            transform,
            inference_shape,
            nms,
            names: self.names.clone(),
            path,
            filter_isolated_fragments: self.filter_isolated_fragments,
            debug_masks: self.debug_masks,
            debug_output_dir: self.debug_output_dir.clone(),
            min_component_area: self.min_component_area,
            min_bbox_dim: self.min_bbox_dim,
            keypoint_confidence_threshold: self.keypoint_confidence_threshold,
            keypoint_visibility_threshold: self.keypoint_visibility_threshold,
            classes: self.classes.clone(),
        }
    }
}

/// Post-process raw model output into structured Results.
///
/// Dispatches by tensor format: [`OutputTensors::Detr`] goes through the
/// query-based DETR path, [`OutputTensors::Yolo`] through the classic
/// feature-map YOLO path.
#[must_use]
pub fn postprocess(mut input: PostprocessInput) -> Results {
    let path = input.path.clone();
    let names = input.names.clone();
    let mut results = Results::new(input.transform.orig_shape, path, names);

    let tensors = std::mem::take(&mut input.tensors);

    match tensors {
        OutputTensors::Detr {
            labels,
            labels_shape,
            dets_data,
            dets_shape,
            mask_logits_data,
            mask_logits_shape,
            keypoints_data,
            keypoints_shape,
        } => {
            if labels.is_empty() {
                tracing::warn!("postprocess: empty DETR labels tensor");
                return results;
            }
            match input.task {
                Task::Detect => {
                    results.boxes = detr::postprocess_detr_detect(
                        &labels,
                        &labels_shape,
                        &dets_data,
                        &dets_shape,
                        &input,
                    );
                }
                Task::Segment => {
                    if mask_logits_data.is_none() {
                        tracing::warn!("postprocess: DETR seg model but no mask_logits_data");
                        return results;
                    }
                    let (boxes, polygons) = detr::postprocess_detr_segment(
                        &labels,
                        &labels_shape,
                        &dets_data,
                        &dets_shape,
                        mask_logits_data.as_ref().unwrap(),
                        mask_logits_shape.as_ref().unwrap(),
                        &input,
                    );
                    results.boxes = boxes;
                    results.polygons = polygons;
                }
                Task::Pose => {
                    if keypoints_data.is_none() {
                        tracing::warn!("postprocess: DETR pose model but no keypoints_data");
                        return results;
                    }
                    let (boxes, keypoints) = detr::postprocess_detr_pose(
                        &labels,
                        &labels_shape,
                        &dets_data,
                        &dets_shape,
                        keypoints_data.as_ref().unwrap(),
                        keypoints_shape.as_ref().unwrap(),
                        &input,
                    );
                    results.boxes = boxes;
                    results.keypoints = keypoints;
                }
            }
            return results;
        }
        OutputTensors::Yolo {
            feature_map,
            feature_shape,
            proto,
        } => {
            if feature_map.is_empty() {
                tracing::warn!("postprocess: empty output tensor");
                return results;
            }

            // Build a temporary input for the YOLO subroutines.
            // They access the old flat-field API via this adaptor struct.
            let yolo_in = YoloPostprocessInputRef {
                output: feature_map,
                output_shape: feature_shape,
                end2end: input.end2end,
                kpt_shape: input.kpt_shape,
                nm: input.nm,
                proto,
                transform: input.transform,
                inference_shape: input.inference_shape,
                nms: input.nms,
                names: input.names.clone(),
                path: input.path.clone(),
                filter_isolated_fragments: input.filter_isolated_fragments,
                debug_masks: input.debug_masks,
                debug_output_dir: input.debug_output_dir.clone(),
                min_component_area: input.min_component_area,
                min_bbox_dim: input.min_bbox_dim,
            };

            match input.task {
                Task::Detect => {
                    results.boxes = detect::postprocess_detect(&yolo_in);
                }
                Task::Segment => {
                    let (boxes, polygons) = segment::postprocess_segment(&yolo_in);
                    results.boxes = boxes;
                    results.polygons = polygons;
                }
                Task::Pose => {
                    let (boxes, keypoints) = pose::postprocess_pose(&yolo_in);
                    results.boxes = boxes;
                    results.keypoints = keypoints;
                }
            }
        }
        OutputTensors::YoloEnd2End {
            output,
            output_shape,
            proto,
        } => {
            if output.is_empty() {
                tracing::warn!("postprocess: empty end2end output tensor");
                return results;
            }

            let yolo_in = YoloPostprocessInputRef {
                output,
                output_shape,
                end2end: true,
                kpt_shape: input.kpt_shape,
                nm: input.nm,
                proto,
                transform: input.transform,
                inference_shape: input.inference_shape,
                nms: input.nms,
                names: input.names.clone(),
                path: input.path.clone(),
                filter_isolated_fragments: input.filter_isolated_fragments,
                debug_masks: input.debug_masks,
                debug_output_dir: input.debug_output_dir.clone(),
                min_component_area: input.min_component_area,
                min_bbox_dim: input.min_bbox_dim,
            };

            match input.task {
                Task::Detect => {
                    results.boxes = end2end::postprocess_end2end_detect(&yolo_in);
                }
                Task::Segment => {
                    let (boxes, polygons) = end2end::postprocess_end2end_segment(&yolo_in);
                    results.boxes = boxes;
                    results.polygons = polygons;
                }
                Task::Pose => {
                    let (boxes, keypoints) = end2end::postprocess_end2end_pose(&yolo_in);
                    results.boxes = boxes;
                    results.keypoints = keypoints;
                }
            }
        }
    }

    if let Some(ref classes) = input.classes {
        let (boxes_dropped, polys_dropped) = results.retain_classes(classes);
        if boxes_dropped > 0 || polys_dropped > 0 {
            tracing::debug!(
                boxes_dropped,
                polygons_dropped = polys_dropped,
                "class filter active"
            );
        }
    }

    if results.boxes.is_none() && results.polygons.is_none() && results.keypoints.is_none() {
        tracing::warn!("postprocess: no detections for {}", results.path);
    }

    results
}

// ── Adaptor: provides the old flat-field view for YOLO subroutines ─

/// Thin adaptor that presents the YOLO tensor fields with the same names
/// the classical postprocess subroutines expect.
#[derive(Debug, Clone)]
pub(crate) struct YoloPostprocessInputRef {
    pub(crate) output: Vec<f32>,
    pub(crate) output_shape: Vec<usize>,
    pub(crate) end2end: bool,
    pub(crate) kpt_shape: Option<(usize, usize)>,
    pub(crate) nm: usize,
    pub(crate) proto: Option<ProtoTensorOwned>,
    pub(crate) transform: Transform,
    pub(crate) inference_shape: Dims,
    pub(crate) nms: NmsParams,
    pub(crate) names: Arc<[String]>,
    pub(crate) path: String,
    pub(crate) filter_isolated_fragments: bool,
    pub(crate) debug_masks: bool,
    pub(crate) debug_output_dir: Option<PathBuf>,
    pub(crate) min_component_area: u64,
    pub(crate) min_bbox_dim: f32,
}

impl From<&YoloPostprocessInputRef> for SpatialContext {
    fn from(inp: &YoloPostprocessInputRef) -> Self {
        Self {
            transform: inp.transform,
            inference_shape: inp.inference_shape,
        }
    }
}

impl YoloPostprocessInputRef {
    pub(crate) fn spatial(&self) -> SpatialContext {
        SpatialContext {
            transform: self.transform,
            inference_shape: self.inference_shape,
        }
    }
}

#[cfg(test)]
mod class_filter_tests {
    use super::*;

    fn make_detect_input(classes: Option<Vec<usize>>) -> PostprocessInput {
        let num_classes = 2usize;
        let feat_count = 4 + num_classes; // cx,cy,w,h + class scores
        let num_preds = 2usize;
        let mut output = vec![0.0f32; num_preds * feat_count];

        // Row 0: cx=60, cy=70, w=100, h=100, class0=0.9, class1=0.2
        output[0 * feat_count + 0] = 60.0;
        output[0 * feat_count + 1] = 70.0;
        output[0 * feat_count + 2] = 100.0;
        output[0 * feat_count + 3] = 100.0;
        output[0 * feat_count + 4] = 0.9;
        output[0 * feat_count + 5] = 0.2;

        // Row 1: cx=80, cy=90, w=100, h=100, class0=0.1, class1=0.8
        output[1 * feat_count + 0] = 80.0;
        output[1 * feat_count + 1] = 90.0;
        output[1 * feat_count + 2] = 100.0;
        output[1 * feat_count + 3] = 100.0;
        output[1 * feat_count + 4] = 0.1;
        output[1 * feat_count + 5] = 0.8;

        let transform = Transform::identity(Dims::new(480, 640));

        PostprocessInput {
            tensors: OutputTensors::Yolo {
                feature_map: output,
                feature_shape: vec![1, num_preds, feat_count],
                proto: None,
            },
            task: Task::Detect,
            end2end: false,
            kpt_shape: None,
            nm: 32,
            transform,
            inference_shape: Dims::new(640, 640),
            nms: NmsParams {
                confidence_threshold: 0.25,
                iou_threshold: 0.7,
                max_det: 300,
            },
            names: Arc::from(["class0".into(), "class1".into()] as [String; 2]),
            path: "test".into(),
            filter_isolated_fragments: false,
            debug_masks: false,
            debug_output_dir: None,
            min_component_area: 0,
            min_bbox_dim: 0.0,
            keypoint_confidence_threshold: 0.0,
            keypoint_visibility_threshold: 0.0,
            classes,
        }
    }

    #[test]
    fn no_filter_keeps_all_classes() {
        let input = make_detect_input(None);
        let results = postprocess(input);
        let boxes = results.boxes.unwrap();
        assert_eq!(boxes.len(), 2);
    }

    #[test]
    fn filter_excludes_class() {
        let input = make_detect_input(Some(vec![0]));
        let results = postprocess(input);
        let boxes = results.boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        for i in 0..boxes.len() {
            assert_eq!(boxes.data[[i, 5]] as usize, 0);
        }
    }

    #[test]
    fn empty_classes_list_drops_all() {
        let input = make_detect_input(Some(vec![]));
        let results = postprocess(input);
        assert!(results.boxes.unwrap().is_empty());
    }
}
