//! Inference result containers and JSON serialization schemas.
//!
//! Defines the data structures that represent YOLO model outputs:
//! bounding boxes, segmentation polygons, pose keypoints, and the
//! top-level [`Results`] container that ties them together with timing
//! and metadata.
//!
//! The [`AnnotationFile`] struct provides the JSON schema for `--save-json`
//! export, suitable for external evaluation tools and COCO metrics.

mod json;

use crate::dims::Dims;
use crate::task::Task;
use ndarray::{Array2, Axis};
use serde::{Deserialize, Serialize};
use std::fmt::Write;
use std::sync::Arc;

pub use json::{build_annotation_json, AnnotationFile, DetectionJson, ImageInfo, KeypointJson};

/// Shrink each string's heap allocation to its exact length before
/// wrapping in an [`Arc`].  Class names never change after loading,
/// so the per-string capacity field is pure waste.
pub fn compact_names(mut names: Vec<String>) -> Arc<[String]> {
    names.iter_mut().for_each(|s| s.shrink_to_fit());
    Arc::from(names)
}

/// Per-stage inference timing in milliseconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Speed {
    /// Time spent on preprocessing (resize, letterbox, normalize).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preprocess_ms: Option<f64>,
    /// Time spent on model inference (GPU/CPU compute).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_ms: Option<f64>,
    /// Time spent on postprocessing (NMS, coordinate transform).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub postprocess_ms: Option<f64>,
}

/// Centred crop applied before letterbox, in original image coordinates.
///
/// This is the "display" crop descriptor — it records the full rectangle
/// for logging, JSON metadata, and overlay drawing.  The actual coordinate
/// transform uses only the top-left `(x, y)` offset stored in
/// [`Transform::crop_offset`](mana_geometry::Transform::crop_offset).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CropRect {
    /// Left edge offset from original image.
    pub x: u32,
    /// Top edge offset from original image.
    pub y: u32,
    /// Crop width in pixels.
    pub w: u32,
    /// Crop height in pixels.
    pub h: u32,
}

impl Speed {
    /// Total wall-clock time across all three stages, if available.
    #[must_use]
    pub fn total_ms(&self) -> Option<f64> {
        let pre = self.preprocess_ms?;
        let inf = self.inference_ms?;
        let post = self.postprocess_ms?;
        Some(pre + inf + post)
    }

    /// All three timing values, defaulting to `0.0` if unset.
    #[must_use]
    pub fn unwrap_or_defaults(&self) -> (f64, f64, f64) {
        (
            self.preprocess_ms.unwrap_or(0.0),
            self.inference_ms.unwrap_or(0.0),
            self.postprocess_ms.unwrap_or(0.0),
        )
    }
}

/// Detection bounding boxes.
///
/// Stored as a dense `[N, >=6]` array where each row is
/// `[x1, y1, x2, y2, confidence, class_id, ...]`.
/// Additional columns beyond column 5 are task-specific
/// (mask coefficients for segment, keypoint data for pose).
#[derive(Debug, Clone)]
pub struct Boxes {
    /// Raw detection array with shape `[num_detections, >=6]`.
    pub data: Array2<f32>,
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
}

impl Boxes {
    /// Create a new boxes container.
    ///
    /// # Panics
    ///
    /// Panics if `data` has fewer than 6 columns.
    #[must_use]
    pub fn new(data: Array2<f32>, orig_shape: Dims) -> Self {
        assert!(
            data.ncols() >= 6,
            "Boxes::new: expected >=6 columns (xyxy+conf+cls), got {}",
            data.ncols()
        );
        Self { data, orig_shape }
    }

    /// Number of detections.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.nrows()
    }

    /// Returns `true` if there are zero detections.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Accessor for `[x1, y1, x2, y2]` columns.
    #[must_use]
    pub fn xyxy(&self) -> ndarray::ArrayView2<'_, f32> {
        self.data.slice(ndarray::s![.., 0..4])
    }

    /// Confidence scores (column 4).
    #[must_use]
    pub fn conf(&self) -> ndarray::ArrayView1<'_, f32> {
        self.data.column(4)
    }

    /// Class ID indices (column 5).
    #[must_use]
    pub fn cls(&self) -> ndarray::ArrayView1<'_, f32> {
        self.data.column(5)
    }
}

/// Axis-aligned bounding box in image coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BboxJson {
    /// Left edge (minimum x).
    pub x1: f32,
    /// Top edge (minimum y).
    pub y1: f32,
    /// Right edge (maximum x).
    pub x2: f32,
    /// Bottom edge (maximum y).
    pub y2: f32,
}

/// A single segmentation polygon with its bounding box.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Polygon {
    /// Contour points as `[(x, y), ...]` in image coordinates.
    pub points: Vec<(f32, f32)>,
    /// Class ID index into the names array.
    pub class: usize,
    /// Detection confidence score.
    pub confidence: f32,
    /// Axis-aligned bounding box enclosing the polygon.
    pub bbox: BboxJson,
}

/// Collection of segmentation polygons for one image.
#[derive(Debug, Clone)]
pub struct Polygons {
    /// Per-instance polygon contours.
    pub items: Vec<Polygon>,
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
}

impl Polygons {
    /// Create a new polygon collection.
    #[must_use]
    pub fn new(items: Vec<Polygon>, orig_shape: Dims) -> Self {
        Self { items, orig_shape }
    }
}

/// A single skeletal keypoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keypoint {
    /// X coordinate in image space.
    pub x: f32,
    /// Y coordinate in image space.
    pub y: f32,
    /// Visibility / confidence flag (0 = not visible, 1 = low, 2 = visible).
    pub conf: f32,
}

/// Pose keypoints for all detections in one image.
///
/// Stored as a dense `[N, K*D]` array where each row is
/// `[x1, y1, c1, v1, x2, y2, c2, v2, ...]` for `K` keypoints with
/// `D` values per keypoint.
///
/// `D = 3` for YOLO models (`x, y, confidence`).
/// `D = 4` for DETR-family models (`x, y, findable, visible`).
#[derive(Debug, Clone)]
pub struct Keypoints {
    /// Raw keypoint array with shape `[num_detections, num_keypoints * dim_per_kpt]`.
    pub data: Array2<f32>,
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
    /// Number of keypoints per detection (e.g. 17 for COCO).
    pub num_keypoints: usize,
    /// Number of values per keypoint (3 for YOLO, 4 for DETR with visible channel).
    pub dim_per_kpt: usize,
}

impl Keypoints {
    /// Create a new keypoints container with YOLO-style 3-channel layout.
    ///
    /// # Panics
    ///
    /// Panics if `data.ncols()` is non-zero and does not match `num_keypoints * 3`.
    #[must_use]
    pub fn new(data: Array2<f32>, orig_shape: Dims, num_keypoints: usize) -> Self {
        Self::with_dim(data, orig_shape, num_keypoints, 3)
    }

    /// Create a new keypoints container with a custom layout.
    ///
    /// For DETR-family models, set `dim_per_kpt = 4` to include the
    /// `visible` logit alongside `(x, y, findable_confidence)`.
    ///
    /// # Panics
    ///
    /// Panics if `data.ncols()` is non-zero and does not match
    /// `num_keypoints * dim_per_kpt`.
    #[must_use]
    pub fn with_dim(
        data: Array2<f32>,
        orig_shape: Dims,
        num_keypoints: usize,
        dim_per_kpt: usize,
    ) -> Self {
        assert!(
            data.ncols() == 0 || data.ncols() == num_keypoints * dim_per_kpt,
            "Keypoints::with_dim: expected {} columns ({} kpts * {}), got {}",
            num_keypoints * dim_per_kpt,
            num_keypoints,
            dim_per_kpt,
            data.ncols()
        );
        Self {
            data,
            orig_shape,
            num_keypoints,
            dim_per_kpt,
        }
    }

    /// Number of detections in the keypoint array.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.nrows()
    }

    /// Returns `true` if there are no keypoint detections.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.nrows() == 0
    }
}

/// Top-level inference result for one image or video frame.
///
/// Contains the original image shape, inference tensor shape, and
/// optional task-specific outputs (boxes, polygons, keypoints).
#[derive(Debug, Clone)]
pub struct Results {
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
    /// Tensor dimensions after letterboxing `(height, width)`.
    pub inference_shape: Dims,
    /// Detection bounding boxes (all tasks).
    pub boxes: Option<Boxes>,
    /// Segmentation polygons (segment task).
    pub polygons: Option<Polygons>,
    /// Pose keypoints (pose task).
    pub keypoints: Option<Keypoints>,
    /// Per-stage timing information.
    pub speed: Speed,
    /// Shared class ID → class name mapping.
    pub names: Arc<[String]>,
    /// Source file path or stream identifier.
    pub path: String,
    /// Crop region applied before letterbox, if any.
    ///
    /// This carries the full `(x, y, width, height)` for logging, JSON
    /// metadata, and visualisation.  The coordinate mapping back to
    /// original image space is handled by
    /// [`Transform::crop_offset`](mana_geometry::Transform::crop_offset),
    /// which contains just the top-left `(x, y)` offset.
    pub crop_rect: Option<CropRect>,
    /// Results produced by additional inference branches for this frame.
    pub branches: Vec<BranchResults>,
    /// Engine diagnostic flags set by SceneSync after observation.
    /// See [`mana_bus::payload::diag`] for bit definitions.  0 when not set.
    pub diag_flags: u16,
}

/// Independent output from an additional model fed by the same input tensor.
#[derive(Debug, Clone)]
pub struct BranchResults {
    /// Stable branch identifier from the pipeline configuration.
    pub id: String,
    /// Task implemented by the branch.
    pub task: Task,
    /// Model name used by the branch.
    pub model_name: String,
    /// Inference device configured for the branch.
    pub device: String,
    /// Numeric precision configured for the branch.
    pub precision: String,
    /// Task results, kept separate to preserve box/keypoint alignment.
    pub results: Box<Results>,
}

impl Results {
    /// Create a new empty results container.
    #[must_use]
    pub fn new(orig_shape: Dims, path: String, names: Arc<[String]>) -> Self {
        Self {
            orig_shape,
            inference_shape: Dims::new(0, 0),
            boxes: None,
            polygons: None,
            keypoints: None,
            speed: Speed::default(),
            names,
            path,
            crop_rect: None,
            branches: Vec::new(),
            diag_flags: 0,
        }
    }

    /// Keep only detections whose class is in `classes`.
    ///
    /// Filters `boxes` rows by column 5, `keypoints` by matching row
    /// indices, and `polygons` by `Polygon::class`.  An empty slice
    /// drops everything.
    ///
    /// Returns `(boxes_dropped, polygons_dropped)` for logging.
    pub fn retain_classes(&mut self, classes: &[usize]) -> (usize, usize) {
        let mut boxes_dropped = 0usize;
        let mut polys_dropped = 0usize;

        if let Some(ref boxes) = self.boxes {
            let cls_col = boxes.cls();
            let keep: Vec<usize> = (0..cls_col.len())
                .filter(|&i| classes.contains(&(cls_col[i] as usize)))
                .collect();
            let kept_count = keep.len();
            if kept_count < boxes.len() {
                boxes_dropped = boxes.len() - kept_count;
                let filtered = boxes.data.select(Axis(0), &keep);
                self.boxes = Some(Boxes::new(filtered, boxes.orig_shape));
                if let Some(ref mut kpts) = self.keypoints {
                    if !kpts.is_empty() {
                        kpts.data = kpts.data.select(Axis(0), &keep);
                    }
                }
            }
        }

        if let Some(mut polygons) = self.polygons.take() {
            let total = polygons.items.len();
            polygons.items.retain(|p| classes.contains(&p.class));
            polys_dropped = total - polygons.items.len();
            self.polygons = Some(polygons);
        }

        (boxes_dropped, polys_dropped)
    }
}

/// Number of decimal places in `format_detections` confidence display.
const CONF_DECIMALS: usize = 2;

/// Format top-5 detections for log output.
///
/// Returns e.g. `"person(0.92) chair(0.85) tv(0.78)"`
/// or `"(no detections)"` when boxes is `None`.
#[must_use]
pub fn format_detections(results: &Results) -> String {
    let Some(ref boxes) = results.boxes else {
        return "(none)".into();
    };
    if boxes.is_empty() {
        return "(no detections)".into();
    }
    let cls = boxes.cls();
    let conf = boxes.conf();
    let mut idxs: Vec<usize> = (0..boxes.len()).collect();
    idxs.sort_by(|&a, &b| {
        conf[b]
            .total_cmp(&conf[a])
    });
    let mut summary = String::with_capacity(128);
    for (n, &i) in idxs.iter().take(5).enumerate() {
        if n > 0 {
            summary.push(' ');
        }
        let name = results
            .names
            .get(cls[i] as usize)
            .map_or("?", String::as_str);
        write!(summary, "{name}({:.prec$})", conf[i], prec = CONF_DECIMALS)
            .expect("write to String is infallible");
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
use std::fmt::Write;

    fn make_names() -> Arc<[String]> {
        vec!["person".into(), "car".into(), "dog".into()].into()
    }

    fn make_results(
        boxes: Option<Boxes>,
        polygons: Option<Polygons>,
        keypoints: Option<Keypoints>,
    ) -> Results {
        Results {
            orig_shape: Dims::new(480, 640),
            inference_shape: Dims::new(640, 640),
            boxes,
            polygons,
            keypoints,
            speed: Speed::default(),
            names: make_names(),
            path: "test.jpg".into(),
            crop_rect: None,
            branches: Vec::new(),
            diag_flags: 0,
        }
    }

    #[test]
    fn format_summary_no_detections() {
        assert_eq!(format_detections(&make_results(None, None, None)), "(none)");
    }

    #[test]
    fn format_summary_boxes() {
        let data = Array2::from_shape_vec(
            (2, 6),
            vec![
                10.0, 20.0, 100.0, 200.0, 0.9, 0.0, 50.0, 60.0, 150.0, 250.0, 0.8, 1.0,
            ],
        )
        .unwrap();
        let boxes = Boxes::new(data, Dims::new(480, 640));
        let r = make_results(Some(boxes), None, None);
        let s = format_detections(&r);
        assert!(s.contains("person(0.90) car(0.80)"), "got: {s}");
    }

    #[test]
    fn format_summary_polygons() {
        let poly = Polygons::new(
            vec![Polygon {
                points: vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
                class: 0,
                confidence: 0.9,
                bbox: BboxJson {
                    x1: 0.0,
                    y1: 0.0,
                    x2: 10.0,
                    y2: 10.0,
                },
            }],
            Dims::new(480, 640),
        );
        let r = make_results(None, Some(poly), None);
        assert_eq!(format_detections(&r), "(none)");
    }

    #[test]
    fn format_summary_keypoints() {
        let kpts = Keypoints::new(Array2::zeros((1, 6)), Dims::new(480, 640), 2);
        let r = make_results(None, None, Some(kpts));
        assert_eq!(format_detections(&r), "(none)");
    }

    #[test]
    fn keypoints_with_dim_4() {
        let data = Array2::zeros((2, 17 * 4));
        let kpts = Keypoints::with_dim(data, Dims::new(480, 640), 17, 4);
        assert_eq!(kpts.dim_per_kpt, 4);
        assert_eq!(kpts.num_keypoints, 17);
        assert_eq!(kpts.len(), 2);
    }

    #[test]
    fn retain_classes_filters_boxes_polygons_and_keypoints() {
        // Setup: 3 detections (class 0, 1, 2) with boxes + keypoints + 2 polygons
        let boxes = Boxes::new(
            ndarray::arr2(&[
                [10.0, 20.0, 100.0, 200.0, 0.9, 0.0],
                [30.0, 40.0, 120.0, 220.0, 0.8, 1.0],
                [50.0, 60.0, 140.0, 240.0, 0.7, 2.0],
            ]),
            Dims::new(480, 640),
        );
        let kpts = Keypoints::new(
            ndarray::arr2(&[
                [1.0, 2.0, 0.5],
                [3.0, 4.0, 0.6],
                [5.0, 6.0, 0.4],
            ]),
            Dims::new(480, 640),
            1,
        );
        let polys = Polygons::new(
            vec![
                Polygon {
                    points: vec![(1.0, 2.0)],
                    class: 0,
                    confidence: 0.9,
                    bbox: BboxJson { x1: 1.0, y1: 2.0, x2: 3.0, y2: 4.0 },
                },
                Polygon {
                    points: vec![(5.0, 6.0)],
                    class: 2,
                    confidence: 0.7,
                    bbox: BboxJson { x1: 5.0, y1: 6.0, x2: 7.0, y2: 8.0 },
                },
            ],
            Dims::new(480, 640),
        );

        let mut results = Results {
            orig_shape: Dims::new(480, 640),
            inference_shape: Dims::new(640, 640),
            boxes: Some(boxes),
            polygons: Some(polys),
            keypoints: Some(kpts),
            speed: Speed::default(),
            names: Arc::from(["a".into(), "b".into(), "c".into()] as [String; 3]),
            path: "test".into(),
            crop_rect: None,
            branches: vec![],
            diag_flags: 0,
        };

        let (bd, pd) = results.retain_classes(&[1]); // keep only class 1
        assert_eq!(bd, 2, "should drop 2 boxes (class 0, 2)");
        assert_eq!(pd, 2, "should drop 2 polygons (class 0, 2)");

        let b = results.boxes.as_ref().unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(b.data[[0, 5]] as usize, 1);

        let k = results.keypoints.as_ref().unwrap();
        assert_eq!(k.len(), 1);

        let p = results.polygons.as_ref().unwrap();
        assert_eq!(p.items.len(), 0);
    }

    #[test]
    fn retain_classes_empty_slice_drops_all() {
        let boxes = Boxes::new(
            ndarray::arr2(&[[0.0, 0.0, 10.0, 10.0, 0.5, 0.0]]),
            Dims::new(100, 100),
        );
        let mut results = Results {
            orig_shape: Dims::new(100, 100),
            inference_shape: Dims::new(100, 100),
            boxes: Some(boxes),
            polygons: None,
            keypoints: None,
            speed: Speed::default(),
            names: Arc::from(["x".into()] as [String; 1]),
            path: "t".into(),
            crop_rect: None,
            branches: vec![],
            diag_flags: 0,
        };
        let (bd, _) = results.retain_classes(&[]);
        assert_eq!(bd, 1);
        assert!(results.boxes.as_ref().unwrap().is_empty());
    }
}
