use super::{BboxJson, Results, Speed};

/// A single detection in JSON annotation output.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DetectionJson {
    /// Class ID index.
    pub class: usize,
    /// Human-readable class name.
    pub name: String,
    /// Detection confidence score.
    pub confidence: f32,
    /// Axis-aligned bounding box in image coordinates.
    pub bbox: BboxJson,
    /// Segmentation polygon (segment task only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<(f32, f32)>>,
    /// Pose keypoints (pose task only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keypoints: Option<Vec<KeypointJson>>,
}

/// A single keypoint in JSON annotation output.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct KeypointJson {
    /// X coordinate in image space.
    pub x: f32,
    /// Y coordinate in image space.
    pub y: f32,
    /// Confidence or visibility flag.
    pub confidence: f32,
    /// Visibility score (DETR-family models only, `None` for YOLO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visibility: Option<f32>,
}

/// Top-level JSON annotation file schema for `--save-json` export.
///
/// One file per image/frame. Compatible with external evaluation
/// tools and COCO metrics converters.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AnnotationFile {
    /// Branch identifier for auxiliary results; absent for the primary model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
    /// Source image metadata.
    pub image: ImageInfo,
    /// YOLO task type (detect, segment, pose).
    pub task: String,
    /// Model name (e.g. `"yolo26x-seg"`).
    pub model: Option<String>,
    /// Hardware device used for inference (e.g. `"GPU"`).
    pub device: String,
    /// Numeric precision used (`"FP32"` or `"FP16"`).
    pub precision: String,
    /// Per-instance detection list.
    pub detections: Vec<DetectionJson>,
    /// Per-stage timing in milliseconds.
    pub speed: Speed,
    /// Crop region applied before inference, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop_rect: Option<super::CropRect>,
    /// Additional model outputs produced from the same frame tensor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<AnnotationFile>,
}

/// Source image metadata in a JSON annotation file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ImageInfo {
    /// Relative or absolute path to the source image.
    pub path: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

/// Build a JSON annotation string for a single detection result.
///
/// `precision_str` is typically `"FP16"` or `"FP32"`.
#[must_use]
pub fn build_annotation_json(
    results: &Results,
    task_str: &str,
    model_name: &str,
    device: &str,
    precision_str: &str,
) -> String {
    let annotation = build_annotation(results, None, task_str, model_name, device, precision_str);
    serde_json::to_string_pretty(&annotation).unwrap_or_default()
}

fn build_annotation(
    results: &Results,
    branch_id: Option<String>,
    task_str: &str,
    model_name: &str,
    device: &str,
    precision_str: &str,
) -> AnnotationFile {
    let detections: Vec<DetectionJson> = match &results.boxes {
        Some(boxes) => (0..boxes.len())
            .map(|i| {
                let cls = boxes.cls()[i] as usize;
                let name = results.names.get(cls).cloned().unwrap_or_default();
                let poly = results
                    .polygons
                    .as_ref()
                    .and_then(|p| p.items.get(i).map(|poly| poly.points.clone()));
                let kpts = results.keypoints.as_ref().map(|kpts| {
                    let nk = kpts.num_keypoints;
                    let d = kpts.dim_per_kpt;
                    (0..nk)
                        .map(|k| {
                            let off = k * d;
                            KeypointJson {
                                x: kpts.data[[i, off]],
                                y: kpts.data[[i, off + 1]],
                                confidence: kpts.data[[i, off + 2]],
                                visibility: (d >= 4).then(|| kpts.data[[i, off + 3]]),
                            }
                        })
                        .collect()
                });
                DetectionJson {
                    class: cls,
                    name,
                    confidence: boxes.conf()[i],
                    bbox: BboxJson {
                        x1: boxes.xyxy()[[i, 0]],
                        y1: boxes.xyxy()[[i, 1]],
                        x2: boxes.xyxy()[[i, 2]],
                        y2: boxes.xyxy()[[i, 3]],
                    },
                    polygon: poly,
                    keypoints: kpts,
                }
            })
            .collect(),
        None => Vec::new(),
    };

    let branches = results
        .branches
        .iter()
        .map(|branch| {
            build_annotation(
                &branch.results,
                Some(branch.id.clone()),
                branch.task.as_str(),
                &branch.model_name,
                &branch.device,
                &branch.precision,
            )
        })
        .collect();

    AnnotationFile {
        branch_id,
        image: ImageInfo {
            path: results.path.clone(),
            width: results.orig_shape.w,
            height: results.orig_shape.h,
        },
        task: task_str.to_string(),
        model: Some(model_name.to_string()),
        device: device.to_string(),
        precision: precision_str.to_string(),
        detections,
        speed: results.speed.clone(),
        crop_rect: results.crop_rect,
        branches,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Boxes, BranchResults, Dims, Keypoints, Polygons, Results, Speed};
    use super::{build_annotation_json, AnnotationFile};
    use crate::task::Task;
    use ndarray::Array2;
    use std::sync::Arc;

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
    fn annotation_json_includes_independent_pose_branch() {
        let mut primary = make_results(None, None, None);
        let mut branch_results = make_results(
            Some(Boxes::new(
                Array2::from_shape_vec((1, 6), vec![10.0, 20.0, 110.0, 220.0, 0.85, 0.0]).unwrap(),
                Dims::new(480, 640),
            )),
            None,
            Some(Keypoints::new(
                Array2::from_shape_fn((1, 17 * 3), |(_, col)| col as f32),
                Dims::new(480, 640),
                17,
            )),
        );
        branch_results.path = primary.path.clone();
        primary.branches.push(BranchResults {
            id: "pose".into(),
            task: Task::Pose,
            model_name: "yolo26s-pose".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(branch_results),
        });

        let json = build_annotation_json(&primary, "segment", "yolo11x-seg", "GPU", "FP16");
        let annotation: AnnotationFile = serde_json::from_str(&json).unwrap();

        assert_eq!(annotation.branch_id, None);
        assert_eq!(annotation.task, "segment");
        assert_eq!(annotation.branches.len(), 1);
        let branch = &annotation.branches[0];
        assert_eq!(branch.branch_id.as_deref(), Some("pose"));
        assert_eq!(branch.task, "pose");
        assert_eq!(branch.model.as_deref(), Some("yolo26s-pose"));
        assert_eq!(branch.detections.len(), 1);
        let keypoints = branch.detections[0].keypoints.as_ref().unwrap();
        assert_eq!(keypoints.len(), 17);
        assert_eq!(keypoints[16].confidence, 50.0);
    }
}
