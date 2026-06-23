//! Shared candidate extraction logic for all YOLO tasks.
//!
//! The `ScoreBuffer` pre-allocates the per-prediction score/class
//! tracking vectors so they can be reused across frames, avoiding
//! repeated heap allocations in the inference hot path.

use crate::end2end::valid_score;

/// Pre-allocated buffers for finding the best class per prediction.
///
/// All three task paths (detect, segment, pose) scan the model output
/// to identify which class scores highest for each of `num_preds`
/// anchor boxes. This struct holds the working vectors so they
/// persist across frames.
#[derive(Default)]
pub(crate) struct ScoreBuffer {
    pub max_scores: Vec<f32>,
    pub max_classes: Vec<usize>,
}

impl ScoreBuffer {
    /// Ensure the buffers are the correct size and initialised.
    pub fn prepare(&mut self, num_preds: usize, threshold: f32) {
        self.max_scores.clear();
        self.max_scores.resize(num_preds, threshold);
        self.max_classes.clear();
        self.max_classes.resize(num_preds, 0);
    }
}

/// Find the best (class, score) for every prediction box.
///
/// Scans the `[batch, feat_count, num_preds]` layout. For each of
/// `num_preds` anchors, determines which of `num_classes` has the
/// highest raw score and records the max score and corresponding
/// class index in the provided `buffer`.
///
/// Assumes scores start at offset `4 * num_preds` (after cx,cy,w,h).
pub(crate) fn find_best_class_nontransposed(
    output: &[f32],
    num_classes: usize,
    num_preds: usize,
    buffer: &mut ScoreBuffer,
) {
    buffer.prepare(num_preds, 0.0);

    for c in 0..num_classes {
        let offset = (4 + c) * num_preds;
        if offset + num_preds > output.len() {
            tracing::warn!("find_best_class: OOB at class {c}, offset={offset} (len={}) — output may be truncated", output.len());
            break;
        }
        for idx in 0..num_preds {
            let s = output[offset + idx];
            if s > buffer.max_scores[idx] {
                buffer.max_scores[idx] = s;
                buffer.max_classes[idx] = c;
            }
        }
    }
}

/// Extract detections from the transposed `[preds, features]` layout.
///
/// Iterates each prediction row, finds the best class score, reads
/// `[cx, cy, w, h]`, and scales the box to original coordinates.
///
/// The `attach_extras` closure receives `(&mut Detection, base_index)` so
/// each task can append mask coefficients, keypoints, or nothing.
pub(crate) fn extract_transposed_candidates(
    output: &[f32],
    num_preds: usize,
    num_classes: usize,
    feat_count: usize,
    confidence_threshold: f32,
    transform: &mana_geometry::Transform,
    mut attach_extras: impl FnMut(&mut crate::Detection, usize),
) -> Vec<crate::Detection> {
    let t = transform;
    let mut dets = Vec::new();
    for idx in 0..num_preds {
        let base = idx * feat_count;
        if base + feat_count > output.len() {
            break;
        }
        let mut best_score = confidence_threshold;
        let mut best_class = 0usize;
        for c in 0..num_classes {
            let s = output[base + 4 + c];
            if s > best_score {
                best_score = s;
                best_class = c;
            }
        }
        if best_score <= confidence_threshold {
            continue;
        }
        let cx = output[base];
        let cy = output[base + 1];
        let w = output[base + 2];
        let h = output[base + 3];
        let xyxy = mana_geometry::xywh_to_xyxy(cx, cy, w, h);
        let bbox = t.scale_coords(&xyxy);

        let mut d = crate::Detection::new(xyxy, bbox, best_score, best_class);
        attach_extras(&mut d, base);
        dets.push(d);
    }
    dets
}

/// Extract bounding boxes from the nontransposed layout for predictions
/// whose class score exceeds `threshold`.
///
/// Returns the list of detections. Task-specific data (mask coefficients,
/// keypoints) must be appended by the caller.
pub(crate) fn take_nontransposed_boxes(
    output: &[f32],
    num_preds: usize,
    threshold: f32,
    buffer: &ScoreBuffer,
    transform: &mana_geometry::Transform,
) -> Vec<crate::Detection> {
    let mut dets = Vec::new();
    for idx in 0..num_preds {
        if buffer.max_scores[idx] <= threshold {
            continue;
        }
        let cx = output[idx];
        let cy = output[num_preds + idx];
        let w = output[2 * num_preds + idx];
        let h = output[3 * num_preds + idx];
        let xyxy = mana_geometry::xywh_to_xyxy(cx, cy, w, h);
        let bbox = crate::Detection {
            inference_bbox: mana_core::Bbox::from(xyxy),
            bbox: mana_core::Bbox::from(transform.scale_coords(&xyxy)),
            score: buffer.max_scores[idx],
            class: buffer.max_classes[idx],
            mask_coeffs: Vec::new(),
            keypoints: Vec::new(),
        };
        dets.push(bbox);
    }
    dets
}

/// Run NMS and build the 6-column boxes array shared by all task types.
///
/// Returns `(boxes_data, keep_indices)` where each row of `boxes_data` is
/// `[x1, y1, x2, y2, confidence, class_id]`.  Callers that need task-specific
/// extras (mask coeffs for segment, keypoints for pose) use `keep_indices`
/// to index into the original detections slice.
pub(crate) fn build_boxes_and_keep(
    dets: &[crate::Detection],
    iou: f32,
    max_det: usize,
    transform: &mana_geometry::Transform,
) -> (ndarray::Array2<f32>, Vec<usize>) {
    let nms_input: Vec<_> = dets.iter().map(|d| d.as_nms_tuple()).collect();
    let keep = mana_geometry::nms_per_class(&nms_input, iou);
    let num_kept = keep.len().min(max_det);

    let mut data = ndarray::Array2::zeros((num_kept, 6));
    for (out_idx, &idx) in keep.iter().take(num_kept).enumerate() {
        let d = &dets[idx];
        let clipped = transform.clip_bbox(&d.bbox);
        let score = if valid_score(d.score) {
            d.score
        } else {
            tracing::warn!(
                score = d.score,
                class = d.class,
                idx,
                "classic YOLO path: score outside [0,1] — clamping"
            );
            d.score.clamp(0.0, 1.0)
        };
        let a = clipped.as_array();
        data[[out_idx, 0]] = a[0];
        data[[out_idx, 1]] = a[1];
        data[[out_idx, 2]] = a[2];
        data[[out_idx, 3]] = a[3];
        data[[out_idx, 4]] = score;
        data[[out_idx, 5]] = d.class as f32;
    }
    (data, keep)
}
