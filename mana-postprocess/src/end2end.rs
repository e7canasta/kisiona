//! End-to-end YOLO post-processing — NMS already applied by the model.
//!
//! YOLO26+ exports with NMS baked in, outputting `(batch, num_detections, 6+N)`
//! where rows are already decoded to `[x1, y1, x2, y2, score, class_id, …]`.

use crate::mask;
use crate::Detection;
use crate::YoloPostprocessInputRef;
use mana_core::results::{Boxes, Keypoints, Polygons};

pub(crate) fn postprocess_end2end_detect(
    input: &YoloPostprocessInputRef,
) -> Option<Boxes> {
    let expected_features = 6;
    let (num_preds, feat_count) = end2end_shape(input, expected_features)?;
    if feat_count != expected_features {
        tracing::warn!(
            "end2end detect: expected {expected_features} features, got {feat_count}"
        );
        return None;
    }
    let layout = choose_end2end_layout(input, num_preds, feat_count);

    let mut dets = Vec::new();
    for pred in 0..num_preds {
        if dets.len() >= input.nms.max_det {
            break;
        }
        let score = end2end_value(input, layout, num_preds, feat_count, pred, 4);
        if !valid_score(score) || score <= input.nms.confidence_threshold {
            continue;
        }
        let raw_class = end2end_value(input, layout, num_preds, feat_count, pred, 5);
        let Some(class) = valid_class(raw_class, input.names.len()) else {
            continue;
        };
        let inference_bbox = [
            end2end_value(input, layout, num_preds, feat_count, pred, 0),
            end2end_value(input, layout, num_preds, feat_count, pred, 1),
            end2end_value(input, layout, num_preds, feat_count, pred, 2),
            end2end_value(input, layout, num_preds, feat_count, pred, 3),
        ];
        let inf_bbox = mana_core::Bbox::from(inference_bbox);
        if !inf_bbox.is_valid() {
            continue;
        }
        let bbox = input.transform.scale_coords(&inf_bbox.as_array());
        dets.push(Detection::new(inf_bbox.as_array(), bbox, score, class));
    }

    build_direct_boxes(input, &dets)
}

pub(crate) fn postprocess_end2end_segment(
    input: &YoloPostprocessInputRef,
) -> (Option<Boxes>, Option<Polygons>) {
    let num_masks = input
        .proto
        .as_ref()
        .map(|p| p.channels())
        .unwrap_or(input.nm);
    let expected_features = 6 + num_masks;
    let Some((num_preds, feat_count)) = end2end_shape(input, expected_features) else {
        return (None, None);
    };
    if feat_count < 6 || feat_count - 6 != num_masks {
        tracing::warn!(
            "end2end segment: expected {expected_features} features, got {feat_count}"
        );
        return (None, None);
    }
    let layout = choose_end2end_layout(input, num_preds, feat_count);
    tracing::debug!(
        "end2end_seg: num_preds={} feat_count={} expected_features={} layout={:?}",
        num_preds, feat_count, expected_features, layout
    );

    let mut dets = Vec::new();
    for pred in 0..num_preds {
        if dets.len() >= input.nms.max_det {
            break;
        }
        let score = end2end_value(input, layout, num_preds, feat_count, pred, 4);
        let raw_class = end2end_value(input, layout, num_preds, feat_count, pred, 5);
        tracing::trace!(
            "end2end_seg pred={}: score={:.6} class_raw={:.6} valid_score={} valid_class={:?} thresh={}",
            pred, score, raw_class,
            valid_score(score),
            valid_class(raw_class, input.names.len()),
            input.nms.confidence_threshold
        );
        if !valid_score(score) || score <= input.nms.confidence_threshold {
            continue;
        }
        let Some(class) = valid_class(raw_class, input.names.len()) else {
            continue;
        };
        let inference_bbox = [
            end2end_value(input, layout, num_preds, feat_count, pred, 0),
            end2end_value(input, layout, num_preds, feat_count, pred, 1),
            end2end_value(input, layout, num_preds, feat_count, pred, 2),
            end2end_value(input, layout, num_preds, feat_count, pred, 3),
        ];
        let inf_bbox = mana_core::Bbox::from(inference_bbox);
        if !inf_bbox.is_valid() {
            continue;
        }
        let bbox = input.transform.scale_coords(&inf_bbox.as_array());
        let coeffs: Vec<f32> = (0..num_masks)
            .map(|m| end2end_value(input, layout, num_preds, feat_count, pred, 6 + m))
            .collect();
        let mut det = Detection::new(inf_bbox.as_array(), bbox, score, class);
        det.mask_coeffs = coeffs;
        dets.push(det);
    }

    if dets.is_empty() {
        return (None, None);
    }

    // No NMS — end2end models apply it internally.
    // Build boxes directly from the filtered detections.
    let keep: Vec<usize> = (0..dets.len()).collect();
    let boxes_data = boxes_from_dets(&dets, &input.transform);
    let boxes = Boxes::new(boxes_data, input.transform.orig_shape);

    let polygons = if let Some(ref proto) = input.proto {
        let spatial = input.spatial();
        mask::build_polygons(
            &spatial,
            &dets,
            &keep,
            boxes.len(),
            proto,
            input.filter_isolated_fragments,
            input.min_component_area,
            input.min_bbox_dim,
        )
    } else {
        tracing::warn!("end2end segment: protos tensor missing, skipping polygon extraction");
        None
    };

    (Some(boxes), polygons)
}

pub(crate) fn postprocess_end2end_pose(
    input: &YoloPostprocessInputRef,
) -> (Option<Boxes>, Option<Keypoints>) {
    let (num_keypoints, kpt_dim) = input.kpt_shape.unwrap_or_else(|| {
        tracing::warn!("end2end pose: kpt_shape is None, defaulting to (17, 3)");
        (17, 3)
    });

    if num_keypoints == 0 || kpt_dim != 3 {
        tracing::warn!(
            "end2end pose: unsupported keypoint shape ({num_keypoints}, {kpt_dim})"
        );
        return (None, None);
    }

    let expected_features = 6 + num_keypoints * 3;
    let Some((num_preds, feat_count)) = end2end_shape(input, expected_features) else {
        return (None, None);
    };
    if feat_count != expected_features {
        tracing::warn!(
            "end2end pose: expected {expected_features} features, got {feat_count}"
        );
        return (None, None);
    }
    let layout = choose_end2end_layout(input, num_preds, feat_count);

    let dets = build_end2end_pose_detections(input, num_preds, feat_count, layout, num_keypoints);
    build_direct_results(input, &dets, num_keypoints)
}

pub(crate) fn build_end2end_pose_detections(
    input: &YoloPostprocessInputRef,
    num_preds: usize,
    feat_count: usize,
    layout: End2EndLayout,
    num_keypoints: usize,
) -> Vec<Detection> {
    let mut dets = Vec::new();
    for pred in 0..num_preds {
        if dets.len() >= input.nms.max_det {
            break;
        }
        let score = end2end_value(input, layout, num_preds, feat_count, pred, 4);
        if !valid_score(score) || score <= input.nms.confidence_threshold {
            continue;
        }
        let raw_class = end2end_value(input, layout, num_preds, feat_count, pred, 5);
        let Some(class) = valid_class(raw_class, input.names.len()) else {
            continue;
        };
        let inference_bbox = [
            end2end_value(input, layout, num_preds, feat_count, pred, 0),
            end2end_value(input, layout, num_preds, feat_count, pred, 1),
            end2end_value(input, layout, num_preds, feat_count, pred, 2),
            end2end_value(input, layout, num_preds, feat_count, pred, 3),
        ];
        let inf_bbox = mana_core::Bbox::from(inference_bbox);
        if !inf_bbox.is_valid() {
            continue;
        }

        let mut keypoints = Vec::with_capacity(num_keypoints);
        let mut valid = true;
        for k in 0..num_keypoints {
            let off = 6 + k * 3;
            let x = end2end_value(input, layout, num_preds, feat_count, pred, off);
            let y = end2end_value(input, layout, num_preds, feat_count, pred, off + 1);
            let conf = end2end_value(input, layout, num_preds, feat_count, pred, off + 2);
            if !x.is_finite() || !y.is_finite() || !valid_score(conf) {
                valid = false;
                break;
            }
            let mapped = input.transform.scale_coords(&[x, y, x, y]);
            keypoints.push([
                mapped[0].clamp(0.0, input.transform.orig_shape.w as f32),
                mapped[1].clamp(0.0, input.transform.orig_shape.h as f32),
                conf,
            ]);
        }
        if !valid {
            continue;
        }

        let bbox = input.transform.scale_coords(&inference_bbox);
        let mut det = Detection::new(inference_bbox, bbox, score, class);
        det.keypoints = keypoints;
        dets.push(det);
    }

    dets
}

// ── Shared utilities (used by crate::pose::end2end as well) ─────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End2EndLayout {
    RowMajor,
    FeatureMajor,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayoutQuality {
    pub(crate) valid_scores: usize,
    pub(crate) valid_classes: usize,
    pub(crate) detections: usize,
}

pub(crate) fn end2end_shape(input: &YoloPostprocessInputRef, expected_features: usize) -> Option<(usize, usize)> {
    let (a, b) = match input.output_shape.as_slice() {
        [a, b] => (*a, *b),
        [1, a, b] => (*a, *b),
        _ => {
            tracing::warn!(
                "end2end: unsupported shape {:?}",
                input.output_shape
            );
            return None;
        }
    };
    let (num_preds, feat_count) = if b == expected_features {
        (a, b)
    } else if a == expected_features {
        (b, a)
    } else {
        (a, b)
    };
    if num_preds == 0 || feat_count == 0 || a.checked_mul(b) != Some(input.output.len()) {
        tracing::warn!(
            "end2end: inconsistent shape {:?}",
            input.output_shape
        );
        return None;
    }
    Some((num_preds, feat_count))
}

pub(crate) fn choose_end2end_layout(
    input: &YoloPostprocessInputRef,
    num_preds: usize,
    feat_count: usize,
) -> End2EndLayout {
    let row = layout_quality(input, End2EndLayout::RowMajor, num_preds, feat_count);
    let feature = layout_quality(input, End2EndLayout::FeatureMajor, num_preds, feat_count);
    if layout_better(feature, row, num_preds) {
        tracing::debug!(
            ?row,
            ?feature,
            "end2end: using feature-major output layout"
        );
        End2EndLayout::FeatureMajor
    } else {
        End2EndLayout::RowMajor
    }
}

pub(crate) fn layout_better(candidate: LayoutQuality, current: LayoutQuality, num_preds: usize) -> bool {
    let candidate_valid = candidate.valid_scores + candidate.valid_classes;
    let current_valid = current.valid_scores + current.valid_classes;
    let margin = (num_preds / 10).max(1);
    candidate_valid > current_valid + margin
        || (candidate_valid >= current_valid && candidate.detections > 0 && current.detections == 0)
}

pub(crate) fn layout_quality(
    input: &YoloPostprocessInputRef,
    layout: End2EndLayout,
    num_preds: usize,
    feat_count: usize,
) -> LayoutQuality {
    let mut quality = LayoutQuality {
        valid_scores: 0,
        valid_classes: 0,
        detections: 0,
    };
    for pred in 0..num_preds {
        let score = end2end_value(input, layout, num_preds, feat_count, pred, 4);
        if valid_score(score) {
            quality.valid_scores += 1;
        }
        let class = end2end_value(input, layout, num_preds, feat_count, pred, 5);
        if valid_class(class, input.names.len()).is_some() {
            quality.valid_classes += 1;
        }
        if score > input.nms.confidence_threshold
            && valid_score(score)
            && valid_class(class, input.names.len()).is_some()
        {
            quality.detections += 1;
        }
    }
    quality
}

pub(crate) fn end2end_value(
    input: &YoloPostprocessInputRef,
    layout: End2EndLayout,
    num_preds: usize,
    feat_count: usize,
    pred: usize,
    feature: usize,
) -> f32 {
    let index = match layout {
        End2EndLayout::RowMajor => pred * feat_count + feature,
        End2EndLayout::FeatureMajor => feature * num_preds + pred,
    };
    input.output[index]
}

pub(crate) fn valid_score(raw: f32) -> bool {
    raw.is_finite() && (0.0..=1.0).contains(&raw)
}

pub(crate) fn valid_class(raw: f32, num_classes: usize) -> Option<usize> {
    if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
        return None;
    }
    let class = raw as usize;
    (class < num_classes).then_some(class)
}

fn build_direct_boxes(
    input: &YoloPostprocessInputRef,
    dets: &[Detection],
) -> Option<Boxes> {
    if dets.is_empty() {
        return None;
    }
    let boxes_data = boxes_from_dets(dets, &input.transform);
    Some(Boxes::new(boxes_data, input.transform.orig_shape))
}

fn boxes_from_dets(dets: &[Detection], transform: &mana_geometry::Transform) -> ndarray::Array2<f32> {
    use ndarray::Array2;
    let mut data = Array2::zeros((dets.len(), 6));
    for (i, det) in dets.iter().enumerate() {
        let bbox = transform.clip_bbox(&det.bbox);
        for col in 0..4 {
            data[[i, col]] = bbox.as_array()[col];
        }
        data[[i, 4]] = det.score;
        data[[i, 5]] = det.class as f32;
    }
    data
}

pub(crate) fn build_direct_results(
    input: &YoloPostprocessInputRef,
    dets: &[Detection],
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    if dets.is_empty() {
        return (None, None);
    }
    use ndarray::Array2;
    let mut boxes_data = Array2::zeros((dets.len(), 6));
    let mut kpt_data = Array2::zeros((dets.len(), num_keypoints * 3));

    for (i, det) in dets.iter().enumerate() {
        let bbox = input.transform.clip_bbox(&det.bbox);
        for col in 0..4 {
            boxes_data[[i, col]] = bbox.as_array()[col];
        }
        boxes_data[[i, 4]] = det.score;
        boxes_data[[i, 5]] = det.class as f32;

        for (k, kp) in det.keypoints.iter().enumerate() {
            let off = k * 3;
            kpt_data[[i, off]] = kp[0];
            kpt_data[[i, off + 1]] = kp[1];
            kpt_data[[i, off + 2]] = kp[2];
        }
    }

    let shape = input.transform.orig_shape;
    (
        Some(Boxes::new(boxes_data, shape)),
        Some(Keypoints::new(kpt_data, shape, num_keypoints)),
    )
}
