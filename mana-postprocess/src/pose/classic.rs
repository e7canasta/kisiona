use super::{build_results, map_keypoint};
use crate::extract::{find_best_class_nontransposed, ScoreBuffer};
use crate::shape;
use crate::Detection;
use crate::YoloPostprocessInputRef;
use mana_core::results::{Boxes, Keypoints};
use mana_geometry::xywh_to_xyxy;

pub(super) fn postprocess_classic(
    input: &YoloPostprocessInputRef,
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    let sh = shape::parse_shape(&input.output_shape);
    let Some(feat_count) = validated_feature_count(input, sh.num_preds) else {
        return (None, None);
    };
    let min_features = 4 + num_keypoints * 3;
    if feat_count <= min_features {
        tracing::warn!(
            "pose: insufficient classic features (got {feat_count}, need at least {})",
            min_features + 1
        );
        return (None, None);
    }
    let num_classes = feat_count - min_features;

    let dets = if sh.is_transposed {
        extract_classic_transposed(input, sh.num_preds, feat_count, num_classes, num_keypoints)
    } else {
        extract_classic_nontransposed(input, sh.num_preds, num_classes, num_keypoints)
    };
    build_nms_results(input, &dets, num_keypoints)
}

fn extract_classic_nontransposed(
    input: &YoloPostprocessInputRef,
    num_preds: usize,
    num_classes: usize,
    num_keypoints: usize,
) -> Vec<Detection> {
    let output = &input.output;
    let mut scores = ScoreBuffer::default();
    find_best_class_nontransposed(output, num_classes, num_preds, &mut scores);
    let kpt_base = (4 + num_classes) * num_preds;
    let mut dets = Vec::new();

    for idx in 0..num_preds {
        if scores.max_scores[idx] <= input.nms.confidence_threshold {
            continue;
        }
        let inference_bbox = xywh_to_xyxy(
            output[idx],
            output[num_preds + idx],
            output[2 * num_preds + idx],
            output[3 * num_preds + idx],
        );
        let bbox = input.transform.scale_coords(&inference_bbox);
        let mut det = Detection::new(
            inference_bbox,
            bbox,
            scores.max_scores[idx],
            scores.max_classes[idx],
        );
        for k in 0..num_keypoints {
            let off = kpt_base + k * 3 * num_preds + idx;
            det.keypoints.push(map_keypoint(
                input,
                output[off],
                output[off + num_preds],
                output[off + 2 * num_preds],
            ));
        }
        dets.push(det);
    }
    dets
}

fn extract_classic_transposed(
    input: &YoloPostprocessInputRef,
    num_preds: usize,
    feat_count: usize,
    num_classes: usize,
    num_keypoints: usize,
) -> Vec<Detection> {
    let mut dets = Vec::new();
    for row in input.output.chunks_exact(feat_count).take(num_preds) {
        let Some((class, score)) = row[4..4 + num_classes]
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, score)| score.is_finite())
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };
        if score <= input.nms.confidence_threshold {
            continue;
        }

        let inference_bbox = xywh_to_xyxy(row[0], row[1], row[2], row[3]);
        let bbox = input.transform.scale_coords(&inference_bbox);
        let mut det = Detection::new(inference_bbox, bbox, score, class);
        let kpt_base = 4 + num_classes;
        for k in 0..num_keypoints {
            let off = kpt_base + k * 3;
            det.keypoints
                .push(map_keypoint(input, row[off], row[off + 1], row[off + 2]));
        }
        dets.push(det);
    }
    dets
}

fn build_nms_results(
    input: &YoloPostprocessInputRef,
    dets: &[Detection],
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    if dets.is_empty() {
        return (None, None);
    }
    let (boxes_data, keep) = crate::extract::build_boxes_and_keep(
        dets,
        input.nms.iou_threshold,
        input.nms.max_det,
        &input.transform,
    );
    let selected: Vec<&Detection> = keep
        .iter()
        .take(boxes_data.nrows())
        .map(|&idx| &dets[idx])
        .collect();
    build_results(input, boxes_data, &selected, num_keypoints)
}

fn validated_feature_count(input: &YoloPostprocessInputRef, num_preds: usize) -> Option<usize> {
    if input.output.is_empty() || num_preds == 0 || !input.output.len().is_multiple_of(num_preds) {
        tracing::warn!(
            "pose: incompatible output shape {:?} for {} values",
            input.output_shape,
            input.output.len()
        );
        return None;
    }
    let feat_count = input.output.len() / num_preds;
    let shape_matches = match input.output_shape.as_slice() {
        [a, b] => (*a == feat_count && *b == num_preds) || (*a == num_preds && *b == feat_count),
        [1, a, b] => (*a == feat_count && *b == num_preds) || (*a == num_preds && *b == feat_count),
        _ => false,
    };
    if !shape_matches {
        tracing::warn!(
            "pose: unsupported or inconsistent shape {:?}",
            input.output_shape
        );
        return None;
    }
    Some(feat_count)
}

#[cfg(test)]
mod tests {
    use super::super::postprocess_pose;
    use crate::YoloPostprocessInputRef;
    use mana_core::{Dims, NmsParams};
    use mana_geometry::Transform;
    use std::sync::Arc;

    fn input(output: Vec<f32>, shape: Vec<usize>, transform: Transform) -> YoloPostprocessInputRef {
        YoloPostprocessInputRef {
            output,
            output_shape: shape,
            end2end: false,
            kpt_shape: Some((2, 3)),
            nm: 32,
            proto: None,
            transform,
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: Arc::from(vec!["person".into()]),
            path: "test".into(),
            filter_isolated_fragments: false,
            debug_masks: false,
            debug_output_dir: None,
            min_component_area: 10,
            min_bbox_dim: 2.0,
        }
    }

    fn classic_columns(predictions: &[[f32; 11]]) -> Vec<f32> {
        let mut output = vec![0.0; predictions.len() * 11];
        for (p, row) in predictions.iter().enumerate() {
            for f in 0..11 {
                output[f * predictions.len() + p] = row[f];
            }
        }
        output
    }

    #[test]
    fn classic_features_by_predictions() {
        let row = [
            200.0, 200.0, 50.0, 50.0, 0.95, 190.0, 190.0, 0.1, 210.0, 210.0, 0.8,
        ];
        let inp = input(
            classic_columns(&[row]),
            vec![1, 11, 1],
            Transform::identity(Dims::new(640, 640)),
        );
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 1);
        let keypoints = keypoints.unwrap();
        assert_eq!(keypoints.num_keypoints, 2);
        assert_eq!(
            keypoints.data[[0, 2]],
            0.1,
            "low-confidence keypoint must be retained"
        );
    }

    #[test]
    fn classic_predictions_by_features() {
        let row = [
            200.0, 200.0, 50.0, 50.0, 0.95, 190.0, 190.0, 0.9, 210.0, 210.0, 0.8,
        ];
        let inp = input(
            row.to_vec(),
            vec![1, 1, 11],
            Transform::identity(Dims::new(640, 640)),
        );
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 1);
        assert_eq!(keypoints.unwrap().data[[0, 3]], 210.0);
    }

    #[test]
    fn nms_keeps_keypoints_aligned_with_highest_score() {
        let high = [
            100.0, 100.0, 80.0, 80.0, 0.9, 11.0, 12.0, 0.7, 13.0, 14.0, 0.6,
        ];
        let low = [
            102.0, 102.0, 80.0, 80.0, 0.8, 51.0, 52.0, 0.7, 53.0, 54.0, 0.6,
        ];
        let inp = input(
            classic_columns(&[low, high]),
            vec![1, 11, 2],
            Transform::identity(Dims::new(640, 640)),
        );
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 1);
        assert_eq!(keypoints.unwrap().data[[0, 0]], 11.0);
    }
}
