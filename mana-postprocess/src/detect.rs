//! Detection post-processing — NMS'd bounding boxes.

use crate::extract::{
    extract_transposed_candidates, find_best_class_nontransposed, take_nontransposed_boxes,
    ScoreBuffer,
};
use crate::shape;
use mana_core::results::Boxes;

use super::YoloPostprocessInputRef;

pub(crate) fn postprocess_detect(input: &YoloPostprocessInputRef) -> Option<Boxes> {
    let sh = shape::parse_shape(&input.output_shape);
    if input.output.is_empty() || sh.num_preds == 0 {
        tracing::warn!(
            "detect: empty output or zero predictions (shape={:?})",
            input.output_shape
        );
        return None;
    }

    let actual_features = input.output.len() / sh.num_preds.max(1);
    let num_classes = actual_features.saturating_sub(4).max(1);
    if num_classes == 0 {
        tracing::warn!(
            "detect: could not determine num_classes from shape {:?}",
            input.output_shape
        );
        return None;
    }

    let candidates = if !sh.is_transposed {
        let mut buf = ScoreBuffer::default();
        find_best_class_nontransposed(&input.output, num_classes, sh.num_preds, &mut buf);
        take_nontransposed_boxes(
            &input.output,
            sh.num_preds,
            input.nms.confidence_threshold,
            &buf,
            &input.transform,
        )
    } else {
        extract_transposed_candidates(
            &input.output,
            sh.num_preds,
            num_classes,
            4 + num_classes,
            input.nms.confidence_threshold,
            &input.transform,
            |_, _| {},
        )
    };

    nms_and_clip(&candidates, input)
}

fn nms_and_clip(candidates: &[crate::Detection], input: &YoloPostprocessInputRef) -> Option<Boxes> {
    if candidates.is_empty() {
        tracing::info!("detect: no candidates above confidence threshold");
        return None;
    }

    let (data, _keep) = crate::extract::build_boxes_and_keep(
        candidates,
        input.nms.iou_threshold,
        input.nms.max_det,
        &input.transform,
    );

    if data.nrows() == 0 {
        return None;
    }

    Some(Boxes::new(data, input.transform.orig_shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_core::Dims;
    use mana_core::NmsParams;
    use mana_geometry::Transform;

    fn make_1class_3preds(
        cx: [f32; 3],
        cy: [f32; 3],
        w: [f32; 3],
        h: [f32; 3],
        scores: [f32; 3],
    ) -> Vec<f32> {
        let mut v = Vec::with_capacity(15);
        v.extend_from_slice(&cx);
        v.extend_from_slice(&cy);
        v.extend_from_slice(&w);
        v.extend_from_slice(&h);
        v.extend_from_slice(&scores);
        v
    }

    fn make_input(output: Vec<f32>, shape: Vec<usize>) -> YoloPostprocessInputRef {
        YoloPostprocessInputRef {
            output,
            output_shape: shape,
            end2end: false,
            kpt_shape: None,
            nm: 32,
            proto: None,
            transform: Transform::identity(mana_core::Dims::new(640, 640)),
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: std::sync::Arc::from(vec!["object".into()]),
            path: "test".into(),
            filter_isolated_fragments: false,
            debug_masks: false,
            debug_output_dir: None,
            min_component_area: 10,
            min_bbox_dim: 2.0,
        }
    }

    #[test]
    fn nms_suppresses_overlapping_same_class() {
        let output = make_1class_3preds(
            [320.0, 325.0, 100.0],
            [320.0, 325.0, 100.0],
            [64.0, 60.0, 50.0],
            [64.0, 60.0, 50.0],
            [0.9, 0.8, 0.7],
        );
        let shape = [1usize, 5, 3];
        let inp = make_input(output, shape.to_vec());
        let boxes = postprocess_detect(&inp).unwrap();
        assert_eq!(boxes.len(), 2);
        assert!((boxes.data[[0, 4]] - 0.9).abs() < 0.01);
    }

    #[test]
    fn below_confidence_returns_none() {
        let output = make_1class_3preds(
            [100.0, 200.0, 300.0],
            [100.0, 200.0, 300.0],
            [10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
            [0.1, 0.15, 0.2],
        );
        let shape = [1usize, 5, 3];
        let inp = make_input(output, shape.to_vec());
        assert!(postprocess_detect(&inp).is_none());
    }

    #[test]
    fn empty_output_returns_none() {
        let shape = [1usize, 0, 0];
        let inp = make_input(Vec::new(), shape.to_vec());
        assert!(postprocess_detect(&inp).is_none());
    }

    #[test]
    fn transposed_layout() {
        let mut output = vec![0.0f32; 10];
        output[0] = 200.0;
        output[1] = 200.0;
        output[2] = 50.0;
        output[3] = 50.0;
        output[4] = 0.95;
        output[5] = 400.0;
        output[6] = 400.0;
        output[7] = 30.0;
        output[8] = 30.0;
        output[9] = 0.85;
        let shape = [1usize, 2, 5];
        let inp = make_input(output, shape.to_vec());
        let boxes = postprocess_detect(&inp).unwrap();
        assert_eq!(boxes.len(), 2);
        assert!((boxes.data[[0, 4]] - 0.95).abs() < 0.01);
    }
}
