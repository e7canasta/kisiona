use crate::end2end::{
    build_end2end_pose_detections, build_direct_results, choose_end2end_layout, end2end_shape,
};
use mana_core::results::{Boxes, Keypoints};

pub(super) fn postprocess_end2end(
    input: &crate::YoloPostprocessInputRef,
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    let expected_features = 6 + num_keypoints * 3;
    let Some((num_preds, feat_count)) = end2end_shape(input, expected_features) else {
        return (None, None);
    };
    if feat_count != expected_features {
        tracing::warn!(
            "pose: incompatible end-to-end shape {:?}; expected {expected_features} features",
            input.output_shape
        );
        return (None, None);
    }
    let layout = choose_end2end_layout(input, num_preds, feat_count);

    let dets = build_end2end_pose_detections(input, num_preds, feat_count, layout, num_keypoints);
    build_direct_results(input, &dets, num_keypoints)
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

    fn end2end_feature_major(rows: &[[f32; 12]]) -> Vec<f32> {
        let mut output = vec![0.0; rows.len() * 12];
        for (p, row) in rows.iter().enumerate() {
            for f in 0..12 {
                output[f * rows.len() + p] = row[f];
            }
        }
        output
    }

    #[test]
    fn end2end_maps_letterbox_and_crop_without_nms() {
        let transform = Transform {
            orig_shape: Dims::new(480, 800),
            scale: (0.5, 0.5),
            padding: (20.0, 10.0),
            crop_offset: (100.0, 50.0),
        };
        let mut inp = input(
            vec![
                60.0, 70.0, 160.0, 170.0, 0.9, 0.0, 60.0, 70.0, 0.01, 160.0, 170.0, 0.8,
            ],
            vec![1, 1, 12],
            transform,
        );
        inp.end2end = true;
        let (boxes, keypoints) = postprocess_pose(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(
            boxes.data.row(0).to_vec(),
            vec![200.0, 150.0, 400.0, 350.0, 0.9, 0.0]
        );
        let keypoints = keypoints.unwrap();
        assert_eq!(keypoints.data[[0, 0]], 200.0);
        assert_eq!(keypoints.data[[0, 1]], 150.0);
        assert_eq!(keypoints.data[[0, 2]], 0.01);
    }

    #[test]
    fn end2end_respects_max_det_and_validates_class() {
        let mut rows = Vec::new();
        for (score, class) in [(0.9, 3.0), (0.8, 0.0), (0.7, 0.0)] {
            rows.extend_from_slice(&[
                0.0, 0.0, 10.0, 10.0, score, class, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
            ]);
        }
        let mut inp = input(
            rows,
            vec![1, 3, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;
        inp.nms.max_det = 1;
        let (boxes, _) = postprocess_pose(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes.data[[0, 4]], 0.8);
    }

    #[test]
    fn end2end_does_not_run_nms() {
        let row = [
            0.0, 0.0, 100.0, 100.0, 0.9, 0.0, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
        ];
        let mut output = row.to_vec();
        output.extend_from_slice(&row);
        let mut inp = input(
            output,
            vec![1, 2, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 2);
        assert_eq!(keypoints.unwrap().len(), 2);
    }

    #[test]
    fn end2end_accepts_feature_major_data_with_row_major_shape() {
        let row = [
            10.0, 20.0, 110.0, 220.0, 0.9, 0.0, 30.0, 40.0, 0.1, 50.0, 60.0, 0.8,
        ];
        let low = [
            0.0, 0.0, 10.0, 10.0, 0.01, 0.0, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
        ];
        let mut inp = input(
            end2end_feature_major(&[row, low]),
            vec![1, 2, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;

        let (boxes, keypoints) = postprocess_pose(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(
            boxes.data.row(0).to_vec(),
            vec![10.0, 20.0, 110.0, 220.0, 0.9, 0.0]
        );
        let keypoints = keypoints.unwrap();
        assert_eq!(keypoints.data[[0, 0]], 30.0);
        assert_eq!(keypoints.data[[0, 5]], 0.8);
    }

    #[test]
    fn end2end_rejects_scores_outside_probability_range() {
        let rows = vec![
            0.0, 0.0, 100.0, 100.0, 4900.0, 0.0, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
        ];
        let mut inp = input(
            rows,
            vec![1, 1, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert!(boxes.is_none());
        assert!(keypoints.is_none());
    }
}
