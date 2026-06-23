//! Pose post-processing - bounding boxes + COCO skeletal keypoints.

mod classic;
mod end2end;

use crate::YoloPostprocessInputRef;
use mana_core::results::{Boxes, Keypoints};
use ndarray::Array2;

pub(crate) fn postprocess_pose(
    input: &YoloPostprocessInputRef,
) -> (Option<Boxes>, Option<Keypoints>) {
    let (num_keypoints, kpt_dim) = input.kpt_shape.unwrap_or_else(|| {
        tracing::warn!("pose: kpt_shape is None, defaulting to (17, 3)");
        (17, 3)
    });

    if num_keypoints == 0 || kpt_dim != 3 {
        tracing::warn!(
            "pose: unsupported keypoint shape ({num_keypoints}, {kpt_dim}); expected Kx3"
        );
        return (None, None);
    }

    if input.end2end {
        end2end::postprocess_end2end(input, num_keypoints)
    } else {
        classic::postprocess_classic(input, num_keypoints)
    }
}

pub(super) fn build_results(
    input: &YoloPostprocessInputRef,
    boxes_data: Array2<f32>,
    selected: &[&crate::Detection],
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    let mut kpt_data = Array2::zeros((selected.len(), num_keypoints * 3));
    for (row, det) in selected.iter().enumerate() {
        for (k, keypoint) in det.keypoints.iter().enumerate() {
            let off = k * 3;
            kpt_data[[row, off]] = keypoint[0];
            kpt_data[[row, off + 1]] = keypoint[1];
            kpt_data[[row, off + 2]] = keypoint[2];
        }
    }
    let shape = input.transform.orig_shape;
    (
        Some(Boxes::new(boxes_data, shape)),
        Some(Keypoints::new(kpt_data, shape, num_keypoints)),
    )
}

pub(super) fn map_keypoint(input: &YoloPostprocessInputRef, x: f32, y: f32, confidence: f32) -> [f32; 3] {
    let mapped = input.transform.scale_coords(&[x, y, x, y]);
    [
        mapped[0].clamp(0.0, input.transform.orig_shape.w as f32),
        mapped[1].clamp(0.0, input.transform.orig_shape.h as f32),
        confidence,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn invalid_tensors_are_rejected_without_panic() {
        for (output, shape, end2end) in [
            (vec![0.0; 10], vec![1, 11, 1], false),
            (vec![0.0; 12], vec![1, 12, 1], true),
            (vec![0.0; 12], vec![2, 1, 12], true),
        ] {
            let mut inp = input(output, shape, Transform::identity(Dims::new(640, 640)));
            inp.end2end = end2end;
            let outcome = std::panic::catch_unwind(|| postprocess_pose(&inp));
            assert!(outcome.is_ok());
            let (boxes, keypoints) = outcome.unwrap();
            assert!(boxes.is_none());
            assert!(keypoints.is_none());
        }
    }
}
