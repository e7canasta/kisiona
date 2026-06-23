//! Segmentation post-processing — YOLO detection head parsing + dispatch to
//! mask-to-polygon pipeline in [`crate::mask`].

use crate::extract::{extract_transposed_candidates, find_best_class_nontransposed, ScoreBuffer};
use crate::mask;
use crate::mask::ProtoTensorOwned;
use crate::shape;
use crate::Detection;
use mana_core::results::{Boxes, Polygons};
use mana_geometry::xywh_to_xyxy;

use super::YoloPostprocessInputRef;

pub(crate) fn postprocess_segment(
    input: &YoloPostprocessInputRef,
) -> (Option<Boxes>, Option<Polygons>) {
    let Some(prepared) = prepare_segment(input) else {
        return (None, None);
    };

    let spatial = input.spatial();
    let polygons = if let Some(ref proto) = input.proto {
        mask::build_polygons(
            &spatial,
            &prepared.detections,
            &prepared.keep,
            prepared.boxes.len(),
            proto,
            input.filter_isolated_fragments,
            input.min_component_area,
            input.min_bbox_dim,
        )
    } else {
        tracing::warn!("segment: protos tensor missing, skipping polygon extraction");
        None
    };

    if input.debug_masks {
        if let Some(ref proto) = input.proto {
            debug_save_masks(input, &spatial, &prepared.detections, &prepared.keep, proto);
        }
    }

    (Some(prepared.boxes), polygons)
}

/// Save all instance masks as a single combined grayscale PNG.
///
/// Each detected instance is rendered at a distinct gray level so they can
/// be distinguished visually (lighter = later in NMS-kept order).
/// Saved to `debug_output_dir / {image_stem}_masks.png`.
fn debug_save_masks(
    input: &YoloPostprocessInputRef,
    spatial: &crate::SpatialContext,
    detections: &[Detection],
    keep: &[usize],
    proto: &ProtoTensorOwned,
) {
    use crate::mask::{combine_proto_logits, decode_inference_mask};
    use image::{GrayImage, Luma};
    use std::path::Path;

    let Some(ref out_dir) = input.debug_output_dir else {
        tracing::warn!("debug_masks: debug_output_dir not set, skipping mask debug image");
        return;
    };

    let stem = Path::new(&input.path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("debug");
    let w = spatial.inference_shape.w as u32;
    let h = spatial.inference_shape.h as u32;
    if w == 0 || h == 0 {
        return;
    }

    let n = keep.len();
    if n == 0 {
        return;
    }

    let proto_ref = proto.as_ref();

    let mut canvas = GrayImage::from_pixel(w, h, Luma([0u8]));

    for (order, &idx) in keep.iter().enumerate() {
        let det = &detections[idx];
        let logits = combine_proto_logits(&det.mask_coeffs, &proto_ref);
        let mask = decode_inference_mask(&logits, &proto_ref, spatial, &det.inference_bbox.as_array());

        let gray = ((order + 1) * 255 / (n + 1)) as u8;

        for (x, y, pixel) in mask.enumerate_pixels() {
            if pixel[0] > 128 {
                canvas.put_pixel(x, y, Luma([gray]));
            }
        }
    }

    let path = out_dir.join(format!("{stem}_masks.png"));
    if let Err(e) = canvas.save(&path) {
        tracing::warn!("debug_masks: failed to save {}: {e}", path.display());
    }
}

/// Postprocess a segmentation output, additionally returning per-instance
/// [`SegmentMaskDiagnostic`](mask::SegmentMaskDiagnostic)s (intermediate masks
/// and contours) for debugging and visual inspection tooling.
#[cfg(feature = "diagnostics")]
pub fn postprocess_segment_with_diagnostics(
    input: &YoloPostprocessInputRef,
) -> (
    Option<Boxes>,
    Option<Polygons>,
    Vec<mask::SegmentMaskDiagnostic>,
) {
    let Some(prepared) = prepare_segment(input) else {
        return (None, None, Vec::new());
    };

    let spatial = input.spatial();
    let (polygons, diagnostics) = if let Some(ref proto) = input.proto {
        mask::build_polygons_with_diagnostics(
            &spatial,
            &prepared.detections,
            &prepared.keep,
            prepared.boxes.len(),
            proto,
            input.filter_isolated_fragments,
            input.min_component_area,
            input.min_bbox_dim,
        )
    } else {
        tracing::warn!("segment: protos tensor missing, skipping polygon extraction");
        (None, Vec::new())
    };

    (Some(prepared.boxes), polygons, diagnostics)
}

struct PreparedSegment {
    detections: Vec<Detection>,
    keep: Vec<usize>,
    boxes: Boxes,
}

fn prepare_segment(input: &YoloPostprocessInputRef) -> Option<PreparedSegment> {
    let num_masks = input
        .proto
        .as_ref()
        .map(|p| p.channels())
        .unwrap_or(input.nm);

    let sh = shape::parse_shape(&input.output_shape);
    if input.output.is_empty() || sh.num_preds == 0 {
        tracing::warn!(
            "segment: empty output or zero predictions (shape={:?})",
            input.output_shape
        );
        return None;
    }

    let actual_features = input.output.len() / sh.num_preds.max(1);
    let num_classes = actual_features.saturating_sub(4 + num_masks).max(1);
    let feat_count = 4 + num_classes + num_masks;

    let dets = extract_candidates(
        input,
        num_classes,
        num_masks,
        sh.num_preds,
        feat_count,
        sh.is_transposed,
    );

    if dets.is_empty() {
        tracing::info!("segment: no candidates above confidence threshold");
        return None;
    }

    let (boxes_data, keep) = crate::extract::build_boxes_and_keep(
        &dets,
        input.nms.iou_threshold,
        input.nms.max_det,
        &input.transform,
    );
    let orig_shape = input.transform.orig_shape;

    Some(PreparedSegment {
        detections: dets,
        keep,
        boxes: Boxes::new(boxes_data, orig_shape),
    })
}

fn extract_candidates(
    input: &YoloPostprocessInputRef,
    num_classes: usize,
    num_masks: usize,
    num_preds: usize,
    feat_count: usize,
    is_transposed: bool,
) -> Vec<Detection> {
    let output = &input.output;
    let t = &input.transform;

    if !is_transposed {
        let mut buf = ScoreBuffer::default();
        find_best_class_nontransposed(output, num_classes, num_preds, &mut buf);

        let mut dets = Vec::new();
        for idx in 0..num_preds {
            if buf.max_scores[idx] <= input.nms.confidence_threshold {
                continue;
            }
            let cx = output[idx];
            let cy = output[num_preds + idx];
            let w = output[2 * num_preds + idx];
            let h = output[3 * num_preds + idx];
            let xyxy = xywh_to_xyxy(cx, cy, w, h);
            let bbox = t.scale_coords(&xyxy);

            let coeff_base = (4 + num_classes) * num_preds;
            let coeffs: Vec<f32> = (0..num_masks)
                .map(|m| {
                    let off = coeff_base + m * num_preds + idx;
                    output.get(off).copied()
                        .unwrap_or_else(|| panic!("mask coeff OOB: off={off} len={} — output tensor shorter than expected feat_count={feat_count}", output.len()))
                })
                .collect();

            let mut d = Detection::new(xyxy, bbox, buf.max_scores[idx], buf.max_classes[idx]);
            d.mask_coeffs = coeffs;
            dets.push(d);
        }
        dets
    } else {
        extract_transposed_candidates(
            output,
            num_preds,
            num_classes,
            feat_count,
            input.nms.confidence_threshold,
            t,
            |d, base| {
                let coeff_start = base + 4 + num_classes;
                d.mask_coeffs = (0..num_masks)
                    .map(|m| {
                        let off = coeff_start + m;
                        output.get(off).copied()
                            .unwrap_or_else(|| panic!("mask coeff OOB: off={off} len={} — output tensor shorter than expected", output.len()))
                    })
                    .collect();
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_core::{Dims, NmsParams};
    use mana_geometry::Transform;

    #[test]
    fn detect_without_protos() {
        let nm = 32;
        let num_preds = 2;
        let feat_count = 4 + 1 + nm;
        let mut output = vec![0.0f32; num_preds * feat_count];
        output[0] = 100.0;
        output[1] = 100.0;
        output[2] = 40.0;
        output[3] = 40.0;
        output[4] = 0.9;
        let base = feat_count;
        output[base] = 400.0;
        output[base + 1] = 400.0;
        output[base + 2] = 30.0;
        output[base + 3] = 30.0;
        output[base + 4] = 0.85;

        let shape = vec![1usize, num_preds, feat_count];
        let inp = YoloPostprocessInputRef {
            output,
            output_shape: shape,
            end2end: false,
            kpt_shape: None,
            nm: nm,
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
        };
        let (boxes, polygons) = postprocess_segment(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 2);
        assert!(polygons.is_none());
    }

    #[test]
    fn with_protos_generates_polygons() {
        let nm = 4;
        let num_preds = 1;
        let feat_count = 4 + 1 + nm;
        let mut output = vec![0.0f32; num_preds * feat_count];
        output[0] = 320.0;
        output[1] = 320.0;
        output[2] = 400.0;
        output[3] = 400.0;
        output[4] = 0.95;
        for m in 0..nm {
            output[5 + m] = 1.0;
        }

        let mw = 8u32;
        let mh = 8u32;
        let proto_size = nm * mh as usize * mw as usize;
        let protos: Vec<f32> = vec![1.0f32; proto_size];
        let proto_shape = vec![1usize, nm, mh as usize, mw as usize];

        let shape = vec![1usize, num_preds, feat_count];
        let inp = YoloPostprocessInputRef {
            output,
            output_shape: shape,
            end2end: false,
            kpt_shape: None,
            nm: nm,
            proto: Some(ProtoTensorOwned::new(protos, &proto_shape).expect("test proto")),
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
        };
        let (boxes, polygons) = postprocess_segment(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        let poly = polygons.unwrap();
        assert!(!poly.items.is_empty());
        assert!(poly.items[0].points.len() >= 3);
    }

    #[test]
    fn empty_output() {
        let shape = vec![1usize, 0, 0];
        let inp = YoloPostprocessInputRef {
            output: Vec::new(),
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
        };
        let (boxes, polygons) = postprocess_segment(&inp);
        assert!(boxes.is_none());
        assert!(polygons.is_none());
    }
}
