//! Mask decoding and mask-to-polygon conversion for segmentation models.
//!
//! Split across submodules:
//! - [`proto`] — the prototype tensor and coefficient combination.
//! - [`decode`] — rasterizing binary instance masks from logits.
//! - this module — orchestration: NMS-kept detections → polygons (+ optional
//!   per-instance [`SegmentMaskDiagnostic`]s).

mod decode;
mod proto;

pub use decode::{decode_inference_mask, decode_original_mask};
pub use proto::{combine_proto_logits, ProtoTensor, ProtoTensorOwned};

use crate::Detection;
use crate::SpatialContext;
#[cfg(feature = "diagnostics")]
use image::GrayImage;
use mana_core::results::{BboxJson, Polygon, Polygons};
#[cfg(any(test, feature = "diagnostics"))]
use mana_image::count_foreground;
use mana_image::{all_connected_components, approximate_polygon_dp, arc_length, find_contours, ConnectedComponent};
use rayon::prelude::*;

/// Per-instance intermediate masks and contours produced by segmentation.
#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone)]
pub struct SegmentMaskDiagnostic {
    /// Position of this instance in the NMS-kept result list.
    pub detection_index: usize,
    /// Class ID.
    pub class: usize,
    /// Detection confidence.
    pub confidence: f32,
    /// Bounding box in letterboxed inference coordinates.
    pub bbox_inference: [f32; 4],
    /// Bounding box in original-image coordinates.
    pub bbox_original: [f32; 4],
    /// Complete binary instance mask in inference coordinates.
    pub inference_mask: GrayImage,
    /// Largest connected component selected for polygon extraction.
    pub inference_component_mask: GrayImage,
    /// Native-size binary mask decoded directly into original-image coordinates.
    pub original_mask: GrayImage,
    /// Unsimplified selected contour in inference coordinates.
    pub raw_contour_inference: Vec<(f32, f32)>,
    /// Douglas-Peucker polygon in inference coordinates.
    pub polygon_inference: Vec<(f32, f32)>,
    /// Unsimplified selected contour in original-image coordinates.
    pub raw_contour_original: Vec<(f32, f32)>,
    /// Douglas-Peucker polygon in original-image coordinates.
    pub polygon_original: Vec<(f32, f32)>,
    /// Foreground pixels in the complete inference mask.
    pub mask_area: u64,
    /// Foreground pixels in the selected connected component.
    pub component_area: u64,
}

struct DecodedInstance {
    polygon: Polygon,
    #[cfg(feature = "diagnostics")]
    diagnostic: SegmentMaskDiagnostic,
}

/// Minimum foreground pixel count for a connected component to be considered
/// as a polygon candidate, in **inference-space** pixels.
///
/// Speckle noise from the sigmoid threshold typically falls under 5 px.
/// Legitimate object fragments (chair arm, person's hand, bed corner) are
/// usually 10+ px at 640×640 inference resolution.
///
/// Tune per camera setup:
/// | Scenario                     | Suggested value |
/// |------------------------------|-----------------|
/// | Close-up (objects fill frame)| 200             |
/// | Room-scale (beds/chairs/ppl) | 100             |
/// | Wide scene (small objects)   | 50              |
/// | Debug (keep everything)      | 1               |

/// Minimum width and height (in **original-image** pixels) for a polygon's
/// tight bounding box.  Both dimensions must exceed this threshold;
/// single-dimension slivers (e.g. a 1×200 px line) pass.
///
/// Noise blobs rarely exceed 8 px in original coordinates at 1080p.
/// Legitimate object fragments (chair arm, headrest edge) are 15+ px.

/// Build segmentation polygons for the NMS-kept detections.
pub(crate) fn build_polygons(
    spatial: &SpatialContext,
    dets: &[Detection],
    keep: &[usize],
    num_kept: usize,
    proto: &ProtoTensorOwned,
    filter_isolated_fragments: bool,
    min_component_area: u64,
    min_bbox_dim: f32,
) -> Option<Polygons> {
    let proto = proto.as_ref();

    let all_bboxes: Vec<[f32; 4]> = keep
        .iter()
        .take(num_kept)
        .map(|&idx| dets[idx].bbox.as_array())
        .collect();

    // Phase 1: decode every detection in parallel.
    let instances_grouped: Vec<Vec<DecodedInstance>> = keep
        .par_iter()
        .take(num_kept)
        .enumerate()
        .map(|(detection_index, &candidate_index)| {
            decode_detection(spatial, &dets[candidate_index], detection_index, proto, min_component_area, min_bbox_dim)
        })
        .collect();

    // Phase 2: filter isolated child fragments and flatten.
    //
    // Instances are ordered by component area (largest first) inside
    // each detection, so instance 0 is the main object and kept
    // unconditionally.  Subsequent (child) instances are dropped when
    // their tight bounding box does not intersect any *other*
    // detection's bbox — an isolated blob that belongs to no other
    // object is almost certainly mask-decoder noise.
    let items: Vec<Polygon> = instances_grouped
        .into_iter()
        .enumerate()
        .flat_map(|(det_index, instances)| {
            let mut kept: Vec<Polygon> = Vec::with_capacity(instances.len());
            for (i, instance) in instances.into_iter().enumerate() {
                let is_main = i == 0;
                if !is_main
                    && filter_isolated_fragments
                    && !overlaps_any_other(&instance.polygon.bbox, &all_bboxes, det_index)
                {
                    continue;
                }
                kept.push(instance.polygon);
            }
            kept
        })
        .collect();

    polygons_from_items(items, spatial.transform.orig_shape)
}

/// Build polygons and retain the intermediate masks used to produce them.
#[cfg(feature = "diagnostics")]
pub(crate) fn build_polygons_with_diagnostics(
    spatial: &SpatialContext,
    dets: &[Detection],
    keep: &[usize],
    num_kept: usize,
    proto: &ProtoTensorOwned,
    filter_isolated_fragments: bool,
    min_component_area: u64,
    min_bbox_dim: f32,
) -> (Option<Polygons>, Vec<SegmentMaskDiagnostic>) {
    let proto = proto.as_ref();

    let all_bboxes: Vec<[f32; 4]> = keep
        .iter()
        .take(num_kept)
        .map(|&idx| dets[idx].bbox.as_array())
        .collect();

    let instances_grouped: Vec<Vec<DecodedInstance>> = keep
        .par_iter()
        .take(num_kept)
        .enumerate()
        .map(|(detection_index, &candidate_index)| {
            decode_detection(spatial, &dets[candidate_index], detection_index, proto, min_component_area, min_bbox_dim)
        })
        .collect();

    let mut items = Vec::new();
    let mut diagnostics = Vec::new();
    for (det_index, instances) in instances_grouped.into_iter().enumerate() {
        for (i, instance) in instances.into_iter().enumerate() {
            let is_main = i == 0;
            if !is_main
                && filter_isolated_fragments
                && !overlaps_any_other(&instance.polygon.bbox, &all_bboxes, det_index)
            {
                continue;
            }
            items.push(instance.polygon);
            diagnostics.push(instance.diagnostic);
        }
    }

    (polygons_from_items(items, spatial.transform.orig_shape), diagnostics)
}

fn polygons_from_items(items: Vec<Polygon>, orig_shape: mana_core::Dims) -> Option<Polygons> {
    if items.is_empty() {
        None
    } else {
        Some(Polygons::new(items, orig_shape))
    }
}

fn overlaps_any_other(bbox: &BboxJson, all_bboxes: &[[f32; 4]], skip: usize) -> bool {
    all_bboxes.iter().enumerate().any(|(i, other)| {
        i != skip
            && bbox.x1 < other[2]
            && bbox.x2 > other[0]
            && bbox.y1 < other[3]
            && bbox.y2 > other[1]
    })
}

/// Wraps the whole non-zero area of a mask as a single [`ConnectedComponent`].
///
/// Used as a short-circuit when `min_component_area == 0` to avoid the
/// O(w·h) connected-components scan on masks that may contain thousands of
/// isolated pixels (typical of noisy DETR mask logit maps).
pub(crate) fn wrap_mask_as_single_component(mask: &image::GrayImage) -> Vec<ConnectedComponent> {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let mut min_x = w;
    let mut max_x = 0u32;
    let mut min_y = h;
    let mut max_y = 0u32;
    let mut area = 0u64;

    for (x, y, pixel) in mask.enumerate_pixels() {
        if pixel[0] != 0 {
            area += 1;
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }

    if area == 0 {
        return Vec::new();
    }

    let crop_w = max_x - min_x + 1;
    let crop_h = max_y - min_y + 1;
    let mut output = image::GrayImage::new(crop_w, crop_h);

    for (x, y, pixel) in mask.enumerate_pixels() {
        if pixel[0] != 0 {
            output.put_pixel(x - min_x, y - min_y, image::Luma([255]));
        }
    }

    vec![ConnectedComponent {
        mask: output,
        area,
        crop_offset: (min_x, min_y),
    }]
}

fn decode_detection(
    spatial: &SpatialContext,
    detection: &Detection,
    #[allow(unused_variables)] detection_index: usize,
    proto: ProtoTensor<'_>,
    min_component_area: u64,
    min_bbox_dim: f32,
) -> Vec<DecodedInstance> {
    if detection.mask_coeffs.len() != proto.channels() {
        tracing::warn!(
            "segment: mask coefficient count {} does not match proto channels {}",
            detection.mask_coeffs.len(),
            proto.channels()
        );
        return Vec::new();
    }

    let logits = combine_proto_logits(&detection.mask_coeffs, &proto);
    let inference_mask = decode_inference_mask(&logits, &proto, spatial, &detection.inference_bbox.as_array());
    let mut components = if min_component_area == 0 {
        wrap_mask_as_single_component(&inference_mask)
    } else {
        all_connected_components(&inference_mask, min_component_area)
    };
    if components.is_empty() {
        return Vec::new();
    }
    components.sort_by_key(|c| std::cmp::Reverse(c.area));

    #[cfg(feature = "diagnostics")]
    let clipped_bbox = spatial.transform.clip_bbox(&detection.bbox).as_array();
    #[cfg(feature = "diagnostics")]
    let original_mask = decode_original_mask(&logits, &proto, spatial, &clipped_bbox);
    #[cfg(feature = "diagnostics")]
    let mask_area = count_foreground(&inference_mask);

    let mut instances = Vec::with_capacity(components.len());

    for component in components {
        let contours = find_contours(&component.mask);
        let Some(outer) = contours.first() else { continue };
        if outer.points.len() < 3 {
            continue;
        }

        let (off_x, off_y) = component.crop_offset;
        let outer_global: Vec<(u32, u32)> = outer
            .points
            .iter()
            .map(|&(cx, cy)| (cx + off_x, cy + off_y))
            .collect();

        let epsilon = (arc_length(&outer_global, true) * 0.002).max(1.0);
        let simplified = approximate_polygon_dp(&outer_global, epsilon, true);
        if simplified.len() < 3 {
            continue;
        }

        let polygon_original = spatial.transform.map_contour(&simplified);
        if polygon_original.len() < 3 {
            continue;
        }

        let tight_bbox = {
            let mut min_x = f32::MAX;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::MAX;
            let mut max_y = f32::NEG_INFINITY;
            for &(px, py) in &polygon_original {
                if px < min_x { min_x = px; }
                if px > max_x { max_x = px; }
                if py < min_y { min_y = py; }
                if py > max_y { max_y = py; }
            }
            BboxJson { x1: min_x, y1: min_y, x2: max_x, y2: max_y }
        };

        let bbox_w = tight_bbox.x2 - tight_bbox.x1;
        let bbox_h = tight_bbox.y2 - tight_bbox.y1;
        if bbox_w < min_bbox_dim && bbox_h < min_bbox_dim {
            continue;
        }

        #[cfg(feature = "diagnostics")]
        let polygon_original_for_diag = polygon_original.clone();

        let polygon = Polygon {
            points: polygon_original,
            class: detection.class,
            confidence: detection.score,
            bbox: tight_bbox,
        };

        #[cfg(feature = "diagnostics")]
        let diagnostic = {
            let raw_contour_inference = outer_global
                .iter()
                .map(|&(x, y)| (x as f32, y as f32))
                .collect();
            let polygon_inference = simplified
                .iter()
                .map(|&(x, y)| (x as f32, y as f32))
                .collect();
            let raw_contour_original = spatial.transform.map_contour(&outer_global);

            SegmentMaskDiagnostic {
                detection_index,
                class: detection.class,
                confidence: detection.score,
                bbox_inference: detection.inference_bbox
                    .clip_to(spatial.inference_shape.w, spatial.inference_shape.h)
                    .as_array(),
                bbox_original: clipped_bbox,
                inference_mask: inference_mask.clone(),
                inference_component_mask: component.mask,
                original_mask: original_mask.clone(),
                raw_contour_inference,
                polygon_inference,
                raw_contour_original,
                polygon_original: polygon_original_for_diag,
                mask_area,
                component_area: component.area,
            }
        };

        instances.push(DecodedInstance {
            polygon,
            #[cfg(feature = "diagnostics")]
            diagnostic,
        });
    }

    instances
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_core::Dims;
    use mana_geometry::Transform;
    use mana_image::find_contours;

    fn make_spatial(transform: Transform, inference_shape: Dims) -> SpatialContext {
        SpatialContext {
            transform,
            inference_shape,
        }
    }

    #[test]
    fn zero_logits_are_background() {
        let spatial = make_spatial(Transform::identity(Dims::new(8, 8)), Dims::new(8, 8));
        let proto_data = vec![0.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![0.0; 16];
        let mask = decode_inference_mask(&logits, &proto, &spatial, &[0.0, 0.0, 8.0, 8.0]);
        assert_eq!(count_foreground(&mask), 0);
    }

    #[test]
    fn inference_mask_is_cropped_to_bbox() {
        let spatial = make_spatial(Transform::identity(Dims::new(8, 8)), Dims::new(8, 8));
        let proto_data = vec![10.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![10.0; 16];
        let mask = decode_inference_mask(&logits, &proto, &spatial, &[2.0, 1.0, 6.0, 5.0]);
        assert_eq!(count_foreground(&mask), 16);
        assert_eq!(mask.get_pixel(1, 2)[0], 0);
        assert_eq!(mask.get_pixel(2, 1)[0], 255);
    }

    #[test]
    fn letterbox_padding_is_always_background() {
        let transform = Transform {
            orig_shape: Dims::new(4, 8),
            scale: (1.0, 1.0),
            padding: (2.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(8, 8));
        let proto_data = vec![10.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![10.0; 16];
        let mask = decode_inference_mask(&logits, &proto, &spatial, &[0.0, 0.0, 8.0, 8.0]);
        assert_eq!(count_foreground(&mask), 32);
        assert_eq!(mask.get_pixel(4, 1)[0], 0);
        assert_eq!(mask.get_pixel(4, 2)[0], 255);
        assert_eq!(mask.get_pixel(4, 6)[0], 0);
    }

    #[test]
    fn original_mask_respects_original_bbox() {
        let transform = Transform {
            orig_shape: Dims::new(4, 8),
            scale: (1.0, 1.0),
            padding: (2.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(8, 8));
        let proto_data = vec![10.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![10.0; 16];
        let mask = decode_original_mask(&logits, &proto, &spatial, &[2.0, 1.0, 6.0, 4.0]);
        assert_eq!(count_foreground(&mask), 12);
    }

    #[test]
    fn decode_detection_produces_polygon_per_component() {
        let spatial = make_spatial(Transform::identity(Dims::new(640, 640)), Dims::new(640, 640));

        let mw = 160u32;
        let mh = 160u32;
        let mut proto_data = vec![0.0f32; (mh * mw) as usize];
        // Blob A: 10×10 at proto rows 30..40, cols 30..40
        for r in 30u32..41u32 {
            for c in 30u32..41u32 {
                proto_data[r as usize * mw as usize + c as usize] = 10.0;
            }
        }
        // Blob B: 10×10 at proto rows 100..110, cols 100..110
        for r in 100u32..111u32 {
            for c in 100u32..111u32 {
                proto_data[r as usize * mw as usize + c as usize] = 10.0;
            }
        }

        let proto = ProtoTensor::new(&proto_data, &[1, 1, mh as usize, mw as usize]).unwrap();

        let detection = Detection {
            inference_bbox: [0.0, 0.0, 640.0, 640.0].into(),
            bbox: [0.0, 0.0, 640.0, 640.0].into(),
            score: 0.95,
            class: 0,
            mask_coeffs: vec![1.0f32],
            keypoints: Vec::new(),
        };

        let instances = decode_detection(&spatial, &detection, 0, proto, 50, 5.0);
        assert_eq!(
            instances.len(),
            2,
            "two disconnected blobs should produce 2 polygons"
        );

        let bbox0 = &instances[0].polygon.bbox;
        let bbox1 = &instances[1].polygon.bbox;
        let cx0 = (bbox0.x1 + bbox0.x2) / 2.0;
        let cy0 = (bbox0.y1 + bbox0.y2) / 2.0;
        let cx1 = (bbox1.x1 + bbox1.x2) / 2.0;
        let cy1 = (bbox1.y1 + bbox1.y2) / 2.0;
        assert!(
            (cx0 - cx1).abs() > 100.0,
            "polygon centers far apart in X: {cx0} vs {cx1}"
        );
        assert!(
            (cy0 - cy1).abs() > 100.0,
            "polygon centers far apart in Y: {cy0} vs {cy1}"
        );
    }

    /// Roundtrip: mask → contour → polygon → raster → compare.
    ///
    /// Verifies that the full pipeline (decode, contour extraction, DP
    /// simplification, coordinate mapping, inverse mapping, rasterization)
    /// preserves the mask shape with IoU ≥ 0.97.  Uses only synthetic
    /// proto data — no OpenVINO needed.
    #[test]
    fn roundtrip_mask_to_polygon_to_mask() {
        // ── Setup: letterbox 1920×1080 → 640×640 ──────────────────
        let transform = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.33333334, 0.33333334),
            padding: (140.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(640, 640));

        // ── Proto: 2 channels, 160×160. Channel 0 activates a rectangle ──
        let mw = 160u32;
        let mh = 160u32;
        let nm = 2usize;
        let proto_size = (mh * mw) as usize;
        let mut proto_data = vec![0.0f32; nm * proto_size];
        // Blob in channel 0: rows 60-80, cols 50-70
        // After letterbox crop (pad_top=140 → crop_y=35), blob rows are
        // 60-80 in proto → (60-35)*4=100 .. (80-35)*4=180 in inference.
        // Blob cols 50-70 → (50-0)*4=200 .. (70-0)*4=280 in inference.
        for r in 60u32..81u32 {
            for c in 50u32..71u32 {
                proto_data[r as usize * mw as usize + c as usize] = 10.0;
            }
        }

        let proto = ProtoTensor::new(&proto_data, &[1, nm, mh as usize, mw as usize])
            .expect("proto should be valid");

        // Coefficients: 1.0 on channel 0, 0.0 on channel 1
        let coeffs = vec![1.0f32, 0.0];

        // ── Decode inference mask ──────────────────────────────────
        let logits = combine_proto_logits(&coeffs, &proto);
        let inference_mask = decode_inference_mask(
            &logits,
            &proto,
            &spatial,
            &[0.0, 0.0, 640.0, 640.0], // full-image bbox
        );
        let fg_original = count_foreground(&inference_mask);
        assert!(
            fg_original > 100,
            "should have foreground pixels, got {fg_original}"
        );

        // ── Extract contour, simplify, map → original coords ──────
        let component = all_connected_components(&inference_mask, 1)
            .into_iter()
            .next()
            .expect("should find component");
        let contours = find_contours(&component.mask);
        let outer = contours.first().expect("should have contour");
        let (off_x, off_y) = component.crop_offset;
        let outer_global: Vec<(u32, u32)> = outer
            .points
            .iter()
            .map(|&(cx, cy)| (cx + off_x, cy + off_y))
            .collect();
        let epsilon = (arc_length(&outer_global, true) * 0.002).max(1.0);
        let simplified = approximate_polygon_dp(&outer_global, epsilon, true);
        let polygon_original = spatial.transform.map_contour(&simplified);

        // ── Inverse map → inference coords, rasterize ─────────────
        let poly_infer = spatial.transform.inverse_map_contour(
            &polygon_original,
            spatial.inference_shape.w,
            spatial.inference_shape.h,
        );
        let poly_f32: Vec<(f32, f32)> = poly_infer
            .iter()
            .map(|&(x, y)| (x as f32, y as f32))
            .collect();
        let rasterized = mana_image::rasterize_polygon(
            spatial.inference_shape.w,
            spatial.inference_shape.h,
            &poly_f32,
        );

        // ── Verify IoU ≥ 0.98 ─────────────────────────────────────
        let intersection: u64 = inference_mask
            .pixels()
            .zip(rasterized.pixels())
            .map(|(a, b)| ((a.0[0] > 128) && (b.0[0] > 128)) as u64)
            .sum();
        let union: u64 = inference_mask
            .pixels()
            .zip(rasterized.pixels())
            .map(|(a, b)| ((a.0[0] > 128) || (b.0[0] > 128)) as u64)
            .sum();
        let iou = if union > 0 {
            intersection as f64 / union as f64
        } else {
            1.0
        };
        assert!(
            iou >= 0.97,
            "roundtrip IoU {iou:.4} below threshold 0.97; fg_original={fg_original}, fg_rasterized={}",
            count_foreground(&rasterized),
        );
    }

    /// When `min_bbox_dim` rejects a component whose mapped tight bbox is
    /// too small in both dimensions, the detection produces zero polygons.
    /// Uses a scale‑up transform (scale > 1.0) so inference pixels map to
    /// sub‑pixel original distances, making the bbox minute.
    #[test]
    fn bbox_dimension_filter_rejects_tiny_polygons() {
        // orig: 320×180, letterbox → 640×640 at scale 2.0.
        let transform = Transform {
            orig_shape: Dims::new(180, 320),
            scale: (2.0, 2.0),
            padding: (140.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(640, 640));

        let mw = 160u32;
        let mh = 160u32;

        // ── Case A: 2×2 proto blob → ~11×11 inference → ~5.5×5.5 original ──
        //   With min_bbox_dim=7, both dimensions < 7 → filtered.
        {
            let mut proto = vec![0.0f32; (mh * mw) as usize];
            for r in 39u32..41u32 {
                for c in 79u32..81u32 {
                    proto[r as usize * mw as usize + c as usize] = 10.0;
                }
            }

            let proto = ProtoTensor::new(&proto, &[1, 1, mh as usize, mw as usize]).unwrap();
            let detection = Detection {
                inference_bbox: [0.0, 0.0, 640.0, 640.0].into(),
                bbox: [0.0, 0.0, 180.0, 320.0].into(),
                score: 0.95,
                class: 0,
                mask_coeffs: vec![1.0f32],
                keypoints: Vec::new(),
            };
            let instances = decode_detection(&spatial, &detection, 0, proto, 10, 7.0);
            assert!(
                instances.is_empty(),
                "2×2 proto blob should be rejected by min_bbox_dim=7"
            );
        }

        // ── Case B: 6×6 proto blob → 24×24 inference → ~12×12 original ──
        //   Both original dimensions ≈ 12 ≥ min_bbox_dim(2) → kept.
        {
            let mut proto = vec![0.0f32; (mh * mw) as usize];
            for r in 37u32..43u32 {
                for c in 77u32..83u32 {
                    proto[r as usize * mw as usize + c as usize] = 10.0;
                }
            }

            let proto = ProtoTensor::new(&proto, &[1, 1, mh as usize, mw as usize]).unwrap();
            let detection = Detection {
                inference_bbox: [0.0, 0.0, 640.0, 640.0].into(),
                bbox: [0.0, 0.0, 180.0, 320.0].into(),
                score: 0.95,
                class: 0,
                mask_coeffs: vec![1.0f32],
                keypoints: Vec::new(),
            };
            let instances = decode_detection(&spatial, &detection, 0, proto, 10, 2.0);
            assert!(
                !instances.is_empty(),
                "6×6 proto blob should pass min_bbox_dim=2"
            );
        }
    }
}
