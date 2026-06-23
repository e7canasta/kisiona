#![warn(missing_docs)]

//! Pure geometry and math utilities for coordinate transforms, IoU, and NMS.
//!
//! Zero dependencies beyond the standard library.  Shared by `mana-preprocess`
//! and `mana-postprocess`.

use mana_core::{Bbox, Dims};

/// Coordinate transform from letterboxed inference space back to original image space.
///
/// Carries exactly the three parameters postprocess needs — no tensor, no
/// extraneous data.  Produced by `mana_preprocess` and consumed by
/// `mana_postprocess`.
#[derive(Debug, Clone, Copy)]
pub struct Transform {
    /// Original (uncropped) image dimensions `(height, width)`.
    pub orig_shape: Dims,
    /// Gain factor applied to both axes during letterbox `(scale_y, scale_x)`.
    pub scale: (f32, f32),
    /// Centred padding `(pad_top, pad_left)` applied during letterbox.
    pub padding: (f32, f32),
    /// Top-left offset of the crop region in original image pixels `(x, y)`.
    ///
    /// Added after letterbox inverse-transform to map inference-space
    /// coordinates back to the original (uncropped) image.  `(0.0, 0.0)`
    /// when no crop was applied.
    ///
    /// See [`Results::crop_rect`](mana_core::Results::crop_rect) for the
    /// full crop descriptor used in logging and JSON output.
    pub crop_offset: (f32, f32),
}

impl Transform {
    /// Identity transform — no scaling, no padding, no crop.
    #[must_use]
    pub const fn identity(orig_shape: Dims) -> Self {
        Self {
            orig_shape,
            scale: (1.0, 1.0),
            padding: (0.0, 0.0),
            crop_offset: (0.0, 0.0),
        }
    }

    /// Map inference-space corner-form box to original image space,
    /// accounting for any crop offset.
    #[inline]
    pub fn scale_coords(&self, coords: &[f32; 4]) -> [f32; 4] {
        let (sy, sx) = self.scale;
        let (pt, pl) = self.padding;
        let (cx, cy) = self.crop_offset;
        [
            (coords[0] - pl) / sx + cx,
            (coords[1] - pt) / sy + cy,
            (coords[2] - pl) / sx + cx,
            (coords[3] - pt) / sy + cy,
        ]
    }

    /// Map a [`Bbox`] from inference space to original image space.
    #[inline]
    pub fn scale_bbox(&self, bbox: &Bbox) -> Bbox {
        let a = self.scale_coords(&bbox.as_array());
        Bbox::from(a)
    }

    /// Clamp corner-form box to image bounds.
    #[inline]
    pub fn clip_coords(&self, coords: &[f32; 4]) -> [f32; 4] {
        let h = self.orig_shape.h as f32;
        let w = self.orig_shape.w as f32;
        [
            coords[0].clamp(0.0, w),
            coords[1].clamp(0.0, h),
            coords[2].clamp(0.0, w),
            coords[3].clamp(0.0, h),
        ]
    }

    /// Clamp a [`Bbox`] to image bounds.
    #[inline]
    pub fn clip_bbox(&self, bbox: &Bbox) -> Bbox {
        Bbox::from(self.clip_coords(&bbox.as_array()))
    }

    /// Apply both scale and clip in one call.
    #[inline]
    pub fn scale_and_clip(&self, coords: &[f32; 4]) -> [f32; 4] {
        let s = self.scale_coords(coords);
        self.clip_coords(&s)
    }

    /// Map a contour from inference-space pixel coordinates to original-image
    /// coordinates, clamping to image bounds.
    ///
    /// `points` are `(x, y)` integer pixel coordinates in the letterboxed
    /// inference image (e.g. 640×640). Returns `(x, y)` in original image
    /// space, both clamped to `[0, width]` and `[0, height]`.
    #[must_use]
    pub fn map_contour(&self, points: &[(u32, u32)]) -> Vec<(f32, f32)> {
        let (sy, sx) = self.scale;
        let (pt, pl) = self.padding;
        let (cx, cy) = self.crop_offset;
        let oh = self.orig_shape.h as f32;
        let ow = self.orig_shape.w as f32;
        points
            .iter()
            .map(|&(ix, iy)| {
                let ox = ((ix as f32 - pl) / sx + cx).clamp(0.0, ow);
                let oy = ((iy as f32 - pt) / sy + cy).clamp(0.0, oh);
                (ox, oy)
            })
            .collect()
    }

    /// Inverse of [`map_contour`] — maps polygon points from original-image
    /// space back to inference-space pixel coordinates.
    ///
    /// `points` are `(x, y)` in original image space (e.g. 1920×1080).
    /// Returns `(x, y)` integer pixel coordinates in the letterboxed
    /// inference image (e.g. 640×640), clamped to inference bounds.
    #[must_use]
    pub fn inverse_map_contour(
        &self,
        points: &[(f32, f32)],
        infer_w: u32,
        infer_h: u32,
    ) -> Vec<(u32, u32)> {
        let (sy, sx) = self.scale;
        let (pt, pl) = self.padding;
        let (cx, cy) = self.crop_offset;
        points
            .iter()
            .map(|&(ox, oy)| {
                let ix = (((ox - cx) * sx + pl).round() as u32).min(infer_w.saturating_sub(1));
                let iy = (((oy - cy) * sy + pt).round() as u32).min(infer_h.saturating_sub(1));
                (ix, iy)
            })
            .collect()
    }
}

/// Convert centre-form box `(cx, cy, w, h)` to corner form `[x1, y1, x2, y2]`.
#[inline]
#[must_use]
pub fn xywh_to_xyxy(cx: f32, cy: f32, w: f32, h: f32) -> [f32; 4] {
    [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5]
}

/// Calculate intersection-over-union of two axis-aligned boxes.
#[must_use]
pub fn calculate_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = ((x2 - x1).max(0.0)) * ((y2 - y1).max(0.0));
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union = area_a + area_b - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Per-class Non-Maximum Suppression.
///
/// Only suppresses boxes that belong to the **same class** (Ultralytics
/// behaviour).  Boxes of different classes are never suppressed against each
/// other.
///
/// `candidates` is `[(bbox [x1,y1,x2,y2], confidence, class_id)]`.
///
/// Returns the indices of the kept candidates, in descending score order.
#[must_use]
pub fn nms_per_class(candidates: &[([f32; 4], f32, usize)], iou_threshold: f32) -> Vec<usize> {
    if candidates.is_empty() {
        return vec![];
    }
    let mut idx: Vec<usize> = (0..candidates.len()).collect();
    idx.sort_unstable_by(|&a, &b| {
        candidates[b]
            .1
            .partial_cmp(&candidates[a].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep = Vec::new();
    let mut suppressed = vec![false; candidates.len()];
    for (pos, &i) in idx.iter().enumerate() {
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        let class_i = candidates[i].2;
        for &j in &idx[pos + 1..] {
            if !suppressed[j]
                && candidates[j].2 == class_i
                && calculate_iou(&candidates[i].0, &candidates[j].0) > iou_threshold
            {
                suppressed[j] = true;
            }
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xywh_center_square() {
        let b = xywh_to_xyxy(5.0, 5.0, 4.0, 4.0);
        assert!((b[0] - 3.0).abs() < 1e-6);
        assert!((b[1] - 3.0).abs() < 1e-6);
        assert!((b[2] - 7.0).abs() < 1e-6);
        assert!((b[3] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn transform_scale_and_clip() {
        let t = Transform {
            orig_shape: Dims::new(480, 640),
            scale: (1.0, 1.0),
            padding: (10.0, 10.0),
            crop_offset: (0.0, 0.0),
        };
        let s = t.scale_coords(&[120.0, 100.0, 220.0, 200.0]);
        assert!((s[0] - 110.0).abs() < 1e-6);
        assert!((s[1] - 90.0).abs() < 1e-6);
    }

    #[test]
    fn transform_clip_oob() {
        let t = Transform::identity(Dims::new(480, 640));
        let c = t.clip_coords(&[-10.0, -20.0, 700.0, 520.0]);
        assert_eq!(c, [0.0, 0.0, 640.0, 480.0]);
    }

    #[test]
    fn iou_half() {
        let a = [0.0, 0.0, 10.0, 10.0];
        let b = [5.0, 5.0, 15.0, 15.0];
        let v = calculate_iou(&a, &b);
        assert!((v - 0.142857).abs() < 0.001);
    }

    #[test]
    fn iou_full() {
        let a = [0.0, 0.0, 10.0, 10.0];
        assert!((calculate_iou(&a, &a) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn iou_none() {
        let a = [0.0, 0.0, 5.0, 5.0];
        let b = [10.0, 10.0, 20.0, 20.0];
        assert!(calculate_iou(&a, &b) < 1e-6);
    }

    #[test]
    fn nms_diff_class_keeps_both() {
        let cands = vec![
            ([0.0, 0.0, 10.0, 10.0], 0.9, 0),
            ([1.0, 1.0, 11.0, 11.0], 0.8, 1),
            ([100.0, 100.0, 110.0, 110.0], 0.95, 0),
        ];
        let k = nms_per_class(&cands, 0.5);
        assert_eq!(k.len(), 3);
    }

    #[test]
    fn nms_same_class_suppresses() {
        let cands = vec![
            ([0.0, 0.0, 10.0, 10.0], 0.9, 0),
            ([1.0, 1.0, 11.0, 11.0], 0.8, 0),
        ];
        let k = nms_per_class(&cands, 0.5);
        assert_eq!(k.len(), 1);
        assert_eq!(k[0], 0);
    }

    #[test]
    fn nms_empty() {
        assert!(nms_per_class(&[], 0.5).is_empty());
    }

    #[test]
    fn map_contour_identity() {
        let t = Transform::identity(Dims::new(640, 640));
        let pts = &[(10, 20), (30, 40)];
        let r = t.map_contour(pts);
        assert_eq!(r, vec![(10.0, 20.0), (30.0, 40.0)]);
    }

    #[test]
    fn map_contour_letterbox_1920x1080() {
        // Simulates: orig 1920x1080, letterbox to 640x640
        // scale = 640/1920 = 0.333..., pad_top = (640-360)/2 = 140, pad_left = 0
        let t = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.33333334, 0.33333334),
            padding: (140.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        // Object in inference space at y ≈ [268, 357] (middle of image content)
        let pts: Vec<(u32, u32)> = (268..=357).map(|y| (178, y)).collect();
        let r = t.map_contour(&pts);
        let ys: Vec<f32> = r.iter().map(|p| p.1).collect();
        let min_y = ys.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_y = ys.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        // Expected: (268-140)/0.333 ≈ 384, (357-140)/0.333 ≈ 651
        assert!((min_y - 380.0).abs() < 10.0, "min_y={min_y} expected ~384");
        assert!((max_y - 655.0).abs() < 10.0, "max_y={max_y} expected ~651");
    }

    #[test]
    fn map_contour_padding_region_clamps_to_zero() {
        // Points in the top padding region should clamp to 0
        let t = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.33333334, 0.33333334),
            padding: (140.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let pts = &[(100, 0), (100, 100)]; // y=0..100, all < padding_top=140
        let r = t.map_contour(pts);
        for (_x, y) in r {
            assert!(y <= 0.01, "expected y≈0 for padding region, got {y}");
        }
    }

    #[test]
    fn inverse_map_contour_round_trip() {
        let t = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.33333334, 0.33333334),
            padding: (140.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        // Forward: inference → original
        let infer_pts = &[(320u32, 320u32), (400u32, 500u32)];
        let orig_pts = t.map_contour(infer_pts);
        assert_eq!(orig_pts.len(), 2);
        // Inverse: original → inference
        let back = t.inverse_map_contour(&orig_pts, 640, 640);
        assert_eq!(back, vec![(320, 320), (400, 500)]);
    }

    #[test]
    fn inverse_map_contour_clamps_to_inference_bounds() {
        let t = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (1.0, 1.0),
            padding: (0.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        // Points outside inference space should clamp
        let pts = &[(-10.0f32, -10.0), (3000.0, 2000.0)];
        let back = t.inverse_map_contour(pts, 640, 640);
        assert_eq!(back[0], (0, 0));
        assert_eq!(back[1], (639, 639));
    }

    #[test]
    fn scale_coords_with_crop_offset() {
        // 1920x1080 image, cropped to centre 1080x1080 (cx=420, cy=0)
        // Letterbox of 1080x1080 → 640x640: scale=0.5925, no padding
        let t = Transform {
            orig_shape: Dims::new(1080, 1920), // original uncropped dims
            scale: (0.5925, 0.5925),
            padding: (0.0, 0.0),
            crop_offset: (420.0, 0.0),
        };
        // Inference-space box at top-left of letterboxed image
        let s = t.scale_coords(&[0.0, 0.0, 100.0, 100.0]);
        // x = (0-0)/0.5925 + 420 = 420
        // y = (0-0)/0.5925 + 0 = 0
        assert!((s[0] - 420.0).abs() < 1.0);
        assert!((s[1] - 0.0).abs() < 1.0);
    }

    #[test]
    fn map_contour_with_crop_offset() {
        let t = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.5, 0.5),
            padding: (0.0, 0.0),
            crop_offset: (100.0, 50.0),
        };
        let pts = &[(320u32, 160u32)]; // centre of 640x640 inference
        let r = t.map_contour(pts);
        // x = (320-0)/0.5 + 100 = 740, y = (160-0)/0.5 + 50 = 370
        assert!((r[0].0 - 740.0).abs() < 1.0);
        assert!((r[0].1 - 370.0).abs() < 1.0);
    }

    #[test]
    fn inverse_map_contour_with_crop_offset() {
        let t = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.5, 0.5),
            padding: (0.0, 0.0),
            crop_offset: (100.0, 50.0),
        };
        // Original-space point that maps back to inference
        let pts = &[(740.0f32, 370.0)];
        let back = t.inverse_map_contour(pts, 640, 640);
        // ix = ((740-100)*0.5 + 0).round() = 320
        // iy = ((370-50)*0.5 + 0).round() = 160
        assert_eq!(back[0], (320, 160));
    }
}
