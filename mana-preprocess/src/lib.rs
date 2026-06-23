#![warn(missing_docs)]

//! Image preprocessing for YOLO inference.
//!
//! Performs letterbox resizing with bilinear interpolation (11-bit fixed-point
//! matching OpenCV), gray padding, and `/255.0` normalization into a
//! flat `[C*H*W]` f32 buffer in NCHW layout, suitable for model input.
//!
//! # Pipeline
//!
//! ```text
//! DynamicImage → letterbox resize → pad → normalize → flat f32 buffer
//! ```

mod letterbox;

use image::{DynamicImage, GenericImageView};
use mana_core::Dims;
use rayon::prelude::*;
use std::sync::atomic::{AtomicPtr, Ordering};

use letterbox::LetterboxGeom;

pub use mana_geometry::{xywh_to_xyxy, Transform};

pub use letterbox::{calculate_letterbox_params, calculate_rect_size};

const LETTERBOX_NORM: f32 = 114.0 / 255.0;
const INV_255: f32 = 1.0 / 255.0;

const SCALE_BITS: i32 = 11;
const SCALE_INT: i32 = 1 << SCALE_BITS;
const SCALE_BITS_2X: i32 = 2 * SCALE_BITS;
const ROUND_BIAS: i32 = 1 << (SCALE_BITS_2X - 1);

type XLutEntry = (usize, usize, i32, i32);

/// Result of preprocessing an image, used by postprocess to map coordinates back.
#[derive(Debug, Clone)]
pub struct PreprocessResult {
    /// Flat NCHW data `[1, 3, H, W]`, values in `[0.0, 1.0]`.
    pub data: Vec<f32>,
    /// Inference tensor dimensions `(height, width)` after letterboxing.
    pub wh: Dims,
    /// Coordinate transform for mapping inference-space boxes back to the original image.
    pub transform: Transform,
}

impl PreprocessResult {
    /// Build a result from a pre-computed transform and the model's expected shape.
    ///
    /// The buffer is zero-filled — it carries the inference shape for
    /// postprocess but contains no pixel data.
    #[must_use]
    pub fn from_transform(transform: Transform, model_shape: Dims) -> Self {
        let total = 3 * model_shape.h as usize * model_shape.w as usize;
        Self {
            data: vec![0.0f32; total],
            wh: model_shape,
            transform,
        }
    }
}

/// Compute a centred crop rectangle from an aspect ratio, with optional offset.
///
/// Given image dimensions and a target aspect ratio `(w, h)`, returns the
/// largest centred rectangle `(x, y, width, height)` that fits within the
/// image while maintaining the given aspect ratio, then applies the `offset_x`
/// and `offset_y` shift (clamped to image bounds).
///
/// Returns `None` if any input dimension is zero.
///
/// # Examples
///
/// ```
/// use mana_preprocess::compute_crop;
///
/// // 1920×1080 image → square centred crop
/// let (x, y, w, h) = compute_crop(1920, 1080, 1, 1, 0, 0).unwrap();
/// assert_eq!((x, y, w, h), (420, 0, 1080, 1080));
///
/// // 640×640 image with 1:1 aspect → no actual crop
/// let (x, y, w, h) = compute_crop(640, 640, 1, 1, 0, 0).unwrap();
/// assert_eq!((x, y, w, h), (0, 0, 640, 640));
///
/// // 1920×1080 with 16:9 aspect → matches image, no crop
/// let (x, y, w, h) = compute_crop(1920, 1080, 16, 9, 0, 0).unwrap();
/// assert_eq!((x, y, w, h), (0, 0, 1920, 1080));
///
/// // Zero input → None
/// assert!(compute_crop(1920, 1080, 0, 1, 0, 0).is_none());
/// ```
#[must_use]
pub fn compute_crop(
    image_w: u32,
    image_h: u32,
    aspect_w: u32,
    aspect_h: u32,
    offset_x: i32,
    offset_y: i32,
) -> Option<(u32, u32, u32, u32)> {
    if image_w == 0 || image_h == 0 || aspect_w == 0 || aspect_h == 0 {
        return None;
    }
    let target_ratio = aspect_w as f32 / aspect_h as f32;
    let img_ratio = image_w as f32 / image_h as f32;

    let (crop_w, crop_h) = if target_ratio > img_ratio {
        (image_w, (image_w as f32 / target_ratio).round() as u32)
    } else {
        ((image_h as f32 * target_ratio).round() as u32, image_h)
    };

    let cx = (image_w - crop_w) / 2;
    let cy = (image_h - crop_h) / 2;

    let max_x = (image_w - crop_w) as i32;
    let max_y = (image_h - crop_h) as i32;
    let x = (cx as i32 + offset_x).clamp(0, max_x) as u32;
    let y = (cy as i32 + offset_y).clamp(0, max_y) as u32;
    Some((x, y, crop_w, crop_h))
}

/// Preprocess an image for YOLO inference.
///
/// Resizes with letterbox, normalizes to `[0, 1]`, and returns a flat
/// NCHW f32 buffer with the coordinate transform.
#[must_use]
pub fn preprocess(image: &DynamicImage, target_size: Dims) -> PreprocessResult {
    let (orig_w, orig_h) = image.dimensions();
    let orig_shape = Dims::new(orig_h, orig_w);

    let target_tuple = (target_size.h, target_size.w);
    let (geom, scale) = letterbox::compute(orig_w, orig_h, target_tuple);

    let (data, wh) = match image {
        DynamicImage::ImageRgb8(rgb) => {
            fused_preprocess(rgb.as_raw(), orig_w, orig_h, target_tuple, &geom)
        }
        _ => {
            let rgb = image.to_rgb8();
            fused_preprocess(rgb.as_raw(), orig_w, orig_h, target_tuple, &geom)
        }
    };

    let transform = Transform {
        orig_shape,
        scale,
        padding: (geom.pad_top as f32, geom.pad_left as f32),
        crop_offset: (0.0, 0.0),
    };

    PreprocessResult {
        data,
        wh,
        transform,
    }
}

fn build_x_lut(src_w: u32, dst_w: u32) -> Vec<XLutEntry> {
    let scale_x = src_w as f32 / dst_w as f32;
    let src_w_max = (src_w - 1) as i32;
    (0..dst_w)
        .map(|dx| {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).max(0.0);
            let x0 = sx.floor() as i32;
            let fx_f = sx - x0 as f32;
            let fx_inv = ((1.0 - fx_f) * SCALE_INT as f32 + 0.5) as i32;
            let fx = SCALE_INT - fx_inv;
            let x0c = x0.clamp(0, src_w_max) as usize * 3;
            let x1c = (x0 + 1).clamp(0, src_w_max) as usize * 3;
            (x0c, x1c, fx_inv, fx)
        })
        .collect()
}

fn fused_preprocess(
    src_raw: &[u8],
    src_w: u32,
    src_h: u32,
    target_size: (u32, u32),
    geom: &LetterboxGeom,
) -> (Vec<f32>, Dims) {
    let (dst_h, dst_w) = (target_size.0 as usize, target_size.1 as usize);
    let total = 3 * dst_h * dst_w;
    let channel_size = dst_h * dst_w;
    let src_stride = (src_w * 3) as usize;

    let mut data: Vec<f32> = vec![0.0f32; total];
    let out_ptr = data.as_mut_ptr();
    let atomic_ptr = AtomicPtr::new(out_ptr);

    let x_lut = build_x_lut(src_w, geom.new_w);
    let scale_y = src_h as f32 / geom.new_h as f32;
    let src_h_max = (src_h - 1) as i32;

    let pad_top = geom.pad_top as usize;
    let pad_left = geom.pad_left as usize;
    let new_h = geom.new_h as usize;
    let new_w = geom.new_w as usize;

    (0..dst_h).into_par_iter().for_each(|dy| {
        let data_ptr = atomic_ptr.load(Ordering::Relaxed);
        unsafe {
            let r_row = data_ptr.add(dy * dst_w);
            let g_row = data_ptr.add(channel_size + dy * dst_w);
            let b_row = data_ptr.add(2 * channel_size + dy * dst_w);

            if dy < pad_top || dy >= pad_top + new_h {
                for dx in 0..dst_w {
                    *r_row.add(dx) = LETTERBOX_NORM;
                    *g_row.add(dx) = LETTERBOX_NORM;
                    *b_row.add(dx) = LETTERBOX_NORM;
                }
                return;
            }

            let img_dy = dy - pad_top;
            let sy = ((img_dy as f32 + 0.5) * scale_y - 0.5).max(0.0);
            let y0 = sy.floor() as i32;
            let fy_f = sy - y0 as f32;
            let fy_inv = ((1.0 - fy_f) * SCALE_INT as f32 + 0.5) as i32;
            let fy = SCALE_INT - fy_inv;

            let y0c = y0.clamp(0, src_h_max) as usize;
            let y1c = (y0 + 1).clamp(0, src_h_max) as usize;
            let row0_off = y0c * src_stride;
            let row1_off = y1c * src_stride;

            for dx in 0..pad_left {
                *r_row.add(dx) = LETTERBOX_NORM;
                *g_row.add(dx) = LETTERBOX_NORM;
                *b_row.add(dx) = LETTERBOX_NORM;
            }

            let src_ptr = src_raw.as_ptr();
            // `img_dx` indexes the precomputed `x_lut` *and* the output offset
            // (`pad_left + img_dx`) inside this unsafe hot loop; an iterator
            // would obscure the dual use without removing a single bounds check.
            #[allow(clippy::needless_range_loop)]
            for img_dx in 0..new_w {
                let (x0_off, x1_off, fx_inv, fx) = x_lut[img_dx];
                let w00 = fx_inv * fy_inv;
                let w10 = fx * fy_inv;
                let w01 = fx_inv * fy;
                let w11 = fx * fy;

                let p00 = src_ptr.add(row0_off + x0_off);
                let p10 = src_ptr.add(row0_off + x1_off);
                let p01 = src_ptr.add(row1_off + x0_off);
                let p11 = src_ptr.add(row1_off + x1_off);

                let out_x = pad_left + img_dx;
                *r_row.add(out_x) = ((*p00 as i32 * w00
                    + *p10 as i32 * w10
                    + *p01 as i32 * w01
                    + *p11 as i32 * w11
                    + ROUND_BIAS)
                    >> SCALE_BITS_2X) as f32
                    * INV_255;
                *g_row.add(out_x) = ((*p00.add(1) as i32 * w00
                    + *p10.add(1) as i32 * w10
                    + *p01.add(1) as i32 * w01
                    + *p11.add(1) as i32 * w11
                    + ROUND_BIAS)
                    >> SCALE_BITS_2X) as f32
                    * INV_255;
                *b_row.add(out_x) = ((*p00.add(2) as i32 * w00
                    + *p10.add(2) as i32 * w10
                    + *p01.add(2) as i32 * w01
                    + *p11.add(2) as i32 * w11
                    + ROUND_BIAS)
                    >> SCALE_BITS_2X) as f32
                    * INV_255;
            }

            for dx in (pad_left + new_w)..dst_w {
                *r_row.add(dx) = LETTERBOX_NORM;
                *g_row.add(dx) = LETTERBOX_NORM;
                *b_row.add(dx) = LETTERBOX_NORM;
            }
        }
    });

    (data, Dims::new(dst_h as u32, dst_w as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_image(w: u32, h: u32) -> DynamicImage {
        DynamicImage::new_rgb8(w, h)
    }

    #[test]
    fn square_no_letterbox() {
        let img = make_image(640, 640);
        let r = preprocess(&img, Dims::new(640, 640));
        assert_eq!(r.wh, Dims::new(640, 640));
        assert_eq!(r.transform.padding, (0.0, 0.0));
        assert!((r.transform.scale.0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn wide_image_pads_top_bottom() {
        let img = make_image(1280, 720);
        let r = preprocess(&img, Dims::new(640, 640));
        assert_eq!(r.wh, Dims::new(640, 640));
        assert!(r.transform.padding.0 > 0.0, "top padding expected");
        assert!(
            (r.transform.padding.1 - 0.0).abs() < 1e-6,
            "no horizontal padding"
        );
    }

    #[test]
    fn tall_image_pads_left_right() {
        let img = make_image(480, 960);
        let r = preprocess(&img, Dims::new(640, 640));
        assert_eq!(r.wh, Dims::new(640, 640));
        assert!(r.transform.padding.1 > 0.0, "horizontal padding expected");
        assert!(
            (r.transform.padding.0 - 0.0).abs() < 1e-6,
            "no vertical padding"
        );
    }

    #[test]
    fn output_values_in_range() {
        let img = make_image(320, 320);
        let r = preprocess(&img, Dims::new(320, 320));
        for &v in &r.data {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn crop_wide_to_square() {
        let (x, y, w, h) = compute_crop(1920, 1080, 1, 1, 0, 0).unwrap();
        assert_eq!((x, y, w, h), (420, 0, 1080, 1080));
    }

    #[test]
    fn crop_tall_to_square() {
        let (x, y, w, h) = compute_crop(1080, 1920, 1, 1, 0, 0).unwrap();
        assert_eq!((x, y, w, h), (0, 420, 1080, 1080));
    }

    #[test]
    fn crop_already_square() {
        let (x, y, w, h) = compute_crop(640, 640, 1, 1, 0, 0).unwrap();
        assert_eq!((x, y, w, h), (0, 0, 640, 640));
    }

    #[test]
    fn crop_same_aspect_as_image() {
        let (x, y, w, h) = compute_crop(1920, 1080, 16, 9, 0, 0).unwrap();
        assert_eq!((x, y, w, h), (0, 0, 1920, 1080));
    }

    #[test]
    fn crop_wider_than_tall() {
        let (x, y, w, h) = compute_crop(1920, 1080, 21, 9, 0, 0).unwrap();
        assert_eq!(x, 0); // full width
        assert_eq!(w, 1920);
        assert!(h < 1080); // cropped vertically
        assert_eq!(y, 128); // centred with rounding
                            // Aspect ratio ≈ 21:9
        let ratio = w as f32 / h as f32;
        assert!((ratio - 21.0 / 9.0).abs() < 0.01);
    }

    #[test]
    fn crop_zero_aspect_returns_none() {
        assert!(compute_crop(1920, 1080, 0, 1, 0, 0).is_none());
        assert!(compute_crop(1920, 1080, 1, 0, 0, 0).is_none());
    }

    #[test]
    fn crop_zero_image_returns_none() {
        assert!(compute_crop(0, 1080, 1, 1, 0, 0).is_none());
        assert!(compute_crop(1920, 0, 1, 1, 0, 0).is_none());
    }

    #[test]
    fn crop_square_offset_right() {
        let (x, y, w, h) = compute_crop(1920, 1080, 1, 1, 200, 0).unwrap();
        assert_eq!(w, 1080);
        assert_eq!(h, 1080);
        assert_eq!(x, 620); // centred 420 + 200
        assert_eq!(y, 0);
    }

    #[test]
    fn crop_square_offset_left() {
        let (x, y, w, h) = compute_crop(1920, 1080, 1, 1, -200, 0).unwrap();
        assert_eq!(w, 1080);
        assert_eq!(h, 1080);
        assert_eq!(x, 220); // centred 420 - 200
        assert_eq!(y, 0);
    }

    #[test]
    fn crop_square_offset_clamped_right() {
        let (x, y, w, h) = compute_crop(1920, 1080, 1, 1, 500, 0).unwrap();
        assert_eq!(w, 1080);
        assert_eq!(h, 1080);
        assert_eq!(x, 840); // max allowed (1920 - 1080)
        assert_eq!(y, 0);
    }

    #[test]
    fn crop_square_offset_clamped_left() {
        let (x, y, w, h) = compute_crop(1920, 1080, 1, 1, -500, 0).unwrap();
        assert_eq!(w, 1080);
        assert_eq!(h, 1080);
        assert_eq!(x, 0);
        assert_eq!(y, 0);
    }
}
