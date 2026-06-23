//! Binary instance-mask rasterization from proto logits.

use super::proto::ProtoTensor;
use crate::SpatialContext;
use image::{GrayImage, Luma};

/// Decode a binary instance mask in inference (letterboxed) coordinates.
///
/// Applies sigmoid to the combined logits and upscales from proto space
/// to the inference resolution, cropping to the bounding box and
/// letterbox content region.
#[must_use]
pub fn decode_inference_mask(
    logits: &[f32],
    proto: &ProtoTensor<'_>,
    spatial: &SpatialContext,
    bbox: &[f32; 4],
) -> GrayImage {
    let width = spatial.inference_shape.w;
    let height = spatial.inference_shape.h;
    let proto_width = proto.width();
    let proto_height = proto.height();
    let mut mask = GrayImage::new(width, height);
    let bbox = clip_bbox(*bbox, width, height);

    let (scale_y, scale_x) = spatial.transform.scale;
    let (pad_top, pad_left) = spatial.transform.padding;
    let content_width = (spatial.transform.orig_shape.w as f32 * scale_x).round();
    let content_height = (spatial.transform.orig_shape.h as f32 * scale_y).round();
    let content_right = pad_left + content_width;
    let content_bottom = pad_top + content_height;

    for y in 0..height {
        let py = y as f32 + 0.5;
        if py < bbox[1] || py >= bbox[3] || py < pad_top || py >= content_bottom {
            continue;
        }
        for x in 0..width {
            let px = x as f32 + 0.5;
            if px < bbox[0] || px >= bbox[2] || px < pad_left || px >= content_right {
                continue;
            }

            let source_x = px * proto_width as f32 / width as f32 - 0.5;
            let source_y = py * proto_height as f32 / height as f32 - 0.5;
            if sample_bilinear(logits, proto_width, proto_height, source_x, source_y) > 0.0 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }

    mask
}

/// Decode a binary instance mask in original-image coordinates.
///
/// Directly maps from proto space to original resolution by applying
/// the inverse letterbox transform during bilinear sampling.  This
/// avoids the quality loss of upscaling an intermediate inference mask.
#[must_use]
pub fn decode_original_mask(
    logits: &[f32],
    proto: &ProtoTensor<'_>,
    spatial: &SpatialContext,
    bbox: &[f32; 4],
) -> GrayImage {
    let width = spatial.transform.orig_shape.w;
    let height = spatial.transform.orig_shape.h;
    let inference_width = spatial.inference_shape.w as f32;
    let inference_height = spatial.inference_shape.h as f32;
    let proto_width = proto.width();
    let proto_height = proto.height();
    let (scale_y, scale_x) = spatial.transform.scale;
    let (pad_top, pad_left) = spatial.transform.padding;
    let mut mask = GrayImage::new(width, height);

    for y in 0..height {
        let py = y as f32 + 0.5;
        if py < bbox[1] || py >= bbox[3] {
            continue;
        }
        for x in 0..width {
            let px = x as f32 + 0.5;
            if px < bbox[0] || px >= bbox[2] {
                continue;
            }

            let inference_x = px * scale_x + pad_left;
            let inference_y = py * scale_y + pad_top;
            let source_x = inference_x * proto_width as f32 / inference_width - 0.5;
            let source_y = inference_y * proto_height as f32 / inference_height - 0.5;
            if sample_bilinear(logits, proto_width, proto_height, source_x, source_y) > 0.0 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }

    mask
}

fn sample_bilinear(values: &[f32], width: u32, height: u32, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, width.saturating_sub(1) as f32);
    let y = y.clamp(0.0, height.saturating_sub(1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width as usize - 1);
    let y1 = (y0 + 1).min(height as usize - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let stride = width as usize;

    let top = values[y0 * stride + x0] * (1.0 - fx) + values[y0 * stride + x1] * fx;
    let bottom = values[y1 * stride + x0] * (1.0 - fx) + values[y1 * stride + x1] * fx;
    top * (1.0 - fy) + bottom * fy
}

/// Clamp a bounding box to `[0, width] × [0, height]`.
pub(super) fn clip_bbox(bbox: [f32; 4], width: u32, height: u32) -> [f32; 4] {
    mana_core::Bbox::from(bbox).clip_to(width, height).as_array()
}
