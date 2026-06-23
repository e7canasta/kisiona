//! Letterbox layout calculation.
//!
//! Computes the geometry needed to fit an image into a target tensor size
//! while preserving aspect ratio, with centred gray padding.

/// Resolved letterbox layout parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LetterboxGeom {
    pub new_w: u32,
    pub new_h: u32,
    pub pad_left: u32,
    pub pad_top: u32,
}

/// Compute letterbox geometry for a single image.
///
/// Returns `(geom, (scale_y, scale_x))`.  Both axes use the same gain so
/// coordinate back-projection is exact.
pub(crate) fn compute(
    orig_w: u32,
    orig_h: u32,
    target_size: (u32, u32),
) -> (LetterboxGeom, (f32, f32)) {
    let target_h = target_size.0 as f32;
    let target_w = target_size.1 as f32;
    let orig_h = orig_h as f32;
    let orig_w = orig_w as f32;

    let scale = (target_h / orig_h).min(target_w / orig_w);

    let new_w = (orig_w * scale).round() as u32;
    let new_h = (orig_h * scale).round() as u32;

    let pad_w = target_size.1.saturating_sub(new_w);
    let pad_h = target_size.0.saturating_sub(new_h);

    let pad_left = pad_w / 2;
    let pad_top = pad_h / 2;

    (
        LetterboxGeom {
            new_w,
            new_h,
            pad_left,
            pad_top,
        },
        (scale, scale),
    )
}

/// Simplified letterbox parameters for external callers.
///
/// Returns `(new_w, new_h, pad_left, pad_top, scale)` — a flat tuple
/// compatible with the reference Ultralytics API.
#[must_use]
pub fn calculate_letterbox_params(
    orig_w: u32,
    orig_h: u32,
    target_size: (u32, u32),
) -> (u32, u32, u32, u32, f32) {
    let (geom, (scale, _)) = compute(orig_w, orig_h, target_size);
    (geom.new_w, geom.new_h, geom.pad_left, geom.pad_top, scale)
}

/// Calculate a rectangular target size that preserves aspect ratio.
///
/// The short side is scaled to match the target, and both dimensions
/// are rounded up to the nearest multiple of `stride`.
#[must_use]
pub fn calculate_rect_size(
    orig_w: u32,
    orig_h: u32,
    target_size: (u32, u32),
    stride: u32,
) -> (usize, usize) {
    let target_h = target_size.0 as f32;
    let target_w = target_size.1 as f32;
    let orig_h = orig_h as f32;
    let orig_w = orig_w as f32;

    let scale = (target_h / orig_h).min(target_w / orig_w);

    let new_h = (orig_h * scale).round() as usize;
    let new_w = (orig_w * scale).round() as usize;

    let stride = stride as usize;
    let rect_h = new_h.div_ceil(stride) * stride;
    let rect_w = new_w.div_ceil(stride) * stride;

    (rect_h, rect_w)
}
