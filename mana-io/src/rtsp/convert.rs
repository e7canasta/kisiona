use super::reconnect::fps_from_atomic;
use super::{rtsp_err, SharedState};
use crate::SourceMeta;
use ffmpeg_next as ffmpeg;
use image::{DynamicImage, RgbImage};
use mana_core::ManaError;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(super) fn scale_to_rgb_inner(
    scaler: &mut Option<ffmpeg::software::scaling::Context>,
    decoded: &ffmpeg::util::frame::video::Video,
) -> Result<DynamicImage, ManaError> {
    let need_new = scaler.as_ref().is_none_or(|s| {
        s.input().format != decoded.format()
            || s.input().width != decoded.width()
            || s.input().height != decoded.height()
    });
    if need_new {
        *scaler = Some(
            ffmpeg::software::scaling::Context::get(
                decoded.format(),
                decoded.width(),
                decoded.height(),
                ffmpeg::format::Pixel::RGB24,
                decoded.width(),
                decoded.height(),
                ffmpeg::software::scaling::Flags::BILINEAR,
            )
            .map_err(|e| rtsp_err(format!("scaler: {e}")))?,
        );
    }

    let mut rgb = ffmpeg::util::frame::video::Video::empty();
    scaler
        .as_mut()
        .unwrap()
        .run(decoded, &mut rgb)
        .map_err(|e| rtsp_err(format!("scale: {e}")))?;

    rgb_to_dynamic_image(&rgb)
}

pub(super) fn publish_frame(
    img: Arc<DynamicImage>,
    url: &str,
    state: &SharedState,
    frame_count: u64,
) {
    let meta = SourceMeta {
        path: url.to_owned(),
        index: frame_count as u32,
        total_frames: None,
        fps: fps_from_atomic(&state.fps),
        source_id: state.source_id.clone(),
    };

    let mut slot = state.frame.lock().unwrap();
    if slot.is_some() {
        state.dropped.fetch_add(1, Ordering::Relaxed);
    }
    *slot = Some((img, meta));
    state.generation.fetch_add(1, Ordering::Release);
    state.condvar.notify_one();
}

fn rgb_to_dynamic_image(
    rgb: &ffmpeg::util::frame::video::Video,
) -> Result<DynamicImage, ManaError> {
    let width = rgb.width();
    let height = rgb.height();
    let data = rgb.data(0);
    let stride = rgb.stride(0);

    let mut rgb_data = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height as usize {
        let row_start = y * stride;
        let row_end = row_start + (width as usize) * 3;
        rgb_data.extend_from_slice(&data[row_start..row_end]);
    }

    RgbImage::from_raw(width, height, rgb_data)
        .map(DynamicImage::ImageRgb8)
        .ok_or_else(|| {
            ManaError::Image(image::ImageError::IoError(std::io::Error::other(
                "failed to create RGB image from decoded frame",
            )))
        })
}
