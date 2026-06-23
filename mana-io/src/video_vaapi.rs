//! Intel VA-API hardware-accelerated video decode.
//!
//! Wraps `video-rs`'s high-level [`Decoder`](video_rs::Decoder) with
//! [`HardwareAccelerationDeviceType::VaApi`] so the GPU does the codec
//! work (H.264 / HEVC / VP9 / AV1) and the CPU only sees post-conversion
//! RGB.  On Intel iGPU + libva this lifts a 2-core ceiling per 1080p30
//! stream to roughly 10× higher throughput.
//!
//! Software decode (the [`crate::video::VideoDecoder`] path) stays the
//! default — VA-API requires `libva` + the `intel-media-driver` (or
//! `i965-va-driver`) at runtime and falls back to software automatically
//! if init fails.

use crate::SourceMeta;
use image::{DynamicImage, RgbImage};
use mana_core::ManaError;
use std::path::Path;
use tracing::{info, warn};
use video_rs::hwaccel::HardwareAccelerationDeviceType;
use video_rs::{DecoderBuilder, Location};

fn vid_err(msg: impl Into<String>) -> ManaError {
    ManaError::Video(msg.into())
}

/// Hardware-accelerated video decoder via VA-API.
///
/// `next_frame()` yields RGB frames as [`DynamicImage`]. The internal
/// pipeline is: ffmpeg demux → VA-API hwdec (NV12 in VRAM) → hwframe
/// transfer → swscale to RGB24 → ndarray → DynamicImage.
pub struct VaapiVideoDecoder {
    decoder: video_rs::Decoder,
    fps: f32,
    total_frames: Option<usize>,
}

impl VaapiVideoDecoder {
    /// Open a video file and build a VA-API-accelerated decoder.
    ///
    /// Returns an error if VA-API is unavailable on this system or if
    /// the codec is not supported by the runtime libva backend. Callers
    /// who want graceful fallback can pattern-match on
    /// [`ManaError::Video`] and retry with the software decoder.
    pub fn open(path: &Path) -> Result<Self, ManaError> {
        video_rs::init().map_err(|e| vid_err(format!("FFmpeg init: {e}")))?;

        if !HardwareAccelerationDeviceType::VaApi.is_available() {
            let avail = HardwareAccelerationDeviceType::list_available();
            return Err(vid_err(format!(
                "VA-API not available on this system; ffmpeg reports: {:?}",
                avail
            )));
        }

        let location = Location::File(path.to_path_buf());
        let decoder = DecoderBuilder::new(location)
            .with_hardware_acceleration(HardwareAccelerationDeviceType::VaApi)
            .build()
            .map_err(|e| vid_err(format!("VA-API decoder build for {}: {e}", path.display())))?;

        let fps = decoder.frame_rate();
        let total_frames = decoder.frames().ok().map(|n| n as usize);
        info!(
            path = %path.display(),
            fps,
            total = total_frames.unwrap_or(0),
            "VA-API decoder ready"
        );

        Ok(Self {
            decoder,
            fps,
            total_frames,
        })
    }

    /// Total frames in the stream if known ahead of time.
    pub fn total_frames(&self) -> Option<usize> {
        self.total_frames
    }

    /// Decode the next frame. Returns `None` at end-of-stream.
    pub fn next_frame(&mut self) -> Option<Result<(DynamicImage, SourceMeta), ManaError>> {
        loop {
            match self.decoder.decode() {
                Ok((_ts, frame)) => return Some(self.ndarray_to_image(frame)),
                Err(video_rs::Error::DecodeExhausted) => return None,
                Err(e) => {
                    warn!(error = %e, "VA-API decode error");
                    return Some(Err(vid_err(format!("decode: {e}"))));
                }
            }
        }
    }

    /// Convert video-rs's `Frame` (ndarray `[H, W, 3]` u8 RGB) to an
    /// owned [`DynamicImage`]. This is a one-copy step; the array is
    /// already contiguous in row-major order.
    fn ndarray_to_image(
        &self,
        frame: video_rs::Frame,
    ) -> Result<(DynamicImage, SourceMeta), ManaError> {
        let shape = frame.shape();
        if shape.len() != 3 || shape[2] != 3 {
            return Err(vid_err(format!("unexpected frame shape: {:?}", shape)));
        }
        let h = shape[0] as u32;
        let w = shape[1] as u32;

        let raw = frame
            .as_slice()
            .ok_or_else(|| vid_err("non-contiguous frame"))?
            .to_vec();

        let buf =
            RgbImage::from_raw(w, h, raw).ok_or_else(|| vid_err("frame size / buffer mismatch"))?;

        let meta = SourceMeta {
            path: String::from("video"),
            index: 0,
            total_frames: self.total_frames,
            fps: Some(self.fps),
            source_id: None,
        };
        Ok((DynamicImage::ImageRgb8(buf), meta))
    }
}

impl crate::LazySource for VaapiVideoDecoder {
    type Config = std::path::PathBuf;

    fn open(config: &std::path::PathBuf) -> Result<Self, ManaError> {
        VaapiVideoDecoder::open(config)
    }

    fn next_frame(
        &mut self,
    ) -> Option<Result<(std::sync::Arc<DynamicImage>, SourceMeta), ManaError>> {
        match VaapiVideoDecoder::next_frame(self) {
            Some(Ok((img, meta))) => Some(Ok((std::sync::Arc::new(img), meta))),
            Some(Err(e)) => Some(Err(e)),
            None => None,
        }
    }

    fn total_frames(&self) -> Option<usize> {
        VaapiVideoDecoder::total_frames(self)
    }
}
