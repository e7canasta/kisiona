//! RTSP camera streaming via [`retina`] + ffmpeg H.264 decode.
//!
//! # Architecture
//!
//! A background thread runs a tokio runtime that:
//! 1. Connects to the RTSP URL via retina (DESCRIBE → SETUP → PLAY)
//! 2. Depacketizes the H.264 bitstream into NAL units
//! 3. Decodes with ffmpeg (CPU or VA-API) and scales to RGB8
//! 4. Stores the latest frame in a shared lock-free slot
//!
//! The foreground `next_frame()` blocks on a [`Condvar`] until a frame
//! newer than the last consumed one is available. Intermediate frames
//! are silently dropped — the pipeline always processes the *latest* frame.
//!
//! # Decoder variants
//!
//! | Config `type`        | Feature flag            | Decoder           |
//! |----------------------|-------------------------|-------------------|
//! | `rtsp`               | `source-rtsp`           | H264Decoder (SW)  |
//! | `rtsp-vaapi`         | `source-rtsp-vaapi`     | VA-API hardware   |

mod convert;
mod decode_sw;
mod reconnect;

#[cfg(feature = "source-rtsp-vaapi")]
mod vaapi;

use crate::SourceMeta;
use ffmpeg_next as ffmpeg;
use image::DynamicImage;
use mana_core::ManaError;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(super) fn rtsp_err(msg: impl Into<String>) -> ManaError {
    ManaError::Video(msg.into())
}

/// Scan Annex-B H.264 data for an IDR NAL (type 5) — early exit after
/// at most 12 start-code boundaries (covers SPS + PPS + first slices
/// of a typical keyframe).
pub(super) fn contains_idr(data: &[u8]) -> bool {
    let len = data.len();
    let mut i = 0;
    let mut nal_count = 0;
    while i + 3 < len && nal_count < 12 {
        if data[i] == 0x00 && data[i + 1] == 0x00 {
            if data[i + 2] == 0x01 {
                let nal = data[i + 3] & 0x1F;
                if nal == 5 {
                    return true;
                }
                i += 4;
                nal_count += 1;
            } else if i + 4 < len && data[i + 2] == 0x00 && data[i + 3] == 0x01 {
                let nal = data[i + 4] & 0x1F;
                if nal == 5 {
                    return true;
                }
                i += 5;
                nal_count += 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    false
}

// ── configuration ────────────────────────────────────────────────

/// Configuration for an RTSP camera source.
#[derive(Debug, Clone)]
pub struct RtspConfig {
    /// RTSP URL (e.g. `rtsp://192.168.1.100:554/stream`).
    pub url: String,
    /// Optional username for digest authentication.
    pub username: Option<String>,
    /// Optional password for digest authentication.
    pub password: Option<String>,
    /// Transport protocol: TCP (interleaved, default) or UDP.
    pub transport: RtspTransport,
    /// Decode backend: software (default) or hardware-accelerated.
    pub decode: RtspDecode,
    /// Only publish I-frames (keyframes). Non-IDR frames are skipped
    /// entirely — no decode, no publish. Reduces pipeline load when
    /// periodic snapshots are sufficient.
    pub keyframe_only: bool,
    /// Identifies this source in a multi-source pipeline.
    /// Attached to every frame's metadata.
    pub source_id: Option<mana_core::SourceId>,
}

/// Decode backend for the RTSP stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RtspDecode {
    /// CPU software decode (default).
    #[default]
    Software,
    /// Intel VA-API hardware-accelerated decode (requires
    /// `source-rtsp-vaapi` feature, libva, and intel-media-driver).
    #[cfg(feature = "source-rtsp-vaapi")]
    Vaapi,
}

/// Transport protocol for the RTSP RTP stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RtspTransport {
    /// TCP interleaved — RTP packets flow over the RTSP connection.
    #[default]
    Tcp,
    /// UDP — experimental, may have packet loss on WAN.
    Udp,
}

// ── shared state ─────────────────────────────────────────────────
//
// Invariant: the producer (background thread) writes a new frame
// into `frame` under the lock, then increments `generation`, then
// calls `condvar.notify_one()`. The consumer checks `generation`
// (lock-free), then reads `frame` under the lock. This ordering
// guarantees the consumer always sees the frame matching the
// generation counter.
//
// Stream-lifecycle state transitions are atomic via `status`:
//   RUNNING → STOPPING  (shutdown requested)
//   RUNNING → DONE_OK   (stream ended cleanly)
//   RUNNING → DONE_ERR  (error; message stored in `error`)
//
// `error` is written *before* the status CAS to DONE_ERR so that
// the consumer, after seeing DONE_ERR, always finds the message.

/// Sentinel: no FPS value has been set yet.
pub(super) const FPS_UNSET: u64 = u64::MAX;

pub(super) const STATUS_RUNNING: u8 = 0;
pub(super) const STATUS_STOPPING: u8 = 1;
pub(super) const STATUS_DONE_OK: u8 = 2;
pub(super) const STATUS_DONE_ERR: u8 = 3;

/// Shared state between the RTSP background thread and the foreground consumer.
pub(super) struct SharedState {
    /// Latest decoded frame + metadata. Protected by the mutex.
    /// Uses `Arc<DynamicImage>` so the consumer only bumps a reference
    /// count instead of copying ~18 MB of RGB pixel data.
    pub frame: Mutex<Option<(Arc<DynamicImage>, SourceMeta)>>,
    /// Monotonic counter incremented each time a new frame is published.
    pub generation: AtomicU64,
    /// Signaled when a new frame is available or the stream ends.
    pub condvar: Condvar,
    /// Error message if the stream failed (populated before STATUS_DONE_ERR).
    pub error: Mutex<Option<String>>,
    /// Stream status: RUNNING | STOPPING | DONE_OK | DONE_ERR.
    pub status: AtomicU8,
    /// `f32::to_bits()` cast to u64, or [`FPS_UNSET`] if unknown.
    pub fps: AtomicU64,
    /// Count of frames decoded but dropped (pipeline was behind the camera).
    pub dropped: AtomicU64,
    /// Count of frames skipped by keyframe_only filtering.
    pub skipped: AtomicU64,
    /// Only publish I-frames (keyframes) when true.
    pub keyframe_only: AtomicBool,
    /// Source identifier from config. Immutable after construction.
    pub source_id: Option<mana_core::SourceId>,
}

// ── decoder trait ────────────────────────────────────────────────

pub(super) trait H264Decode: 'static {
    fn new() -> Result<Self, ManaError>
    where
        Self: Sized;
    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError>;
}

// ── public API ───────────────────────────────────────────────────

/// Live RTSP camera source with H.264 decoding (SW or VA-API).
///
/// Spawns a background thread that:
/// 1. Connects to the RTSP camera via [`retina`]
/// 2. Depacketizes the H.264 bitstream
/// 3. Decodes frames with ffmpeg (CPU or hardware-accelerated)
/// 4. Scales to RGB8 and stores the latest frame in a shared slot
///
/// The foreground `next_frame()` blocks until a decoded frame is
/// available, then always returns the latest frame — intermediate
/// frames are dropped if the pipeline is slower than the camera.
///
/// # Lifecycle
///
/// Call [`shutdown`](Self::shutdown) to cleanly stop the background
/// thread before dropping. If dropped without `shutdown()`, the stop
/// signal is sent but the thread is detached — it will terminate on
/// its own once the tokio runtime drains.
pub struct RtspClient {
    state: Arc<SharedState>,
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    last_generation: u64,
}

impl RtspClient {
    /// Connect to the RTSP camera and start the background decode loop.
    pub fn connect(config: RtspConfig) -> Result<Self, ManaError> {
        match config.decode {
            RtspDecode::Software => connect_inner::<decode_sw::H264Decoder>(config),
            #[cfg(feature = "source-rtsp-vaapi")]
            RtspDecode::Vaapi => connect_inner::<vaapi::H264VaapiDecoder>(config),
        }
    }

    /// Block until the next decoded frame is available.
    ///
    /// Always returns the latest frame; intermediate frames are dropped.
    /// Returns `Arc<DynamicImage>` — zero-copy refcount bump, no 18 MB clone.
    pub fn next_frame(&mut self) -> Option<Result<(Arc<DynamicImage>, SourceMeta), ManaError>> {
        let mut guard = self.state.frame.lock().unwrap();
        loop {
            match self.state.status.load(Ordering::Acquire) {
                STATUS_RUNNING => {}
                STATUS_STOPPING => {
                    self.log_dropped();
                    return None;
                }
                STATUS_DONE_OK => {
                    self.log_dropped();
                    return None;
                }
                STATUS_DONE_ERR => {
                    let err = self.state.error.lock().unwrap();
                    if let Some(ref msg) = *err {
                        return Some(Err(rtsp_err(msg.clone())));
                    }
                    return Some(Err(rtsp_err("unknown error")));
                }
                _ => unreachable!(),
            }

            let gen = self.state.generation.load(Ordering::Acquire);
            if gen > self.last_generation {
                if let Some((ref img, ref meta)) = *guard {
                    let mut meta = meta.clone();
                    meta.fps = reconnect::fps_from_atomic(&self.state.fps);
                    self.last_generation = gen;
                    return Some(Ok((Arc::clone(img), meta)));
                }
            }

            guard = self.state.condvar.wait(guard).unwrap();
        }
    }

    fn log_dropped(&self) {
        let dropped = self.state.dropped.load(Ordering::Relaxed);
        if dropped > 0 {
            tracing::info!("rtsp: {dropped} frames dropped during session");
        }
    }

    /// Camera framerate as reported by the RTSP stream, if available.
    pub fn fps(&self) -> Option<f32> {
        reconnect::fps_from_atomic(&self.state.fps)
    }

    /// Number of frames decoded but dropped (pipeline was behind
    /// the camera).  Readable at any time — does not block.
    pub fn dropped_frames(&self) -> u64 {
        self.state.dropped.load(Ordering::Relaxed)
    }

    /// Number of frames skipped due to `keyframe_only` filtering
    /// (non-IDR frames that were never decoded).
    pub fn skipped_frames(&self) -> u64 {
        self.state.skipped.load(Ordering::Relaxed)
    }

    /// Cleanly stop the background thread and wait for it to finish.
    ///
    /// After `shutdown()` returns, no more frames will be produced and
    /// all RTSP resources are freed.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        self.state.status.store(STATUS_STOPPING, Ordering::Release);
        self.state.condvar.notify_one();
    }
}

impl Drop for RtspClient {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.thread.take();
    }
}

fn connect_inner<D: H264Decode>(config: RtspConfig) -> Result<RtspClient, ManaError> {
    ffmpeg::init().map_err(|e| rtsp_err(format!("FFmpeg init: {e}")))?;

    let state = Arc::new(SharedState {
        frame: Mutex::new(None),
        generation: AtomicU64::new(0),
        condvar: Condvar::new(),
        error: Mutex::new(None),
        status: AtomicU8::new(STATUS_RUNNING),
        fps: AtomicU64::new(FPS_UNSET),
        dropped: AtomicU64::new(0),
        skipped: AtomicU64::new(0),
        keyframe_only: AtomicBool::new(config.keyframe_only),
        source_id: config.source_id.clone(),
    });

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
    let state_bg = Arc::clone(&state);

    let thread = {
        let state_err = Arc::clone(&state);
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build tokio runtime");
            rt.block_on(async move {
                if let Err(e) = reconnect::run_rtsp::<D>(config, state_bg, stop_rx).await {
                    let mut err_guard = state_err.error.lock().unwrap();
                    *err_guard = Some(format!("{e:#}"));
                    state_err.status.store(STATUS_DONE_ERR, Ordering::Release);
                    state_err.condvar.notify_one();
                }
            });
        })
    };

    Ok(RtspClient {
        state,
        stop_tx: Some(stop_tx),
        thread: Some(thread),
        last_generation: 0,
    })
}

impl crate::LazySource for RtspClient {
    type Config = RtspConfig;

    fn open(config: &RtspConfig) -> Result<Self, ManaError> {
        RtspClient::connect(config.clone())
    }

    fn next_frame(&mut self) -> Option<Result<(Arc<DynamicImage>, SourceMeta), ManaError>> {
        RtspClient::next_frame(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_idr_detects_type_5() {
        // Annex-B: 00 00 00 01 65 = IDR (type 5)
        let data = [0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00];
        assert!(contains_idr(&data));
    }

    #[test]
    fn contains_idr_rejects_type_1() {
        // Annex-B: 00 00 00 01 41 = non-IDR slice (type 1)
        let data = [0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x00, 0x00];
        assert!(!contains_idr(&data));
    }

    #[test]
    fn contains_idr_3byte_start_code() {
        let data = [0x00, 0x00, 0x01, 0x65, 0x88];
        assert!(contains_idr(&data));
    }

    #[test]
    fn contains_idr_empty_and_short() {
        assert!(!contains_idr(&[]));
        assert!(!contains_idr(&[0x00, 0x00, 0x00]));
    }
}
