use super::{
    contains_idr, rtsp_err, H264Decode, RtspConfig, RtspTransport, SharedState, STATUS_DONE_OK,
    STATUS_STOPPING,
};
use mana_core::ManaError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(super) fn fps_from_atomic(atomic: &AtomicU64) -> Option<f32> {
    let bits = atomic.load(Ordering::Acquire);
    if bits == super::FPS_UNSET {
        None
    } else {
        Some(f32::from_bits(bits as u32))
    }
}

pub(super) fn store_fps(atomic: &AtomicU64, fps: f32) {
    atomic.store(f32::to_bits(fps) as u64, Ordering::Release);
}

/// Track decode/stream errors over a sliding window of frames.
/// If more than `threshold` errors occur within the last `window`
/// frames, the stream is considered degraded and is terminated.
struct ErrorWindow {
    counts: Vec<u32>,
    pos: usize,
    total: u32,
    threshold: u32,
}

impl ErrorWindow {
    fn new(window: usize, threshold: u32) -> Self {
        Self {
            counts: vec![0; window],
            pos: 0,
            total: 0,
            threshold,
        }
    }

    fn record(&mut self, is_err: bool) -> bool {
        let old = self.counts[self.pos];
        let new: u32 = if is_err { 1 } else { 0 };
        self.total = self.total - old + new;
        self.counts[self.pos] = new;
        self.pos = (self.pos + 1) % self.counts.len();
        self.total > self.threshold
    }
}

#[allow(clippy::needless_pass_by_value)]
pub(super) async fn run_rtsp<D: H264Decode>(
    config: RtspConfig,
    state: Arc<SharedState>,
    stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> Result<(), ManaError> {
    use futures::StreamExt;
    use retina::client::{
        Credentials, PlayOptions, Session, SessionGroup, SessionOptions, SetupOptions,
    };
    use retina::codec::{CodecItem, FrameFormat};
    use std::sync::Arc as StdArc;

    let creds = match (config.username, config.password) {
        (Some(u), p) => Some(Credentials {
            username: u,
            password: p.unwrap_or_default(),
        }),
        (None, _) => None,
    };

    let transport = match config.transport {
        RtspTransport::Tcp => {
            retina::client::Transport::Tcp(retina::client::TcpTransportOptions::default())
        }
        RtspTransport::Udp => {
            retina::client::Transport::Udp(retina::client::UdpTransportOptions::default())
        }
    };

    let session_group = StdArc::new(SessionGroup::default());
    let url: url::Url = config
        .url
        .parse()
        .map_err(|e| rtsp_err(format!("invalid URL: {e}")))?;

    let mut session = Session::describe(
        url,
        SessionOptions::default()
            .creds(creds)
            .session_group(StdArc::clone(&session_group))
            .user_agent("mana-vision RTSP".to_owned()),
    )
    .await
    .map_err(|e| rtsp_err(format!("RTSP DESCRIBE failed: {e}")))?;

    let video_i = session
        .streams()
        .iter()
        .position(|s| s.media() == "video" && s.encoding_name() == "h264")
        .ok_or_else(|| rtsp_err("no H.264 video stream found"))?;

    if let Some(fps) = session.streams()[video_i].framerate() {
        store_fps(&state.fps, fps);
    }

    session
        .setup(
            video_i,
            SetupOptions::default()
                .transport(transport)
                .frame_format(FrameFormat::SIMPLE),
        )
        .await
        .map_err(|e| rtsp_err(format!("RTSP SETUP failed: {e}")))?;

    let mut demuxed = session
        .play(PlayOptions::default())
        .await
        .map_err(|e| rtsp_err(format!("RTSP PLAY failed: {e}")))?
        .demuxed()
        .map_err(|e| rtsp_err(format!("demux: {e}")))?;

    let mut decoder = D::new()?;
    let url_str = config.url.clone();
    let mut frame_count: u64 = 0;
    let keyframe_only = state.keyframe_only.load(Ordering::Relaxed);
    let mut skipped_frames: u64 = 0;

    // Sliding window: > 25 errors in any 128-frame span = stream dead.
    let mut err_window = ErrorWindow::new(128, 25);

    tokio::pin!(stop_rx);

    let result = loop {
        tokio::select! {
            item = demuxed.next() => {
                match item {
                    Some(Ok(CodecItem::VideoFrame(f))) => {
                        frame_count += 1;
                        let data = f.into_data();
                        if keyframe_only && !contains_idr(&data) {
                            skipped_frames += 1;
                            state.skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let is_err = decoder.decode_and_publish(
                            &data,
                            &state,
                            &url_str,
                            frame_count,
                        ).is_err();
                        if is_err {
                            if err_window.record(true) {
                                break Err(rtsp_err(
                                    "too many decode errors in sliding window",
                                ));
                            }
                        } else {
                            err_window.record(false);
                        }
                    }
                    Some(Ok(_)) => {} // skip non-video
                    Some(Err(e)) => {
                        tracing::warn!("rtsp stream: {e:#}");
                        if err_window.record(true) {
                            break Err(rtsp_err(format!(
                                "RTSP stream errors exceeded threshold: {e}"
                            )));
                        }
                    }
                    None => {
                        state.status.store(STATUS_DONE_OK, Ordering::Release);
                        state.condvar.notify_one();
                        break Ok(());
                    }
                }
            }
            _ = &mut stop_rx => {
                state.status.store(STATUS_STOPPING, Ordering::Release);
                state.condvar.notify_one();
                break Ok(());
            },
        }
    };

    session_group
        .await_teardown()
        .await
        .map_err(|e| rtsp_err(format!("TEARDOWN: {e}")))?;

    tracing::info!(
        "rtsp: total frames = {frame_count}, decoded = {}, skipped = {skipped_frames}, consumer dropped = {}",
        frame_count - skipped_frames,
        state.dropped.load(Ordering::Relaxed),
    );
    result
}

#[cfg(test)]
mod tests {
    use super::ErrorWindow;

    #[test]
    fn error_window_below_threshold() {
        let mut w = ErrorWindow::new(8, 3);
        for _ in 0..20 {
            assert!(!w.record(false));
        }
    }

    #[test]
    fn error_window_above_threshold() {
        let mut w = ErrorWindow::new(8, 2);
        // Three errors in a row within 8 frames
        assert!(!w.record(true));
        assert!(!w.record(true));
        assert!(w.record(true)); // third error, threshold=2 → exceeded
    }

    #[test]
    fn error_window_sliding() {
        let mut w = ErrorWindow::new(5, 2);
        // Fill window with 5 clean frames + 1 error
        w.record(false);
        w.record(false);
        w.record(true); // total=1
        w.record(false);
        w.record(false); // total=1
                         // Next: slide out old clean frame, push error → total=2
        w.record(true); // old[0]=false falls out → total=2, still ok
                        // Slide out old clean frame, push error → total=3 > threshold
        assert!(w.record(true)); // total=3 > 2 → exceeds
    }
}
