//! Pipeline metrics — per-stage latency histograms and frame/detection counters.
//!
//! Three backends, all optional and additive:
//!
//! - `pulse` — embedded sliding-window observatory ([`mana_pulse`]).  No
//!   global recorder, no network, lock-light; this is the PLC-style
//!   default for edge deployments.
//! - `metrics` — the `metrics` crate facade; pair with `metrics-prom`
//!   for a Prometheus pull endpoint when you need centralised TSDB.
//! - both — emit to both at once (useful during migration).
//!
//! With **no feature** enabled, every helper is a zero-cost no-op.
//!
//! # Metric catalogue (Prometheus naming)
//!
//! | Name                      | Kind      | Labels  | Unit | Meaning                   |
//! |---------------------------|-----------|---------|------|---------------------------|
//! | `mana_stage_ms`           | histogram | `stage` | ms   | Per-stage wall time       |
//! | `mana_frames_total`       | counter   | —       | —    | Frames produced by source |
//! | `mana_detections_total`   | counter   | —       | —    | Detections after NMS      |
//! | `mana_frame_errors_total` | counter   | `stage` | —    | Errors per stage          |
//!
//! Under `pulse`, stage names are used directly as histogram keys (e.g.
//! `"inference"`) and counters are flat (`"frames"`, `"detections"`).

/// Pipeline stage names used as the `stage` metric label.
pub mod stage {
    /// Frame decode from the source (image/dir/video).
    pub const DECODE: &str = "decode";
    /// Image preprocess: letterbox + normalize + NCHW layout.
    pub const PREPROCESS: &str = "preprocess";
    /// Backend inference (OpenVINO / ONNX Runtime / …).
    pub const INFERENCE: &str = "inference";
    /// NMS + mask decode + keypoint extraction.
    pub const POSTPROCESS: &str = "postprocess";
    /// Drawing boxes / polygons / keypoints onto the frame.
    pub const ANNOTATE: &str = "annotate";
    /// Output sink: image + JSON to disk.
    pub const SAVE: &str = "save";
}

/// Record wall time for a pipeline stage, in milliseconds.
/// When `source_id` is `Some`, the metric is tagged per-camera.
#[inline]
pub fn stage_ms(stage: &'static str, ms: f64, source_id: Option<&str>) {
    let source = source_id.unwrap_or("-");
    #[cfg(feature = "metrics")]
    metrics::histogram!("mana_stage_ms", "stage" => stage, "source" => source.to_owned())
        .record(ms);
    #[cfg(feature = "pulse")]
    {
        let key = if source_id.is_some() {
            format!("{source}/{stage}")
        } else {
            stage.to_string()
        };
        mana_pulse::observe::histogram(&key).record(ms as f32);
    }
    let _ = (stage, ms, source);
}

/// Increment the frame counter (one per produced frame).
#[inline]
pub fn frame_produced() {
    #[cfg(feature = "metrics")]
    metrics::counter!("mana_frames_total").increment(1);
    #[cfg(feature = "pulse")]
    mana_pulse::observe::counter("frames").inc();
}

/// Increment the detection counter by `n` (post-NMS detections per frame).
#[inline]
pub fn detections(n: u64) {
    #[cfg(feature = "metrics")]
    metrics::counter!("mana_detections_total").increment(n);
    #[cfg(feature = "pulse")]
    mana_pulse::observe::counter("detections").add(n);
    let _ = n;
}

/// Record the batch size used in a multi-frame inference invocation.
///
/// `n` is 1 for single-frame, 2+ when the NAPI-style drain grouped
/// multiple sources into one GPU call.  Tagged per model so branch
/// batching can be monitored independently.
#[inline]
pub fn batch_size(n: u64, model: &str) {
    #[cfg(feature = "metrics")]
    metrics::histogram!("mana_batch_size", "model" => model.to_owned()).record(n as f64);
    #[cfg(feature = "pulse")]
    mana_pulse::observe::histogram(&format!("batch_{model}")).record(n as f32);
    let _ = (n, model);
}

/// Increment the per-stage error counter.
#[inline]
pub fn stage_error(stage: &'static str) {
    #[cfg(feature = "metrics")]
    metrics::counter!("mana_frame_errors_total", "stage" => stage).increment(1);
    #[cfg(feature = "pulse")]
    mana_pulse::observe::counter(&format!("errors_{stage}")).inc();
    let _ = stage;
}

/// Emit a critical event.  Surfaces via the pulse event ring (then
/// snapshot + bus) when `pulse` is on; always logs at `tracing::error`.
#[inline]
pub fn critical(source: &'static str, message: &str) {
    tracing::error!(source = %source, "{message}");
    #[cfg(feature = "pulse")]
    mana_pulse::observe::event(source, mana_pulse::Level::Error, message);
    let _ = (source, message);
}

/// Emit a warning event.
#[inline]
pub fn warn_event(source: &'static str, message: &str) {
    tracing::warn!(source = %source, "{message}");
    #[cfg(feature = "pulse")]
    mana_pulse::observe::event(source, mana_pulse::Level::Warn, message);
    let _ = (source, message);
}

/// Spin up a Prometheus HTTP exporter at `addr` (e.g. `"0.0.0.0:9898"`).
///
/// Only available with the `metrics-prom` feature.
#[cfg(feature = "metrics-prom")]
pub fn init_prometheus(addr: std::net::SocketAddr) -> Result<(), String> {
    metrics_exporter_prometheus::PrometheusBuilder::new()
        .with_http_listener(addr)
        .install()
        .map_err(|e| format!("prometheus exporter: {e}"))
}
