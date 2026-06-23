//! Async output sink — file I/O off the main pipeline thread.
//!
//! Encoding + writing JPEG and JSON for every frame can easily cost
//! 5–15 ms each at 1080p; doing it inline pins the pipeline to disk
//! throughput.  This sink owns a single worker thread fed via an
//! [`mpsc`] channel so the main thread returns immediately once the
//! annotated image is ready.
//!
//! Back-pressure is bounded by a `sync_channel` with a small capacity:
//! if the writer falls behind, the producer eventually blocks rather
//! than allocating without bound.  That matches the postprocess worker
//! pattern already used by [`crate::engine::Pipeline::run_pipelined`].
//!
//! Use [`Pipeline::enable_async_output`](crate::engine::Pipeline::enable_async_output)
//! to wire one in.  Call
//! [`Pipeline::flush_output`](crate::engine::Pipeline::flush_output)
//! (or just drop the pipeline) to wait for pending writes.

use crate::metrics as mn;
use image::DynamicImage;
use mana_core::ManaError;
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread::JoinHandle;
use tracing::warn;

/// One write job: the annotated image, its JSON sidecar, and target paths.
pub(crate) struct OutputJob {
    pub image: DynamicImage,
    pub image_path: PathBuf,
    pub json: String,
    pub json_path: PathBuf,
    /// Source identifier for per-camera SAVE-stage latency metrics.
    pub source_id: Option<mana_core::SourceId>,
}

/// Dedicated worker thread that encodes + writes output frames.
///
/// `Drop` waits for the worker to drain remaining jobs so no
/// output is silently lost at shutdown.
pub struct AsyncOutputSink {
    tx: Option<mpsc::SyncSender<OutputJob>>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncOutputSink {
    /// Spawn a worker.  Capacity is the maximum number of pending writes
    /// before the producer blocks — small values keep peak memory low,
    /// larger values absorb decode/inference bursts.
    pub fn start(capacity: usize) -> Self {
        let (tx, rx) = mpsc::sync_channel::<OutputJob>(capacity.max(1));
        let handle = std::thread::Builder::new()
            .name("mana-output-sink".into())
            .spawn(move || worker_loop(rx))
            .expect("spawn output sink worker");
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }

    /// Submit a write job. Blocks if the queue is full (back-pressure).
    pub(crate) fn submit(&self, job: OutputJob) -> Result<(), ManaError> {
        match self.tx.as_ref() {
            Some(tx) => tx
                .send(job)
                .map_err(|_| ManaError::io("output sink worker died".to_string())),
            None => Err(ManaError::io("output sink already flushed".to_string())),
        }
    }

    /// Drop the sender and join the worker — waits for the queue to drain.
    pub fn flush(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AsyncOutputSink {
    fn drop(&mut self) {
        self.flush();
    }
}

fn worker_loop(rx: mpsc::Receiver<OutputJob>) {
    while let Ok(job) = rx.recv() {
        let t0 = std::time::Instant::now();
        if let Err(e) = job.image.save(&job.image_path) {
            mn::stage_error(mn::stage::SAVE);
            warn!(path = %job.image_path.display(), error = %e, "save image failed");
            continue;
        }
        if let Err(e) = std::fs::write(&job.json_path, &job.json) {
            mn::stage_error(mn::stage::SAVE);
            warn!(path = %job.json_path.display(), error = %e, "save json failed");
            continue;
        }
        mn::stage_ms(
            mn::stage::SAVE,
            t0.elapsed().as_secs_f64() * 1000.0,
            job.source_id.as_deref(),
        );
    }
}
