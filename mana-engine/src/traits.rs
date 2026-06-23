//! Component traits: swappable pipeline stages.
//!
//! Each trait is a single pipeline stage. Implementations live in
//! this crate and wrap existing mana-* components.

use image::DynamicImage;
use mana_core::{ManaError, ModelMetadata, Results, SourceId};
use mana_io::SourceMeta;
use mana_postprocess::PostprocessInput;
use mana_preprocess::PreprocessResult;
use std::sync::Arc;

/// Metadata for a single decoded frame.
#[derive(Debug, Clone)]
pub struct FrameMeta {
    /// Human-readable path.
    pub path: String,
    /// Zero-based frame index.
    pub index: u32,
    /// Total frames if known.
    pub total_frames: Option<usize>,
    /// Frames per second if source is video.
    pub fps: Option<f32>,
    /// Identifies the source in a multi-source pipeline (e.g. `"cam_north"`).
    /// `None` when running with a single source.
    pub source_id: Option<SourceId>,
    /// Instant at which the frame was captured (set by the source).
    /// Used for per-source latency budget tracking in batched inference.
    pub captured_at: Option<std::time::Instant>,
}

/// A decoded frame with metadata.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Pixel data — shared via `Arc` for zero-copy from RTSP sources.
    pub image: Arc<DynamicImage>,
    /// Source path, index, frame count, fps.
    pub meta: FrameMeta,
}

impl From<SourceMeta> for FrameMeta {
    fn from(sm: SourceMeta) -> Self {
        Self {
            path: sm.path,
            index: sm.index,
            total_frames: sm.total_frames,
            fps: sm.fps,
            source_id: sm.source_id,
            captured_at: Some(std::time::Instant::now()),
        }
    }
}

/// Domain event: a frame that has been through the full pipeline.
///
/// Crosses the boundary from inference engine → application layer.
/// All fields are borrowed — zero heap allocation, zero pixel copy.
pub struct ProcessedFrame<'a> {
    /// The original frame (zero-copy — `Arc<DynamicImage>` inside).
    pub frame: &'a Frame,
    /// Inference results (detections, poses, segments).
    pub results: &'a Results,
}

/// Yields decoded frames from any source (image, directory, video, stream).
pub trait FrameSource: Send {
    /// Return the next frame, or `None` when exhausted.
    fn next_frame(&mut self) -> Result<Option<Frame>, ManaError>;

    /// Non-blocking poll: returns the next frame if one is immediately
    /// available, or `None` without blocking.
    ///
    /// Default implementation falls back to [`next_frame`](FrameSource::next_frame).
    fn try_next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
        Ok(None)
    }

    /// Total number of frames, if known ahead of time.
    fn total_frames(&self) -> Option<usize> {
        None
    }

    /// Frames per second for video sources.
    fn fps(&self) -> Option<f32> {
        None
    }
}

/// Raw tensors produced by an inference engine.
#[derive(Debug, Clone)]
pub struct InferOutput {
    /// Raw f32 data per output tensor. Index 0 = detections, 1 = protos.
    pub tensors: Vec<Vec<f32>>,
    /// Shape per output tensor. E.g. `[1, 116, 8400]` for detections.
    pub shapes: Vec<Vec<usize>>,
}

/// Runs model inference on a preprocessed f32 tensor.
pub trait InferBackend: Send {
    /// Preprocess an image into an NCHW tensor ready for inference.
    ///
    /// The returned [`PreprocessResult`] owns the tensor data and the
    /// coordinate transform — no copy occurs.  The default implementation
    /// delegates to [`mana_preprocess::preprocess`] using this backend's
    /// [`metadata`](InferBackend::metadata) `imgsz`.
    fn preprocess(&self, image: &DynamicImage) -> Result<PreprocessResult, ManaError> {
        let imgsz = self.metadata().imgsz;
        Ok(mana_preprocess::preprocess(image, imgsz))
    }

    /// Run inference. The input is a flat `[1*3*H*W]` f32 NCHW tensor.
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError>;

    /// Run batched inference on `[batch_size * 3 * H * W]` f32 data.
    ///
    /// The default implementation delegates to [`infer`](InferBackend::infer)
    /// when `batch_size == 1` and returns an error for unsupported sizes.
    fn infer_batch(
        &mut self,
        input_tensor: &[f32],
        batch_size: usize,
    ) -> Result<InferOutput, ManaError> {
        if batch_size == 1 {
            self.infer(input_tensor)
        } else {
            Err(ManaError::config(format!(
                "batched inference not supported by this backend (requested batch={batch_size})"
            )))
        }
    }

    /// Model metadata (task, class names, imgsz, etc.).
    fn metadata(&self) -> &ModelMetadata;

    /// Batch size the model was compiled for. 1 = single-frame only.
    fn compiled_batch(&self) -> usize {
        1
    }
}

/// Post-processes raw inference output into detections.
pub trait Postprocessor: Send {
    /// Run postprocessing (NMS, mask decode, keypoint extraction).
    fn process(&self, input: PostprocessInput) -> Results;
}

/// Annotates a frame with detection results.
pub trait Annotator {
    /// Draw boxes, polygons, and keypoints onto the image.
    fn draw(&mut self, image: &mut DynamicImage, results: &Results);

    /// Enable or disable polygon outline drawing.
    ///
    /// Custom annotators that don't draw polygons may ignore this.
    fn set_draw_polygons(&mut self, _enabled: bool) {}
}

// ── trait-object impls for dynamic dispatch ───────────────────────

impl InferBackend for Box<dyn InferBackend> {
    fn preprocess(&self, image: &DynamicImage) -> Result<PreprocessResult, ManaError> {
        self.as_ref().preprocess(image)
    }
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError> {
        self.as_mut().infer(input_tensor)
    }
    fn infer_batch(
        &mut self,
        input_tensor: &[f32],
        batch_size: usize,
    ) -> Result<InferOutput, ManaError> {
        self.as_mut().infer_batch(input_tensor, batch_size)
    }
    fn metadata(&self) -> &ModelMetadata {
        self.as_ref().metadata()
    }
    fn compiled_batch(&self) -> usize {
        self.as_ref().compiled_batch()
    }
}

impl Postprocessor for Box<dyn Postprocessor> {
    fn process(&self, input: PostprocessInput) -> Results {
        self.as_ref().process(input)
    }
}

impl Annotator for Box<dyn Annotator> {
    fn draw(&mut self, image: &mut DynamicImage, results: &Results) {
        self.as_mut().draw(image, results)
    }
    fn set_draw_polygons(&mut self, enabled: bool) {
        self.as_mut().set_draw_polygons(enabled)
    }
}
