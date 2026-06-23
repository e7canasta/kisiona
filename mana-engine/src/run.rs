//! Pipeline runner — standard frame callback with logging, saving, and
//! termination logic extracted from the CLI example so every consumer
//! (REST server, gRPC adapter, test harness) reuses the same orchestration.

use crate::config::OutputConfig;
use crate::traits::{Annotator, Frame, InferBackend, Postprocessor, ProcessedFrame};
use crate::Pipeline;
use mana_core::{ManaError, Results};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Immutable metadata bundle shared via [`Arc`] so the per-frame callback
/// closure only bumps an atomic ref-count instead of cloning strings and
/// output config.
struct FrameOutputContext {
    task: String,
    output: Option<OutputConfig>,
    model_name: String,
    model_precision: String,
    inference_device: String,
}

/// Orchestrator that wraps a [`Pipeline`] and provides the standard
/// per-frame callback: save annotated images / JSON, structured tracing,
/// and termination (max-frames / deadline).
pub struct Runner<B: InferBackend, P: Postprocessor> {
    pipeline: Pipeline<B, P>,
    /// Shared by the callback closure — an [`Arc`] clone is one atomic bump,
    /// not five string / config allocations per frame.
    ctx: Arc<FrameOutputContext>,
    max_frames: usize,
    deadline: Option<Instant>,
    count: usize,
    start: Instant,
}

impl<B: InferBackend, P: Postprocessor> Runner<B, P> {
    /// Create a new runner with termination bounds.
    ///
    /// `max_frames == usize::MAX` means "unlimited".
    /// `deadline == None` means "no wall-clock limit".
    pub fn new(pipeline: Pipeline<B, P>, max_frames: usize, deadline: Option<Instant>) -> Self {
        let task = pipeline.task().to_string();
        Self {
            pipeline,
            ctx: Arc::new(FrameOutputContext {
                task,
                output: None,
                model_name: String::new(),
                model_precision: String::new(),
                inference_device: String::new(),
            }),
            max_frames,
            deadline,
            count: 0,
            start: Instant::now(),
        }
    }

    /// Enable frame output (annotated images + JSON).
    pub fn with_output(
        mut self,
        output: OutputConfig,
        model_name: &str,
        model_precision: &str,
        inference_device: &str,
    ) -> Self {
        self.ctx = Arc::new(FrameOutputContext {
            task: self.ctx.task.clone(),
            output: Some(output),
            model_name: model_name.to_owned(),
            model_precision: model_precision.to_owned(),
            inference_device: inference_device.to_owned(),
        });
        self
    }

    /// Run the pipeline in streaming mode.
    ///
    /// Returns the number of frames processed.
    pub fn run_streaming(&mut self) -> Result<usize, ManaError> {
        self.start = Instant::now();
        self.count = 0;

        let max_frames = self.max_frames;
        let deadline = self.deadline;
        let ctx = Arc::clone(&self.ctx);
        let count = &mut self.count;
        let mut last_diag: HashMap<String, u16> = HashMap::new();

        self.pipeline.run_streaming(
            move |results: Results, frame: &Frame, annotator: &mut dyn Annotator| {
                *count += 1;
                let pm = ProcessedFrame {
                    frame,
                    results: &results,
                };
                handle_frame(&ctx, &pm, annotator, *count, &mut last_diag);

                if *count >= max_frames {
                    return ControlFlow::Break(());
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return ControlFlow::Break(());
                    }
                }
                ControlFlow::Continue(())
            },
        )?;

        Ok(self.count)
    }

    /// Run the pipeline in pipelined (postprocess worker thread) mode.
    ///
    /// Returns the number of frames processed.
    pub fn run_pipelined(&mut self) -> Result<usize, ManaError> {
        self.start = Instant::now();
        self.count = 0;

        let max_frames = self.max_frames;
        let deadline = self.deadline;
        let ctx = Arc::clone(&self.ctx);
        let count = &mut self.count;
        let mut last_diag: HashMap<String, u16> = HashMap::new();

        self.pipeline.run_pipelined(
            move |results: Results, frame: &Frame, annotator: &mut dyn Annotator| {
                *count += 1;
                let pm = ProcessedFrame {
                    frame,
                    results: &results,
                };
                handle_frame(&ctx, &pm, annotator, *count, &mut last_diag);

                if *count >= max_frames {
                    return ControlFlow::Break(());
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return ControlFlow::Break(());
                    }
                }
                ControlFlow::Continue(())
            },
        )?;

        Ok(self.count)
    }

    /// Total wall-clock time since `run_*` was called.
    pub fn elapsed_ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1000.0
    }

    /// Access the underlying pipeline (e.g. for enable_pulse, enable_bus_*).
    pub fn pipeline_mut(&mut self) -> &mut Pipeline<B, P> {
        &mut self.pipeline
    }

    /// Consume the runner and return the pipeline.
    pub fn into_pipeline(self) -> Pipeline<B, P> {
        self.pipeline
    }
}

/// Single-frame output gating shared by [`Runner`], `serve`, and any other
/// consumer.  Respects `save_every_n`, `save_on_state_change`, and per‑source
/// diag‑flag tracking so annotated images and JSON stay in sync with the bus.
pub fn try_save_debug_output(
    cfg: &OutputConfig,
    results: &Results,
    frame: &Frame,
    annotator: &mut dyn Annotator,
    idx: usize,
    last_diag: &mut HashMap<String, u16>,
    task: &str,
    model_name: &str,
    model_device: &str,
    model_precision: &str,
) {
    if !cfg.save && !cfg.save_json {
        return;
    }

    let save_now = if cfg.save_on_state_change {
        let source = frame
            .meta
            .source_id
            .as_deref()
            .map(|s| s.to_string())
            .unwrap_or_default();
        let prev = *last_diag.get(&source).unwrap_or(&0);
        let changed = results.diag_flags != 0 && results.diag_flags != prev;
        if changed {
            last_diag.insert(source, results.diag_flags);
        }
        changed
    } else if let Some(every_n) = cfg.save_every_n {
        idx % every_n as usize == 0
    } else {
        true
    };

    if !save_now {
        return;
    }

    let base = Path::new(&cfg.dir);
    let _ = std::fs::create_dir_all(base);
    let prefix = frame
        .meta
        .source_id
        .as_deref()
        .map(|id| format!("{id}_"))
        .unwrap_or_default();
    let name = format!("{prefix}frame_{idx:06}");

    if cfg.save {
        let mut annotated = (*frame.image).clone();
        annotator.draw(&mut annotated, results);
        let _ = annotated.save(base.join(format!("{name}.jpg")));
    }

    if cfg.save_json {
        let precision = if model_precision == "fp16" {
            "FP16"
        } else {
            "FP32"
        };
        let json = mana_core::build_annotation_json(
            results,
            task,
            model_name,
            model_device,
            precision,
        );
        let _ = std::fs::write(base.join(&name).with_extension("json"), &json);
    }
}

/// Thin adapter: calls [`try_save_debug_output`] then logs per‑frame stats.
fn handle_frame(
    ctx: &FrameOutputContext,
    pf: &ProcessedFrame,
    annotator: &mut dyn Annotator,
    idx: usize,
    last_diag: &mut HashMap<String, u16>,
) {
    let frame = pf.frame;
    let results = pf.results;

    if let Some(cfg) = &ctx.output {
        try_save_debug_output(
            cfg,
            results,
            frame,
            annotator,
            idx,
            last_diag,
            &ctx.task,
            &ctx.model_name,
            &ctx.inference_device,
            &ctx.model_precision,
        );
    }

    let n_box = results.boxes.as_ref().map_or(0, |b| b.len());
    let n_poly = results.polygons.as_ref().map_or(0, |p| p.items.len());
    let n_pose = results.keypoints.as_ref().map_or(0, |k| k.len())
        + results
            .branches
            .iter()
            .filter_map(|branch| branch.results.keypoints.as_ref())
            .map(|keypoints| keypoints.len())
            .sum::<usize>();
    let pre_ms = results.speed.preprocess_ms.unwrap_or(0.0);
    let inf_ms = results.speed.inference_ms.unwrap_or(0.0);
    let post_ms = results.speed.postprocess_ms.unwrap_or(0.0);
    let total_ms = results.speed.total_ms().unwrap_or(0.0);

    tracing::info!(
        target: "mana.frame",
        frame = idx,
        source = %frame.meta.source_id.as_deref().unwrap_or("-"),
        boxes = n_box,
        polygons = n_poly,
        pose = n_pose,
        pre_ms,
        inf_ms,
        post_ms,
        total_ms,
        path = %frame.meta.path,
        "frame"
    );
}

