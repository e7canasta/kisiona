use super::inference::process_branch_job;
use super::strategy::Strategy;
use super::Pipeline;
use crate::metrics as mn;
use crate::traits::{Annotator, Frame, InferBackend, Postprocessor};
use image::DynamicImage;
use mana_core::{format_detections, ManaError, NmsParams, Results, SourceId};
use mana_core::results::{BboxJson, Polygon, Polygons};
use mana_postprocess::PostprocessInput;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::mpsc;
use tracing::trace_span;

pub(crate) struct InferenceBranch {
    pub id: String,
    pub backend: Box<dyn InferBackend>,
    pub nms: NmsParams,
    pub device: String,
    pub precision: String,
}

pub(super) struct PostprocessJob {
    input: PostprocessInput,
    branches: Vec<BranchPostprocessJob>,
    pre_ms: f64,
    inf_ms: f64,
    frame: Frame,
    crop_rect: Option<mana_core::CropRect>,
}

pub(super) struct BranchPostprocessJob {
    pub id: String,
    pub task: mana_core::Task,
    pub model_name: String,
    pub device: String,
    pub precision: String,
    pub input: PostprocessInput,
    pub pre_ms: f64,
    pub inf_ms: f64,
}

struct PipelinedFrame {
    results: Results,
    frame: Frame,
}

pub(super) fn frame_filename(path: &str, idx: usize) -> String {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("frame");
    if stem.parse::<u64>().is_ok() || stem.starts_with("frame") {
        format!("frame_{idx:06}.jpg")
    } else {
        format!("{stem}.jpg")
    }
}

impl<B: InferBackend, P: Postprocessor> Pipeline<B, P> {
    /// Run the pipeline in streaming mode, yielding results via `callback`.
    pub fn run_streaming(
        &mut self,
        callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        match &self.strategy {
            Strategy::Simple => self.run_streaming_simple(callback),
            Strategy::Drain {
                max_size,
                timeout_ms,
                source_count,
                source_max_latency_ms,
            } => {
                let max_size = *max_size;
                let timeout_ms = *timeout_ms;
                let source_count = *source_count;
                let source_max_latency_ms = source_max_latency_ms.clone();
                self.run_streaming_drain(
                    max_size,
                    timeout_ms,
                    source_count,
                    &source_max_latency_ms,
                    callback,
                )
            }
        }
    }

    /// Run the pipeline with inference on a dedicated background thread,
    /// yielding results via `callback`.
    pub fn run_pipelined(
        &mut self,
        callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        match &self.strategy {
            Strategy::Simple => self.run_pipelined_simple(callback),
            Strategy::Drain {
                max_size,
                timeout_ms,
                source_count,
                source_max_latency_ms,
            } => {
                let max_size = *max_size;
                let timeout_ms = *timeout_ms;
                let source_count = *source_count;
                let source_max_latency_ms = source_max_latency_ms.clone();
                self.run_pipelined_drain(
                    max_size,
                    timeout_ms,
                    source_count,
                    &source_max_latency_ms,
                    callback,
                )
            }
        }
    }

    fn run_streaming_simple(
        &mut self,
        mut callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        loop {
            let frame = match self.next_frame_with_metrics()? {
                Some(f) => f,
                None => break,
            };
            let result = self.predict_frame(
                frame.image.as_ref(),
                &frame.meta.path,
                frame.meta.source_id.as_deref(),
            )?;
            if self
                .log_and_callback(result, &mut callback, frame)
                .is_break()
            {
                break;
            }
        }
        Ok(())
    }

    fn run_pipelined_simple(
        &mut self,
        mut callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        let pipe = PipelinedPipe::spawn();
        let mut sent = 0usize;

        loop {
            let frame = match self.next_frame_with_metrics()? {
                Some(f) => f,
                None => break,
            };

            let ifr = self.infer_frame(
                frame.image.as_ref(),
                frame.meta.source_id.as_deref(),
            )?;

            let job = self.build_job_from_ifr(ifr, frame)?;

            if sent > 0 {
                match pipe.recv()? {
                    Some(pipelined) => {
                        if self
                            .log_and_callback(pipelined.results, &mut callback, pipelined.frame)
                            .is_break()
                        {
                            pipe.abort();
                            return Ok(());
                        }
                    }
                    None => return Ok(()),
                }
            }

            pipe.send(job)?;
            sent += 1;
        }

        pipe.drain(|results, frame| {
            self.log_and_callback(results, &mut callback, frame)
        })?;

        Ok(())
    }

    fn run_streaming_drain(
        &mut self,
        max_size: usize,
        timeout_ms: u64,
        source_count: usize,
        source_max_latency_ms: &HashMap<String, u64>,
        mut callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        loop {
            let batch = match self.drain_batch(
                max_size,
                timeout_ms,
                source_count,
                source_max_latency_ms,
            )? {
                batch if batch.is_empty() => break,
                batch => batch,
            };

            let images: Vec<&DynamicImage> = batch.iter().map(|f| f.image.as_ref()).collect();
            let paths: Vec<&str> = batch.iter().map(|f| f.meta.path.as_str()).collect();
            let source_ids: Vec<Option<&str>> =
                batch.iter().map(|f| f.meta.source_id.as_deref()).collect();

            let results = self.predict_batch(&images, &paths, &source_ids)?;

            for (frame, result) in batch.into_iter().zip(results) {
                if self
                    .log_and_callback(result, &mut callback, frame)
                    .is_break()
                {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn run_pipelined_drain(
        &mut self,
        max_size: usize,
        timeout_ms: u64,
        source_count: usize,
        source_max_latency_ms: &HashMap<String, u64>,
        mut callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        let pipe = PipelinedPipe::spawn();
        let mut sent = 0usize;

        loop {
            let batch = match self.drain_batch(
                max_size,
                timeout_ms,
                source_count,
                source_max_latency_ms,
            )? {
                batch if batch.is_empty() => break,
                batch => batch,
            };

            let images: Vec<&DynamicImage> = batch.iter().map(|f| f.image.as_ref()).collect();
            let source_ids: Vec<Option<&str>> =
                batch.iter().map(|f| f.meta.source_id.as_deref()).collect();

            let ifrs = self.infer_batch(&images, &source_ids)?;

            for (frame, ifr) in batch.into_iter().zip(ifrs) {
                let job = self.build_job_from_ifr(ifr, frame)?;

                if sent > 0 {
                    match pipe.recv()? {
                        Some(pipelined) => {
                            if self
                                .log_and_callback(
                                    pipelined.results,
                                    &mut callback,
                                    pipelined.frame,
                                )
                                .is_break()
                            {
                                pipe.abort();
                                return Ok(());
                            }
                        }
                        None => return Ok(()),
                    }
                }

                pipe.send(job)?;
                sent += 1;
            }
        }

        pipe.drain(|results, frame| {
            self.log_and_callback(results, &mut callback, frame)
        })?;

        Ok(())
    }

    fn next_frame_with_metrics(&mut self) -> Result<Option<Frame>, ManaError> {
        let t0 = std::time::Instant::now();
        let frame = match self.source.next_frame().inspect_err(|_| {
            mn::stage_error(mn::stage::DECODE);
        })? {
            Some(f) => f,
            None => return Ok(None),
        };
        mn::stage_ms(
            mn::stage::DECODE,
            t0.elapsed().as_secs_f64() * 1000.0,
            frame.meta.source_id.as_deref(),
        );
        mn::frame_produced();
        Ok(Some(frame))
    }

    pub(super) fn drain_batch(
        &mut self,
        max_size: usize,
        timeout_ms: u64,
        source_count: usize,
        source_max_latency_ms: &HashMap<String, u64>,
    ) -> Result<Vec<Frame>, ManaError> {
        let t0 = std::time::Instant::now();
        let first = match self.source.next_frame().inspect_err(|_| {
            mn::stage_error(mn::stage::DECODE);
        })? {
            Some(f) => f,
            None => return Ok(Vec::new()),
        };
        let source_id = first.meta.source_id.clone();
        mn::stage_ms(
            mn::stage::DECODE,
            t0.elapsed().as_secs_f64() * 1000.0,
            source_id.as_deref(),
        );
        mn::frame_produced();

        let mut batch = vec![first];
        let mut index_by_source: HashMap<SourceId, usize> =
            HashMap::with_capacity(max_size);

        let cap = if max_size > 0 { max_size } else { usize::MAX };
        let deadline =
            std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
        loop {
            if batch.len() >= cap {
                break;
            }
            if !source_max_latency_ms.is_empty()
                && any_latency_exceeded(&batch, source_max_latency_ms)
            {
                tracing::debug!(
                    batch_size = batch.len(),
                    "flushing batch: latency budget exceeded"
                );
                break;
            }
            let t = std::time::Instant::now();
            match self.source.try_next_frame().inspect_err(|_| {
                mn::stage_error(mn::stage::DECODE);
            })? {
                Some(frame) => {
                    let sid = frame.meta.source_id.clone();
                    mn::stage_ms(
                        mn::stage::DECODE,
                        t.elapsed().as_secs_f64() * 1000.0,
                        sid.as_deref(),
                    );
                    mn::frame_produced();

                    if let Some(pos) = sid
                        .as_ref()
                        .and_then(|id| index_by_source.get_mut(id))
                    {
                        batch[*pos] = frame;
                    } else {
                        if let Some(ref id) = sid {
                            index_by_source.insert(id.clone(), batch.len());
                        }
                        batch.push(frame);
                    }
                }
                None => {
                    if source_count <= 1 || t >= deadline {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }

        if batch.len() > 1 {
            let ids: Vec<_> = batch
                .iter()
                .filter_map(|f| f.meta.source_id.as_deref())
                .collect::<Vec<_>>();
            tracing::info!(
                batch_size = batch.len(),
                sources = %ids.join(", "),
                "batch drained",
            );
        } else if source_count > 1 && batch.len() == 1 {
            let active_id = batch[0].meta.source_id.as_deref().unwrap_or("-");
            tracing::debug!(
                batch_size = 1,
                active_source = %active_id,
                configured_sources = source_count,
                "batch drained — single frame (other sources idle)",
            );
        }

        Ok(batch)
    }

    fn build_job_from_ifr(
        &self,
        mut ifr: super::inference::InferFrameResult,
        frame: Frame,
    ) -> Result<PostprocessJob, ManaError> {
        let metadata = self.infer_backend.metadata().clone();

        let input = self.build_postprocess_input(&mut ifr, &metadata, frame.meta.path.clone());

        let branches = ifr
            .branches
            .drain(..)
            .map(|branch| {
                branch.into_postprocess_job(
                    ifr.transform,
                    ifr.inference_shape,
                    &frame.meta.path,
                    ifr.pre_ms,
                )
            })
            .collect();

        Ok(PostprocessJob {
            input,
            branches,
            pre_ms: ifr.pre_ms,
            inf_ms: ifr.inf_ms,
            frame,
            crop_rect: ifr.crop_rect,
        })
    }

    pub(super) fn log_and_callback(
        &mut self,
        #[cfg_attr(not(feature = "bus-entities"), allow(unused_mut))] mut results: Results,
        callback: &mut impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
        frame: Frame,
    ) -> ControlFlow<()> {
        // ── Tracker update + carrier signal ────────────────────────
        #[cfg(feature = "bus-entities")]
        {
            // When the primary model carries no keypoints (e.g. it is a segment
            // model) but a pose branch ran on the same frame, fold the branch's
            // keypoints into `results.keypoints`, re-aligned by IoU to the
            // primary boxes so `smooth_entities` indexes them correctly.
            merge_branch_keypoints_into_primary(&mut results);

            let detections: Vec<crate::tracker::RawDetection> = results
                .boxes
                .as_ref()
                .map(|b| {
                    (0..b.len())
                        .map(|i| {
                            let row = b.data.row(i);
                            crate::tracker::RawDetection {
                                class_id: row[5] as usize,
                                confidence: row[4],
                                bbox: [row[0], row[1], row[2], row[3]],
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();

            let t_track = std::time::Instant::now();
            self.tracker.update(&detections);
            let track_ms = t_track.elapsed().as_secs_f64() * 1000.0;

            self.tracker.smooth_entities(&results);

            let profile_id = self.tracker.update_profile();

            let sync = self.scene_sync.observe(self.tracker.smoothed_entities());

            results.diag_flags = sync.diag_flags;

            let entity_msg = crate::perception_bridge::results_to_tracked_entity_msg(
                &self.tracker,
                &results,
                frame.meta.index,
                frame.meta.source_id.as_deref(),
                track_ms as f32,
                profile_id,
                &sync,
            );
            self.emit_entities(entity_msg);

            // Swap raw postprocess polygons with tracker-smoothed canonical
            // contours so annotated images + JSON show what the bus carries.
            if let Some(mut polys) = results.polygons.take() {
                let items: Vec<Polygon> = self.tracker
                    .smoothed_entities()
                    .iter()
                    .filter_map(|smooth| {
                        let ctr = smooth.contour.as_ref()?;
                        if ctr.count == 0 { return None; }
                        let points: Vec<(f32, f32)> = ctr.points[..ctr.count as usize]
                            .iter().map(|p| (p[0], p[1])).collect();
                        Some(Polygon {
                            points,
                            class: smooth.class_id as usize,
                            confidence: smooth.confidence,
                            bbox: BboxJson {
                                x1: smooth.bbox[0],
                                y1: smooth.bbox[1],
                                x2: smooth.bbox[2],
                                y2: smooth.bbox[3],
                            },
                        })
                    })
                    .collect();
                results.polygons = Some(Polygons::new(items, polys.orig_shape));
            }
        }

        self.emit_detections(&results, frame.meta.index, frame.meta.source_id.as_deref());
        self.emit_poses(&results, frame.meta.index);
        self.emit_segments(&results, frame.meta.index);
        self.emit_frame(&frame);
        self.emit_crops(&frame, &results);

        let (pre, inf, post) = results.speed.unwrap_or_defaults();
        let crop_str = match results.crop_rect {
            Some(ref c) => format!(" crop:{}×{}+{}+{}", c.w, c.h, c.x, c.y),
            None => String::new(),
        };
        tracing::debug!(
            "{:>4} — {:>4}×{:<4}{} {:6.1}ms pre + {:6.1}ms inf + {:6.1}ms post | {}",
            frame.meta.index,
            results.orig_shape.w,
            results.orig_shape.h,
            crop_str,
            pre,
            inf,
            post,
            format_detections(&results),
        );

        let annotator = &mut *self.annotator;
        callback(results, &frame, annotator)
    }
}

/// Fold pose-branch keypoints into the primary `Results`.
///
/// A segment primary produces boxes + polygons but no keypoints; a pose branch
/// run on the same frame produces its own boxes + keypoints, indexed to the
/// branch's detections. `smooth_entities` reads `results.keypoints.row(di)`
/// where `di` is the primary box index, so the branch keypoints must be
/// re-ordered to align with the primary boxes. We match each primary box to the
/// best-IoU branch box and copy its keypoint row; unmatched rows stay zeroed.
///
/// No-op when the primary already has keypoints, there are no boxes, or no pose
/// branch is present.
#[cfg(feature = "bus-entities")]
fn merge_branch_keypoints_into_primary(results: &mut Results) {
    use ndarray::Array2;

    const IOU_MATCH_MIN: f32 = 0.3;

    if results.keypoints.is_some() {
        return;
    }
    let Some(primary_boxes) = results.boxes.as_ref() else {
        return;
    };

    // First pose branch that carries both boxes and keypoints.
    let Some(branch) = results.branches.iter().find(|b| {
        b.results.keypoints.as_ref().is_some_and(|k| k.data.ncols() > 0)
            && b.results.boxes.is_some()
    }) else {
        return;
    };
    let src_kpts = branch.results.keypoints.as_ref().unwrap();
    let src_boxes = branch.results.boxes.as_ref().unwrap();

    let n = primary_boxes.len();
    let cols = src_kpts.num_keypoints * src_kpts.dim_per_kpt;
    if n == 0 || cols == 0 || src_boxes.is_empty() {
        return;
    }

    let prim_xyxy = primary_boxes.xyxy();
    let src_xyxy = src_boxes.xyxy();
    let mut data = Array2::<f32>::zeros((n, cols));

    for i in 0..n {
        let pb = [
            prim_xyxy[[i, 0]],
            prim_xyxy[[i, 1]],
            prim_xyxy[[i, 2]],
            prim_xyxy[[i, 3]],
        ];
        let mut best_j = None;
        let mut best_iou = IOU_MATCH_MIN;
        for j in 0..src_boxes.len() {
            let sb = [
                src_xyxy[[j, 0]],
                src_xyxy[[j, 1]],
                src_xyxy[[j, 2]],
                src_xyxy[[j, 3]],
            ];
            let iou = iou_xyxy(&pb, &sb);
            if iou > best_iou {
                best_iou = iou;
                best_j = Some(j);
            }
        }
        if let Some(j) = best_j {
            let src_row = src_kpts.data.row(j);
            data.row_mut(i).assign(&src_row);
        }
    }

    results.keypoints = Some(mana_core::results::Keypoints::with_dim(
        data,
        results.orig_shape,
        src_kpts.num_keypoints,
        src_kpts.dim_per_kpt,
    ));
}

/// Axis-aligned IoU of two `[x1, y1, x2, y2]` boxes.
#[cfg(feature = "bus-entities")]
fn iou_xyxy(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Check whether any frame in the batch has exceeded its per‑source
/// latency budget.
fn any_latency_exceeded(
    batch: &[Frame],
    budgets: &HashMap<String, u64>,
) -> bool {
    for frame in batch {
        let sid = frame.meta.source_id.as_deref().unwrap_or("");
        if let Some(&max_ms) = budgets.get(sid) {
            if let Some(captured) = frame.meta.captured_at {
                let waited_ms = captured.elapsed().as_millis() as u64;
                if waited_ms > max_ms {
                    tracing::debug!(
                        source_id = %sid,
                        waited_ms,
                        max_ms,
                        "latency budget exceeded"
                    );
                    return true;
                }
            }
        }
    }
    false
}

// ── PipelinedPipe: worker thread + channels ─────────────────────────

struct PipelinedPipe {
    job_tx: mpsc::Sender<PostprocessJob>,
    frame_rx: mpsc::Receiver<PipelinedFrame>,
    handle: std::thread::JoinHandle<()>,
}

impl PipelinedPipe {
    fn spawn() -> Self {
        let (job_tx, job_rx) = mpsc::channel::<PostprocessJob>();
        let (frame_tx, frame_rx) = mpsc::channel::<PipelinedFrame>();

        let handle = std::thread::spawn(move || {
            while let Ok(job) = job_rx.recv() {
                let inference_shape = job.input.inference_shape;
                let pre_ms = job.pre_ms;
                let inf_ms = job.inf_ms;
                let frame = job.frame;

                let t0 = std::time::Instant::now();
                let _span = trace_span!("postprocess_worker", idx = frame.meta.index).entered();
                let mut results = mana_postprocess::postprocess(job.input);
                let post_ms = t0.elapsed().as_secs_f64() * 1000.0;
                mn::stage_ms(
                    mn::stage::POSTPROCESS,
                    post_ms,
                    frame.meta.source_id.as_deref(),
                );
                let n_det = results.boxes.as_ref().map(|b| b.len() as u64).unwrap_or(0);
                mn::detections(n_det);

                results.speed = mana_core::Speed {
                    preprocess_ms: Some(pre_ms),
                    inference_ms: Some(inf_ms),
                    postprocess_ms: Some(post_ms),
                };
                results.inference_shape = inference_shape;
                results.crop_rect = job.crop_rect;
                results.branches = job
                    .branches
                    .into_iter()
                    .map(|branch| process_branch_job(branch, job.crop_rect))
                    .collect();

                if frame_tx.send(PipelinedFrame { results, frame }).is_err() {
                    break;
                }
            }
        });

        Self {
            job_tx,
            frame_rx,
            handle,
        }
    }

    fn send(&self, job: PostprocessJob) -> Result<(), ManaError> {
        self.job_tx
            .send(job)
            .map_err(|_| ManaError::config("postprocess worker died"))
    }

    fn recv(&self) -> Result<Option<PipelinedFrame>, ManaError> {
        self.frame_rx
            .recv()
            .map(Some)
            .map_err(|_| ManaError::config("postprocess worker died"))
    }

    fn drain(
        self,
        mut cb: impl FnMut(Results, Frame) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        let Self { job_tx, frame_rx, handle } = self;
        drop(job_tx);

        for pipelined in frame_rx {
            if cb(pipelined.results, pipelined.frame).is_break() {
                break;
            }
        }

        let _ = handle.join();
        Ok(())
    }

    fn abort(self) {
        let Self { job_tx, frame_rx, handle } = self;
        drop(job_tx);
        drop(frame_rx);
        let _ = handle.join();
    }
}
