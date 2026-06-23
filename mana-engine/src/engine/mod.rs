//! Pipeline engine — orchestrates source → preprocess → infer → postprocess → draw.

mod bus;
mod exec;
mod inference;
mod output;
pub(crate) mod strategy;

use crate::backends::SessionBackend;
use crate::config::CropConfig;
use crate::scene_sync::{SceneSync, SceneSyncConfig};
use crate::tracker::{Tracker, TrackerConfig};
use crate::traits::{Annotator, FrameSource, InferBackend, Postprocessor};
use mana_core::{InferenceConfig, ManaError, NmsParams, Task};
use mana_models::ManaSession;
use mana_postprocess::PostprocessInputBuilder;
use std::sync::{Arc, Mutex};
use strategy::Strategy;

/// Sentinal source used when no frame source is configured (predict_frame only).
pub(super) struct NoSource;

impl FrameSource for NoSource {
    fn next_frame(&mut self) -> Result<Option<crate::traits::Frame>, ManaError> {
        Err(ManaError::config(
            "no source: use predict_frame() instead of run_streaming()",
        ))
    }
}

/// Bundles the bus-publishing side of the pipeline into one struct so
/// the feature-gated `#[cfg(…)]` noise is concentrated here instead of
/// scattered across [`Pipeline`].
pub(super) struct BusPublishers {
    #[cfg(feature = "pulse-bus")]
    pub(super) _pulse_ticker: Option<mana_pulse::SnapshotTicker>,

    #[cfg(feature = "bus-detections")]
    pub(super) detection: Option<crate::bus_publisher::DetectionPublisher>,

    #[cfg(feature = "bus-poses")]
    pub(super) pose: Option<crate::bus_publisher::PosePublisher>,

    #[cfg(feature = "bus-segments")]
    pub(super) segment: Option<crate::bus_publisher::SegmentPublisher>,

    #[cfg(feature = "bus-frames")]
    pub(super) frame: Option<crate::bus_publisher::FramePublisher>,

    #[cfg(feature = "bus-frames")]
    pub(super) frames_every_n: u32,

    #[cfg(feature = "bus-crops")]
    pub(super) crop: Option<crate::bus_publisher::CropPublisher>,

    #[cfg(feature = "bus-entities")]
    pub(super) entities: Option<crate::bus_publisher::EntitiesPublisher>,
}

impl Default for BusPublishers {
    fn default() -> Self {
        Self {
            #[cfg(feature = "pulse-bus")]
            _pulse_ticker: None,
            #[cfg(feature = "bus-detections")]
            detection: None,
            #[cfg(feature = "bus-poses")]
            pose: None,
            #[cfg(feature = "bus-segments")]
            segment: None,
            #[cfg(feature = "bus-frames")]
            frame: None,
            #[cfg(feature = "bus-frames")]
            frames_every_n: 1,
            #[cfg(feature = "bus-crops")]
            crop: None,
            #[cfg(feature = "bus-entities")]
            entities: None,
        }
    }
}

/// End-to-end pipeline: source → preprocess → infer → postprocess → annotate.
///
/// Only fields consumed at runtime are stored.  Configuration that is passed
/// through to the postprocess builder (debug settings, filter thresholds) lives
/// exclusively in [`PostprocessInputBuilder`] after construction.
pub struct Pipeline<B: InferBackend, P: Postprocessor> {
    pub(super) source: Box<dyn FrameSource>,
    pub(super) infer_backend: B,
    pub(super) postprocessor: P,
    pub(super) annotator: Box<dyn Annotator>,
    pub(super) infer_cfg: InferenceConfig,
    pub(super) nms_overrides: Arc<Mutex<Option<NmsParams>>>,
    pub(super) crop: Option<CropConfig>,
    pub(super) square_crop: bool,
    pub(super) square_crop_offset: (i32, i32),
    pub(super) inference_branches: Vec<exec::InferenceBranch>,
    pub(super) output_sink: Option<crate::sink::AsyncOutputSink>,
    pub(super) postprocess_builder: PostprocessInputBuilder,
    /// Feature-gated bus publishers — read via `self.bus.*` in `bus.rs`.
    /// The `dead_code` lint is a false positive when all bus features are off.
    #[allow(dead_code)]
    pub(super) bus: BusPublishers,

    /// Compile‑time execution strategy (Strategy pattern).
    pub(super) strategy: Strategy,

    /// Per‑frame entity tracker — Kalman smoothing + identity persistence.
    pub(super) tracker: Tracker,

    /// Scene‑signal integrity layer — cardinality, POI lock, scene mode.
    /// Used under `#[cfg(feature = "bus-entities")]` — dead_code lint is a false positive.
    #[allow(dead_code)]
    pub(super) scene_sync: SceneSync,
}

/// Named-field assembly struct — replaces the 14-argument `Pipeline::new()`.
///
/// Pass-through fields (`debug_masks`, thresholds, `classes`, etc.) are
/// threaded into the postprocess builder and then **discarded** — the
/// builder inside `Pipeline` is the single source of truth.
pub struct PipelineAssembly<B: InferBackend, P: Postprocessor> {
    pub source: Box<dyn FrameSource>,
    pub infer_backend: B,
    pub postprocessor: P,
    pub annotator: Box<dyn Annotator>,
    pub nms: NmsParams,
    pub crop: Option<CropConfig>,
    pub square_crop: bool,
    pub square_crop_offset: (i32, i32),
    pub debug_masks: bool,
    pub debug_output_dir: Option<std::path::PathBuf>,
    pub min_component_area: Option<u64>,
    pub min_bbox_dim: Option<f32>,
    pub keypoint_confidence_threshold: f32,
    pub keypoint_visibility_threshold: f32,
    pub classes: Option<Vec<usize>>,
    pub tracker_config: crate::tracker::TrackerConfig,
    pub scene_sync_config: SceneSyncConfig,
}

impl<B: InferBackend, P: Postprocessor> Pipeline<B, P> {
    /// Assemble a pipeline from a [`PipelineAssembly`].
    #[must_use]
    pub fn new(assembly: PipelineAssembly<B, P>) -> Self {
        let PipelineAssembly {
            source,
            infer_backend,
            postprocessor,
            annotator,
            nms,
            crop,
            square_crop,
            square_crop_offset,
            debug_masks,
            debug_output_dir,
            min_component_area,
            min_bbox_dim,
            keypoint_confidence_threshold,
            keypoint_visibility_threshold,
            classes,
            tracker_config,
            scene_sync_config,
        } = assembly;

        let names = mana_core::compact_names(infer_backend.metadata().names.clone());
        let infer_cfg = InferenceConfig::from_nms(nms);
        let postprocess_builder = PostprocessInputBuilder::default()
            .names(names)
            .filter_isolated_fragments(infer_cfg.filter_isolated_fragments)
            .debug_masks(debug_masks)
            .debug_output_dir(debug_output_dir)
            .min_component_area(min_component_area.unwrap_or(0))
            .min_bbox_dim(min_bbox_dim.unwrap_or(0.0))
            .keypoint_confidence_threshold(keypoint_confidence_threshold)
            .keypoint_visibility_threshold(keypoint_visibility_threshold)
            .classes(classes);

        Self {
            source,
            infer_backend,
            postprocessor,
            annotator,
            infer_cfg,
            nms_overrides: Arc::new(Mutex::new(None)),
            crop,
            square_crop,
            square_crop_offset,
            inference_branches: Vec::new(),
            output_sink: None,
            postprocess_builder,
            bus: BusPublishers::default(),
            strategy: Strategy::default(),
            tracker: Tracker::new(tracker_config),
            scene_sync: SceneSync::new(&scene_sync_config),
        }
    }

    /// Detach the frame source, leaving a [`NoSource`] behind.
    ///
    /// The pipeline keeps working for [`predict_frame`](Self::predict_frame),
    /// which never touches the source; only `run_streaming` would now error.
    /// This is what the perception composition uses to split a config-built
    /// pipeline into a grab source (fed to the slot) and an inference engine
    /// (driven on demand by the runner).
    pub fn take_source(&mut self) -> Box<dyn FrameSource> {
        std::mem::replace(&mut self.source, Box::new(NoSource))
    }

    /// Add an inference branch that consumes the same preprocessed tensor as
    /// the primary model. Branches run concurrently and keep independent
    /// postprocessing results.
    pub fn add_inference_branch(
        &mut self,
        id: impl Into<String>,
        backend: Box<dyn InferBackend>,
        nms: NmsParams,
        device: impl Into<String>,
        precision: impl Into<String>,
    ) -> Result<(), ManaError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(ManaError::config("inference branch id cannot be empty"));
        }
        if self.inference_branches.iter().any(|branch| branch.id == id) {
            return Err(ManaError::config(format!(
                "duplicate inference branch id '{id}'"
            )));
        }
        let primary_shape = self.infer_backend.metadata().imgsz;
        let branch_shape = backend.metadata().imgsz;
        if branch_shape != primary_shape {
            return Err(ManaError::config(format!(
                "inference branch '{id}' input {:?} does not match primary input {:?}; shared preprocessing requires equal shapes",
                branch_shape, primary_shape
            )));
        }
        self.inference_branches.push(exec::InferenceBranch {
            id,
            backend,
            nms,
            device: device.into(),
            precision: precision.into(),
        });
        Ok(())
    }

    /// Model task type (detect, segment, pose).
    pub fn task(&self) -> Task {
        self.infer_backend.metadata().task
    }

    /// Model input resolution `(height, width)`.
    pub fn input_size(&self) -> mana_core::Dims {
        self.infer_backend.metadata().imgsz
    }

    /// Number of classes the model was trained on.
    pub fn num_classes(&self) -> usize {
        self.infer_backend.metadata().names.len()
    }

    /// Replace the execution strategy (e.g. after config-driven dispatch).
    pub(super) fn set_strategy(&mut self, strategy: Strategy) {
        self.strategy = strategy;
    }

    /// Update the tracker configuration at runtime without losing
    /// existing track identities.  Kalman parameters take effect on
    /// the next predicted measurement.
    pub fn set_tracker_config(&mut self, config: TrackerConfig) {
        self.tracker.set_config(config);
    }

    /// Enable or disable square crop and set its offset at runtime.
    ///
    /// `offset` is `(x, y)` in pixels. Positive `x` = right, positive `y` = down.
    /// The offset is clamped so the crop stays within image bounds.
    pub fn set_square_crop(&mut self, enabled: bool, offset: (i32, i32)) {
        self.square_crop = enabled;
        self.square_crop_offset = offset;
    }

    /// Returns a clone of the NMS-override handle for hot-reconfig.
    pub fn nms_handle(&self) -> Arc<Mutex<Option<NmsParams>>> {
        self.nms_overrides.clone()
    }

    /// Effective NMS params — overrides take precedence over `infer_cfg`.
    pub(super) fn effective_nms(&self) -> NmsParams {
        if let Some(ref overrides) = *self.nms_overrides.lock().unwrap_or_else(|e| {
            tracing::error!("nms_overrides mutex poisoned — recovering");
            e.into_inner()
        }) {
            return *overrides;
        }
        NmsParams::from(&self.infer_cfg)
    }

    /// Build a [`mana_postprocess::PostprocessInput`] from pipeline defaults
    /// and the per-frame data in `ifr` and `metadata`.
    pub(super) fn build_postprocess_input(
        &self,
        ifr: &mut crate::engine::inference::InferFrameResult,
        metadata: &mana_core::ModelMetadata,
        path: String,
    ) -> mana_postprocess::PostprocessInput {
        ifr.build_input(metadata, path, &self.postprocess_builder, self.effective_nms())
    }
}

// ── SessionBackend convenience constructors ─────────────────────

impl Pipeline<SessionBackend, crate::postprocessors::DefaultPostprocessor> {
    /// Create a pipeline from a session with default postprocessor and annotator.
    pub fn from_session(session: ManaSession, nms: NmsParams) -> Self {
        Self::from_session_with(
            session,
            crate::postprocessors::DefaultPostprocessor,
            Box::new(mana_viz::Annotator::new()),
            nms,
        )
    }
}

impl<P: Postprocessor> Pipeline<SessionBackend, P> {
    /// Create a pipeline from a session with a custom postprocessor.
    pub fn from_session_with(
        session: ManaSession,
        postprocessor: P,
        annotator: Box<dyn Annotator>,
        nms: NmsParams,
    ) -> Self {
        Self::from_session_with_tracker(
            session, postprocessor, annotator, nms, TrackerConfig::default(),
        )
    }

    /// Create a pipeline from a session with a custom postprocessor and
    /// explicit tracker configuration.
    pub fn from_session_with_tracker(
        session: ManaSession,
        postprocessor: P,
        annotator: Box<dyn Annotator>,
        nms: NmsParams,
        tracker_config: TrackerConfig,
    ) -> Self {
        let backend = SessionBackend::new(session);
        let names = mana_core::compact_names(backend.metadata().names.clone());
        let infer_cfg = InferenceConfig::new()
            .with_confidence(nms.confidence_threshold)
            .with_iou(nms.iou_threshold)
            .with_max_det(nms.max_det);
        let postprocess_builder = PostprocessInputBuilder::default()
            .names(names);

        Self {
            source: Box::new(NoSource),
            infer_backend: backend,
            postprocessor,
            annotator,
            infer_cfg,
            nms_overrides: Arc::new(Mutex::new(None)),
            crop: None,
            square_crop: false,
            square_crop_offset: (0, 0),
            inference_branches: Vec::new(),
            output_sink: None,
            postprocess_builder,
            bus: BusPublishers::default(),
            strategy: Strategy::default(),
            tracker: Tracker::new(tracker_config),
            scene_sync: SceneSync::new(&SceneSyncConfig::default()),
        }
    }
}
