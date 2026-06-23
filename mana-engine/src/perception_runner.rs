//! Fabric-side dynamic perception pipeline — the reconcile + schedule core.
//!
//! This is the half of the seam that lives in the fabric, in the **correct**
//! model: not a request server.  The brain publishes a declarative
//! [`PerceptionSpecMsg`] (its desired perception set for the current FSM
//! state); the runner **reconciles** its active node set to that spec and, on
//! each tick, runs the nodes whose **cadence** is due — publishing detections
//! into per-`(stream, model)` slots the brain reads.  Nothing is "asked": the
//! brain declares state and reads registers.
//!
//! **Mechanism, not policy.**  Cadence travels in the node (`cadence_kind` +
//! `cadence_ns`), so the runner just honours it — it never decides *what* or
//! *when* on its own.  `Periodic` and `Cron` collapse to one mechanism here
//! ("min interval since last run"); the brain-side distinction (e.g. halving
//! `Periodic` in Alert mode) stays in the brain, which simply re-emits a spec
//! with a smaller `cadence_ns`.  The runner stays dumb and deterministic.
//!
//! **Three seams keep the core bus-free and unit-testable:** [`FrameProvider`]
//! (the grab loop), [`InferHandler`] (the `Pipeline`), and [`ResultSink`] (the
//! transport).  [`PerceptionRunner::apply_spec`] + [`PerceptionRunner::tick`]
//! are pure logic over those seams, with the clock injected — so the schedule
//! is tested with fakes and no shared memory.  [`BusResultSink`] is the only
//! piece that touches iceoryx2.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use image::DynamicImage;
use mana_bus::payload::{
    Cadence, DetectionMsg, PerceptionNode, PerceptionSpecMsg, PERCEPTION_MODEL_ID_LEN,
    PERCEPTION_STREAM_ID_LEN,
};
use mana_core::{ManaError, Results};

use crate::bus_bridge::results_to_detection_msg;
use crate::traits::{Frame, FrameSource, InferBackend, Postprocessor};
use crate::Pipeline;

/// Supplies the latest decoded frame for a stream id — the grab seam.
///
/// Implemented by the grab loop; the runner only reads.  `None` means "no
/// frame for that stream yet" and the node is skipped this tick.
///
/// Note the access model: this is a **pull-latest** (register) read, not the
/// **push/iterate** of [`FrameSource::next_frame`](crate::FrameSource), which
/// yields every frame in order.  The composable block that bridges them — a
/// grab loop that pulls from `FrameSource`(s) and keeps a newest-frame-per-
/// stream slot — is the `IFrameSlot` (`ArcSwap`) pattern from coffe-infer, and
/// is the remaining piece a real launch path must supply.
pub trait FrameProvider {
    /// The most recent frame decoded for `stream_id`, if any.
    fn latest_frame(&self, stream_id: &str) -> Option<Frame>;
}

/// A [`FrameProvider`] backed by a newest-frame-per-stream slot — the grab→slot
/// bridge between a push/iterate [`FrameSource`] and the runner's pull-latest
/// read.
///
/// The grab loop calls [`set_frame`](Self::set_frame) as frames decode; the
/// runner calls [`latest_frame`](FrameProvider::latest_frame) each tick.
/// Latest-wins: a new frame overwrites the slot, so the runner always sees the
/// freshest sample and the grab never blocks on the consumer.  This is the
/// `IFrameSlot` (`ArcSwap`) pattern from coffe-infer; a `Mutex` is used here for
/// simplicity (writes are per-frame, reads per-tick — uncontended) and can be
/// swapped for a lock-free cell if profiling ever shows it matters.
#[derive(Default)]
pub struct SlotFrameProvider {
    slots: Mutex<HashMap<String, Frame>>,
}

impl SlotFrameProvider {
    /// An empty provider (no streams yet).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Store the newest frame for `stream_id` (called by the grab loop).
    pub fn set_frame(&self, stream_id: &str, frame: Frame) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.insert(stream_id.to_owned(), frame);
    }

    /// How many streams currently hold at least one frame.
    #[must_use]
    pub fn stream_count(&self) -> usize {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl FrameProvider for SlotFrameProvider {
    fn latest_frame(&self, stream_id: &str) -> Option<Frame> {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(stream_id)
            .cloned()
    }
}

/// Share one provider between the grab thread and the runner: the grab thread
/// holds an `Arc<SlotFrameProvider>` and calls `set_frame`; the service holds a
/// clone as its [`FrameProvider`].  (`SlotFrameProvider` is `Sync`, so the
/// `Arc` is `Send + Sync`.)
impl<T: FrameProvider> FrameProvider for std::sync::Arc<T> {
    fn latest_frame(&self, stream_id: &str) -> Option<Frame> {
        (**self).latest_frame(stream_id)
    }
}

/// Pump every frame from `source` into `provider`'s slot for `stream_id`,
/// returning when the source is exhausted or `should_stop` is true.
///
/// Runs on the grab thread (decode is I/O-bound).  Latest-wins means a fast
/// source — e.g. a recorded clip read at full speed for replay — simply leaves
/// the newest frame in the slot for the runner to pull; pacing, if wanted, is
/// the caller's policy.
pub fn pump_source(
    source: &mut dyn FrameSource,
    stream_id: &str,
    provider: &SlotFrameProvider,
    should_stop: impl Fn() -> bool,
) -> Result<(), ManaError> {
    while !should_stop() {
        match source.next_frame()? {
            Some(frame) => provider.set_frame(stream_id, frame),
            None => break,
        }
    }
    Ok(())
}

/// Runs inference on a single frame — the `Pipeline` seam.
///
/// [`Pipeline::predict_frame`](crate::Pipeline::predict_frame) has exactly this
/// shape, so a `Pipeline` wires in through the blanket closure impl below;
/// tests pass a fake closure.
pub trait InferHandler {
    /// Infer on `image`; `path`/`source_id` are passed through for logging.
    fn infer(
        &mut self,
        image: &DynamicImage,
        path: &str,
        source_id: Option<&str>,
    ) -> Result<Results, ManaError>;
}

impl<F> InferHandler for F
where
    F: FnMut(&DynamicImage, &str, Option<&str>) -> Result<Results, ManaError>,
{
    fn infer(
        &mut self,
        image: &DynamicImage,
        path: &str,
        source_id: Option<&str>,
    ) -> Result<Results, ManaError> {
        self(image, path, source_id)
    }
}

/// Adapts a config-built [`Pipeline`] into an [`InferHandler`] via
/// `predict_frame`.  A concrete wrapper (rather than a closure) so a launch
/// path can pass a `Pipeline` straight in without naming the `image`/`Results`
/// types or wrestling closure inference.
pub struct PipelineHandler<B: InferBackend, P: Postprocessor>(pub Pipeline<B, P>);

impl<B: InferBackend, P: Postprocessor> InferHandler for PipelineHandler<B, P> {
    fn infer(
        &mut self,
        image: &DynamicImage,
        path: &str,
        source_id: Option<&str>,
    ) -> Result<Results, ManaError> {
        self.0.predict_frame(image, path, source_id)
    }
}

/// Where detection results go — the transport seam.  [`BusResultSink`]
/// publishes to the per-`(stream, model)` perception slot; tests record in
/// memory.  Fire-and-forget (latest-wins): a transport hiccup is logged, not
/// propagated, so one bad publish never stalls the schedule.
pub trait ResultSink {
    /// Publish `msg` into the slot for `(stream_id, model_id)`.
    fn publish_detection(&mut self, stream_id: &str, model_id: &str, msg: DetectionMsg);
}

/// One active perception node plus its cadence bookkeeping.
struct NodeState {
    node: PerceptionNode,
    last_run: Option<Instant>,
    last_frame_index: Option<u32>,
}

/// Identity of a perception node for reconcile + cadence carry-over:
/// `(stream, model, roi)`.  Two specs that name the same triple refer to the
/// same standing perception, so its schedule survives a reconfigure.
///
/// The raw fixed-size bytes are the key — zero allocation, and an exact
/// identity (a `Debug` string would not be a stable contract).
type NodeKey = (
    [u8; PERCEPTION_STREAM_ID_LEN],
    [u8; PERCEPTION_MODEL_ID_LEN],
    Option<[u32; 4]>,
);

fn node_key(node: &PerceptionNode) -> NodeKey {
    (node.stream_id, node.model_id, node.roi())
}

/// Reconciles a desired [`PerceptionSpecMsg`] into a running schedule and ticks
/// it against the clock.  Generic over the three seams so the core carries no
/// transport.
pub struct PerceptionRunner<F, H, S> {
    active: Vec<NodeState>,
    epoch: Option<u64>,
    frames: F,
    handler: H,
    sink: S,
}

impl<F: FrameProvider, H: InferHandler, S: ResultSink> PerceptionRunner<F, H, S> {
    /// Build a runner over the grab, inference, and sink seams.  Starts with an
    /// empty active set until the first [`apply_spec`](Self::apply_spec).
    pub fn new(frames: F, handler: H, sink: S) -> Self {
        Self {
            active: Vec::new(),
            epoch: None,
            frames,
            handler,
            sink,
        }
    }

    /// Reconcile to a new desired spec.  **Latest-wins by epoch**: a spec whose
    /// `epoch` is not newer than the applied one is ignored (returns `false`).
    /// Nodes that persist across the change (same [`node_key`]) keep their
    /// cadence state, so a reconfigure does not reset their schedule; new nodes
    /// start fresh and dropped nodes are removed.
    pub fn apply_spec(&mut self, spec: &PerceptionSpecMsg) -> bool {
        if let Some(current) = self.epoch {
            if spec.epoch <= current {
                return false;
            }
        }
        let mut previous: HashMap<NodeKey, (Option<Instant>, Option<u32>)> = self
            .active
            .drain(..)
            .map(|state| (node_key(&state.node), (state.last_run, state.last_frame_index)))
            .collect();
        self.active = spec
            .nodes()
            .iter()
            .filter_map(|node| {
                // Validate the cadence at the boundary (this is the ACL ingest
                // point).  An unknown cadence tag is a node we cannot schedule —
                // drop it *loudly* here rather than have it silently never run.
                if node.cadence().is_none() {
                    tracing::warn!(
                        stream = node.stream_id_str(),
                        model = node.model_id_str(),
                        cadence_kind = node.cadence_kind,
                        "unknown cadence kind; node not scheduled"
                    );
                    return None;
                }
                let (last_run, last_frame_index) =
                    previous.remove(&node_key(node)).unwrap_or((None, None));
                Some(NodeState {
                    node: *node,
                    last_run,
                    last_frame_index,
                })
            })
            .collect();
        // Run order is by priority (0 = highest) so that, when STEP 1 adds a
        // per-tick latency budget, the most important perceptions are already
        // first.  Stable sort keeps spec order within a priority.  Done once
        // here, not per tick.
        self.active.sort_by_key(|state| state.node.priority);
        self.epoch = Some(spec.epoch);
        true
    }

    /// Run every active node whose cadence is due at `now`, returning how many
    /// produced a result.  Never blocks: a node whose stream has no frame is
    /// skipped (and not counted as attempted).
    ///
    /// Once a node is **due and has a frame**, its schedule is advanced whether
    /// or not inference succeeds — so a persistently failing model is retried
    /// at its cadence, not hammered every tick.  A failed inference simply
    /// leaves the slot unchanged; the brain then reads no fresh result and does
    /// not act (fail-safe).
    ///
    /// *Limitation (v1):* results are published as [`DetectionMsg`].  A node
    /// whose model is a pose/segment task is not yet handled here — that needs
    /// the sink to dispatch by task; until then point this runner at detection
    /// models only.
    pub fn tick(&mut self, now: Instant) -> usize {
        let mut produced = 0;
        for i in 0..self.active.len() {
            let stream = self.active[i].node.stream_id_str().to_owned();
            let Some(frame) = self.frames.latest_frame(&stream) else {
                continue;
            };
            if !is_due(&self.active[i], now, frame.meta.index) {
                continue;
            }
            // Due + frame present = an attempt.  Advance the schedule up front
            // so a failure does not re-trigger every tick.
            self.active[i].last_run = Some(now);
            self.active[i].last_frame_index = Some(frame.meta.index);

            let model = self.active[i].node.model_id_str().to_owned();
            match self
                .handler
                .infer(frame.image.as_ref(), &frame.meta.path, Some(&stream))
            {
                Ok(results) => {
                    let msg = results_to_detection_msg(&results, frame.meta.index);
                    self.sink.publish_detection(&stream, &model, msg);
                    produced += 1;
                }
                Err(error) => {
                    tracing::warn!(%stream, %model, %error, "inference failed; slot left unchanged");
                }
            }
        }
        produced
    }

    /// Number of active perception nodes after the last applied spec.
    pub fn active_len(&self) -> usize {
        self.active.len()
    }
}

/// Cadence verdict for one node, evaluated against the clock and the stream's
/// frame index.  Active nodes always have a valid cadence (validated in
/// [`PerceptionRunner::apply_spec`]); an unexpected `None` here is treated as
/// not-due rather than silently running.
fn is_due(state: &NodeState, now: Instant, frame_index: u32) -> bool {
    match state.node.cadence() {
        Some(Cadence::OnFrameChange) => state.last_frame_index != Some(frame_index),
        Some(Cadence::Periodic(interval)) | Some(Cadence::Cron(interval)) => state
            .last_run
            .is_none_or(|last| now.saturating_duration_since(last) >= interval),
        Some(Cadence::Once) => state.last_run.is_none(),
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Bus wiring — the only part that touches iceoryx2.
// ---------------------------------------------------------------------------

use std::collections::hash_map::Entry;

use mana_bus::{ManaBusError, Node, Publisher, Subscriber, Topic};

/// A [`ResultSink`] that publishes detections to the per-`(stream, model)`
/// perception slot on the bus, caching one publisher per slot.
pub struct BusResultSink {
    node_id: String,
    node: Node,
    slots: HashMap<String, Publisher<DetectionMsg>>,
}

impl BusResultSink {
    /// Create a sink that publishes under `node_id`'s perception slots.
    pub fn new(node_id: impl Into<String>) -> Result<Self, ManaBusError> {
        Ok(Self {
            node_id: node_id.into(),
            node: Node::current()?,
            slots: HashMap::new(),
        })
    }
}

impl ResultSink for BusResultSink {
    fn publish_detection(&mut self, stream_id: &str, model_id: &str, msg: DetectionMsg) {
        let slot = Topic::perception_slot(&self.node_id, stream_id, model_id);
        let publisher = match self.slots.entry(slot.name().to_owned()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => match self.node.publisher(&slot) {
                Ok(publisher) => entry.insert(publisher),
                Err(error) => {
                    tracing::error!(%error, slot = slot.name(), "cannot create slot publisher");
                    return;
                }
            },
        };
        if let Err(error) = publisher.send(msg) {
            tracing::warn!(%error, slot = slot.name(), "failed to publish detection to slot");
        }
    }
}

/// Subscribe to the control-plane spec topic for `node_id`.  The fabric drains
/// this and feeds the newest spec to [`PerceptionRunner::apply_spec`].
pub fn spec_subscriber(node_id: &str) -> Result<Subscriber<PerceptionSpecMsg>, ManaBusError> {
    Node::current()?.subscriber(&Topic::perception_spec(node_id))
}

/// **One** bus-driven composition of the building blocks — not the main.
///
/// mana-vision is assembled kernel-style from components; this is one way to
/// run it (others: a single image/video through the CLI, headless `serve` over
/// [`Runner::run_streaming`](crate::Runner::run_streaming), …).  It bundles a
/// [`PerceptionRunner`] with the control-plane spec [`Subscriber`] and a
/// [`BusResultSink`], exposing a single non-blocking driver step
/// ([`poll_once`](Self::poll_once)) that a launch path loops over.
///
/// The **loop and its pacing stay with the caller** (policy), exactly as a
/// `Runner` owns its streaming loop.  The real grab and the real `Pipeline`
/// plug in through the runner's [`FrameProvider`] / [`InferHandler`] seams — so
/// this composition prescribes neither, and a test can drive it with fakes.
pub struct PerceptionService<F, H> {
    runner: PerceptionRunner<F, H, BusResultSink>,
    specs: Subscriber<PerceptionSpecMsg>,
}

impl<F: FrameProvider, H: InferHandler> PerceptionService<F, H> {
    /// Build the service for `node_id`: subscribe to its spec topic and publish
    /// results to its perception slots.  `frames`/`handler` are the grab and
    /// inference seams the launch path supplies.
    pub fn new(node_id: &str, frames: F, handler: H) -> Result<Self, ManaBusError> {
        Ok(Self {
            runner: PerceptionRunner::new(frames, handler, BusResultSink::new(node_id)?),
            specs: spec_subscriber(node_id)?,
        })
    }

    /// One driver step (a PLC-style scan): reconcile to any newly-published
    /// spec, then run the perceptions due at `now`.  Returns how many produced
    /// a result.  Non-blocking — the caller owns the loop and decides the
    /// pacing.
    ///
    /// Every queued spec is applied in arrival order; [`apply_spec`]'s epoch
    /// guard makes the highest epoch win regardless of order, so a reorder or a
    /// burst can never apply a stale spec.  A transient error draining the spec
    /// topic is logged and the step proceeds on the last-known-good spec
    /// (hold-last-setpoint) — a control-plane hiccup never stalls the data
    /// plane.
    ///
    /// [`apply_spec`]: PerceptionRunner::apply_spec
    pub fn poll_once(&mut self, now: Instant) -> usize {
        loop {
            match self.specs.try_receive() {
                Ok(Some(sample)) => {
                    self.runner.apply_spec(&sample);
                }
                Ok(None) => break,
                Err(error) => {
                    tracing::warn!(%error, "draining perception spec topic failed; holding last spec");
                    break;
                }
            }
        }
        self.runner.tick(now)
    }

    /// The underlying runner (e.g. for `active_len` in metrics or tests).
    pub fn runner(&self) -> &PerceptionRunner<F, H, BusResultSink> {
        &self.runner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::FrameMeta;
    use mana_bus::payload::PerceptionNode;
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::time::Duration;

    /// Frame provider with a single, test-controllable frame index shared by
    /// all streams.  Bumping it simulates a new frame arriving.
    struct StubFrames {
        index: Rc<Cell<u32>>,
    }

    impl FrameProvider for StubFrames {
        fn latest_frame(&self, stream_id: &str) -> Option<Frame> {
            Some(Frame {
                image: Arc::new(DynamicImage::new_rgb8(8, 8)),
                meta: FrameMeta {
                    path: format!("stub://{stream_id}"),
                    index: self.index.get(),
                    total_frames: None,
                    fps: None,
                    source_id: None,
                    captured_at: None,
                },
            })
        }
    }

    /// Records every published detection as `(model, frame_index)`.
    #[derive(Clone, Default)]
    struct RecordingSink {
        published: Rc<std::cell::RefCell<Vec<(String, u32)>>>,
    }

    impl ResultSink for RecordingSink {
        fn publish_detection(&mut self, _stream_id: &str, model_id: &str, msg: DetectionMsg) {
            self.published
                .borrow_mut()
                .push((model_id.to_owned(), msg.frame_index));
        }
    }

    fn handler(
        image: &DynamicImage,
        path: &str,
        _sid: Option<&str>,
    ) -> Result<Results, ManaError> {
        use image::GenericImageView;
        let (w, h) = image.dimensions();
        Ok(Results::new(
            mana_core::Dims::new(h, w),
            path.to_owned(),
            Arc::from(Vec::<String>::new()),
        ))
    }

    fn node(stream: &str, model: &str, cad: Cadence) -> PerceptionNode {
        PerceptionNode::new(stream, model, None, 0, cad)
    }

    fn frame_at(index: u32) -> Frame {
        Frame {
            image: Arc::new(DynamicImage::new_rgb8(2, 2)),
            meta: FrameMeta {
                path: "test".into(),
                index,
                total_frames: None,
                fps: None,
                source_id: None,
                captured_at: None,
            },
        }
    }

    /// A FrameSource yielding `remaining` frames with incrementing index.
    struct CountingSource {
        remaining: u32,
        next_index: u32,
    }

    impl FrameSource for CountingSource {
        fn next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.remaining -= 1;
            let index = self.next_index;
            self.next_index += 1;
            Ok(Some(frame_at(index)))
        }
    }

    #[test]
    fn slot_returns_latest_and_none_for_unknown_stream() {
        let provider = SlotFrameProvider::new();
        assert!(provider.latest_frame("main").is_none());
        provider.set_frame("main", frame_at(3));
        assert_eq!(provider.latest_frame("main").unwrap().meta.index, 3);
        // Latest-wins: a newer frame overwrites the slot.
        provider.set_frame("main", frame_at(7));
        assert_eq!(provider.latest_frame("main").unwrap().meta.index, 7);
        assert!(provider.latest_frame("other").is_none());
    }

    #[test]
    fn pump_drains_source_leaving_newest_frame() {
        let provider = SlotFrameProvider::new();
        let mut source = CountingSource {
            remaining: 5,
            next_index: 0,
        };
        pump_source(&mut source, "cam", &provider, || false).expect("pump");
        // Frames 0..5 were pumped; the slot holds the last (4).
        assert_eq!(provider.latest_frame("cam").unwrap().meta.index, 4);
        assert_eq!(provider.stream_count(), 1);
    }

    #[test]
    fn pump_respects_should_stop() {
        let provider = SlotFrameProvider::new();
        let mut source = CountingSource {
            remaining: 1000,
            next_index: 0,
        };
        // Stop as soon as the slot has a frame: only frame 0 is pumped, not all
        // 1000 — proving should_stop is honoured at the loop top.
        pump_source(&mut source, "cam", &provider, || {
            provider.latest_frame("cam").is_some()
        })
        .expect("pump");
        assert_eq!(provider.latest_frame("cam").unwrap().meta.index, 0);
    }

    #[test]
    fn cadence_schedules_and_reconfigure_preserves_cooldown() {
        let index = Rc::new(Cell::new(10));
        let sink = RecordingSink::default();
        let recorded = sink.published.clone();
        let mut runner = PerceptionRunner::new(
            StubFrames {
                index: index.clone(),
            },
            handler,
            sink,
        );

        // Desired set: A periodic 100ms, B once, C on-frame-change.
        let spec = PerceptionSpecMsg::new(
            1,
            &[
                node("a", "person", Cadence::Periodic(Duration::from_millis(100))),
                node("b", "fall", Cadence::Once),
                node("c", "pose", Cadence::OnFrameChange),
            ],
        );
        assert!(runner.apply_spec(&spec));
        assert_eq!(runner.active_len(), 3);

        let base = Instant::now();

        // t0: all three are due (never run / new frame).
        assert_eq!(runner.tick(base), 3);

        // +10ms, same frame: periodic not elapsed, once done, frame unchanged.
        assert_eq!(runner.tick(base + Duration::from_millis(10)), 0);

        // New frame at +10ms: only on-frame-change fires.
        index.set(11);
        assert_eq!(runner.tick(base + Duration::from_millis(10)), 1);

        // +150ms, same (new) frame: periodic elapsed → person; on-change already
        // ran for frame 11; once done.
        assert_eq!(runner.tick(base + Duration::from_millis(150)), 1);

        // Reconfigure to the same nodes (newer epoch) must preserve cooldowns,
        // so an immediate tick at the same instant runs nothing.
        let spec2 = PerceptionSpecMsg::new(
            2,
            &[
                node("a", "person", Cadence::Periodic(Duration::from_millis(100))),
                node("b", "fall", Cadence::Once),
                node("c", "pose", Cadence::OnFrameChange),
            ],
        );
        assert!(runner.apply_spec(&spec2));
        assert_eq!(runner.tick(base + Duration::from_millis(150)), 0);

        // A stale/equal epoch is ignored.
        assert!(!runner.apply_spec(&spec));

        // Every published detection carried the frame index it ran on.
        let published = recorded.borrow();
        assert!(published.iter().any(|(m, idx)| m == "person" && *idx == 10));
        assert!(published.iter().any(|(m, idx)| m == "pose" && *idx == 11));
        assert!(published.iter().any(|(m, idx)| m == "fall" && *idx == 10));
    }

    #[test]
    fn priority_orders_the_run() {
        let index = Rc::new(Cell::new(0));
        let sink = RecordingSink::default();
        let recorded = sink.published.clone();
        let mut runner = PerceptionRunner::new(StubFrames { index }, handler, sink);

        // Declared low-priority first, high-priority (0) second.
        let mut low = node("a", "low", Cadence::OnFrameChange);
        low.priority = 9;
        let mut high = node("b", "high", Cadence::OnFrameChange);
        high.priority = 0;
        runner.apply_spec(&PerceptionSpecMsg::new(1, &[low, high]));

        assert_eq!(runner.tick(Instant::now()), 2);
        // High priority ran first despite being declared second.
        assert_eq!(recorded.borrow()[0].0, "high");
        assert_eq!(recorded.borrow()[1].0, "low");
    }

    #[test]
    fn failed_inference_advances_schedule_no_hammer() {
        let index = Rc::new(Cell::new(0));
        let sink = RecordingSink::default();
        let recorded = sink.published.clone();
        // Handler that always fails, counting how many times it is invoked so we
        // can tell "did not re-attempt" apart from "attempted and failed again".
        let calls = Rc::new(Cell::new(0u32));
        let calls_h = calls.clone();
        let failing =
            move |_i: &DynamicImage, _p: &str, _s: Option<&str>| -> Result<Results, ManaError> {
                calls_h.set(calls_h.get() + 1);
                Err(ManaError::Inference("boom".into()))
            };
        let mut runner = PerceptionRunner::new(StubFrames { index }, failing, sink);

        // Periodic 100ms node that will keep failing.
        runner.apply_spec(&PerceptionSpecMsg::new(
            1,
            &[node("a", "broken", Cadence::Periodic(Duration::from_millis(100)))],
        ));

        let base = Instant::now();
        // First tick attempts (and fails): produces nothing, one infer call.
        assert_eq!(runner.tick(base), 0);
        assert_eq!(calls.get(), 1);
        // 10ms later: the schedule advanced, so it does NOT re-attempt — the
        // broken model is not hammered every tick.
        assert_eq!(runner.tick(base + Duration::from_millis(10)), 0);
        assert_eq!(calls.get(), 1, "must not re-attempt before the interval");
        // After the interval it is due again — exactly one more attempt.
        assert_eq!(runner.tick(base + Duration::from_millis(120)), 0);
        assert_eq!(calls.get(), 2);
        // Nothing was ever published; the slot stays untouched (fail-safe).
        assert!(recorded.borrow().is_empty());
    }

    /// The full bus-driven composition: a spec published on the control topic
    /// drives `poll_once` to reconcile and run, landing a detection in the
    /// `(stream, model)` slot.  Needs a live iceoryx2 runtime; skips otherwise.
    #[test]
    fn service_applies_published_spec_and_publishes_to_slot() {
        let bus_node = match Node::current() {
            Ok(node) => node,
            Err(error) => {
                eprintln!("skipping: iceoryx2 unavailable in test env: {error}");
                return;
            }
        };
        let node_id = format!("perc_svc_test_{}", std::process::id());
        let spec_pub = bus_node
            .publisher(&Topic::<PerceptionSpecMsg>::perception_spec(&node_id))
            .expect("spec publisher");
        let slot_sub = bus_node
            .subscriber(&Topic::<DetectionMsg>::perception_slot(&node_id, "main", "person"))
            .expect("slot subscriber");

        let index = Rc::new(Cell::new(5));
        let mut service = PerceptionService::new(&node_id, StubFrames { index }, handler)
            .expect("perception service");

        spec_pub
            .send(PerceptionSpecMsg::new(
                1,
                &[node("main", "person", Cadence::OnFrameChange)],
            ))
            .expect("send spec");

        // One driver step drains the spec, reconciles, and runs the due node.
        let produced = service.poll_once(Instant::now());
        assert_eq!(produced, 1);
        assert_eq!(service.runner().active_len(), 1);

        // The detection landed in the slot, stamped with the frame it ran on.
        let deadline = Instant::now() + Duration::from_secs(2);
        let got = loop {
            if let Some(sample) = slot_sub.try_receive().expect("receive") {
                break sample;
            }
            assert!(Instant::now() < deadline, "result never landed in the slot");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(got.frame_index, 5);
    }

    /// The full fabric composition end to end: a `SlotFrameProvider` filled by
    /// the grab (`pump_source`) and shared with the service via `Arc`, a spec
    /// published on the control topic, one `poll_once` reconciling and running,
    /// and the detection landing in the slot stamped with the grabbed frame.
    /// This is the shape a CLI subcommand wires (with a real source + Pipeline);
    /// here the source and model are fakes.  Needs a live iceoryx2 runtime.
    #[test]
    fn fabric_composition_grab_to_slot_to_bus() {
        let bus_node = match Node::current() {
            Ok(node) => node,
            Err(error) => {
                eprintln!("skipping: iceoryx2 unavailable in test env: {error}");
                return;
            }
        };
        let node_id = format!("perc_compose_test_{}", std::process::id());
        let spec_pub = bus_node
            .publisher(&Topic::<PerceptionSpecMsg>::perception_spec(&node_id))
            .expect("spec publisher");
        let slot_sub = bus_node
            .subscriber(&Topic::<DetectionMsg>::perception_slot(&node_id, "main", "person"))
            .expect("slot subscriber");

        // Grab fills the shared slot (synchronous here; a thread in production —
        // the Arc<SlotFrameProvider> is what makes that share sound).
        let provider = Arc::new(SlotFrameProvider::new());
        let mut source = CountingSource {
            remaining: 1,
            next_index: 5,
        };
        pump_source(&mut source, "main", &provider, || false).expect("pump");

        // Service shares the same provider.
        let mut service = PerceptionService::new(&node_id, provider.clone(), handler)
            .expect("perception service");
        spec_pub
            .send(PerceptionSpecMsg::new(
                1,
                &[node("main", "person", Cadence::OnFrameChange)],
            ))
            .expect("send spec");

        assert_eq!(service.poll_once(Instant::now()), 1);

        let deadline = Instant::now() + Duration::from_secs(2);
        let got = loop {
            if let Some(sample) = slot_sub.try_receive().expect("receive") {
                break sample;
            }
            assert!(Instant::now() < deadline, "result never landed in the slot");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(got.frame_index, 5);
    }
}
