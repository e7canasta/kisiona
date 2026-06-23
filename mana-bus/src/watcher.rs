//! Reusable discovery + subscribe + drain loop for mana-bus consumers.
//!
//! Eliminates the duplicated pattern in `mana-monitor` and `mana-supervisor`:
//!
//! ```text
//! discover services → open subscribers → drain samples → call callbacks
//! ```
//!
//! Internally uses a single-threaded [`WaitSet`] with a drain interval
//! — no OS threads per stream, no `thread::sleep()`.  The thread blocks
//! at the kernel level between ticks.
//!
//! # Design note: why this lives in the transport crate
//!
//! `Watcher` straddles the boundary between *transport* (iceoryx2 SHM)
//! and *application* (callbacks).  It lives in `mana-bus` because every
//! consumer (`mana-monitor`, `mana-supervisor`, `mana-top`) reimplements
//! the same discover→subscribe→drain loop, and the alternative — a
//! separate `mana-bus-sdk` crate — would be a purely mechanical
//! pass-through with zero value-add beyond re-exporting the same types.
//! The DDD boundary is preserved by the fact that callbacks are generic
//! closures, never domain types — the consumer owns the translation.
//!
//! # Example
//!
//! ```no_run
//! use mana_bus::Watcher;
//!
//! let mut watcher = Watcher::new().unwrap()
//!     .on_detection(|node_id, det| {
//!         println!("{node_id}: {} detections", det.count);
//!     });
//!
//! watcher.run().unwrap(); // blocks until SIGINT/SIGTERM
//! ```

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use iceoryx2::prelude::*;
use iceoryx2::waitset::{WaitSetBuilder, WaitSetRunError, WaitSetRunResult};

use crate::discovery;
use crate::error::ManaBusError;
use crate::node::Node;
use crate::payload::{
    CriticalEventMsg, DetectionMsg, PoseMsg, PulseSnapshotMsg, SegmentMsg, TrackedEntityMsg,
};
use crate::subscriber::Subscriber;
use crate::topic::Topic;

// ── Interner ──────────────────────────────────────────────────────────

type NodeId = Arc<str>;

#[derive(Debug, Default, Clone)]
struct Interner {
    map: HashMap<String, NodeId>,
}

impl Interner {
    fn intern(&mut self, s: &str) -> NodeId {
        if let Some(existing) = self.map.get(s) {
            return existing.clone();
        }
        let arc: NodeId = Arc::from(s);
        self.map.insert(s.to_string(), arc.clone());
        arc
    }
}

// ── SubKind — type-erased subscriber (Fowler: Replace Parallel Inheritance) ─

enum SubKind {
    Detections(Subscriber<DetectionMsg>),
    Pulse(Subscriber<PulseSnapshotMsg>),
    Events(Subscriber<CriticalEventMsg>),
    Poses(Subscriber<PoseMsg>),
    Segments(Subscriber<SegmentMsg>),
    TrackedEntity(Subscriber<TrackedEntityMsg>),
}

// ── Callback boxes ────────────────────────────────────────────────────

type DetectFn = Box<dyn FnMut(&str, &DetectionMsg)>;
type PulseFn = Box<dyn FnMut(&str, &PulseSnapshotMsg)>;
type EventFn = Box<dyn FnMut(&str, &CriticalEventMsg)>;
type PoseFn = Box<dyn FnMut(&str, &PoseMsg)>;
type SegmentFn = Box<dyn FnMut(&str, &SegmentMsg)>;
type TrackedEntityFn = Box<dyn FnMut(&str, &TrackedEntityMsg)>;

// ── Watcher ───────────────────────────────────────────────────────────

/// Manages discovery, subscription, and draining for mana-bus topics.
///
/// Build with [`Watcher::new`] + chained callbacks, then call
/// [`Watcher::run`] (blocking daemon) or [`Watcher::poll`] (TUI loop).
pub struct Watcher {
    node: Node,
    filter: Vec<&'static str>,
    discovery_interval: Duration,
    drain_interval: Duration,

    interner: Interner,

    /// Single subscriber map — one entry per `(node_id, kind)`.
    /// Compound key allows one node to have multiple subscribers
    /// (e.g. both `detections` and `pulse` on `cam_north`).
    subs: BTreeMap<(NodeId, String), SubKind>,

    on_detection: Option<DetectFn>,
    on_pulse: Option<PulseFn>,
    on_event: Option<EventFn>,
    on_pose: Option<PoseFn>,
    on_segment: Option<SegmentFn>,
    on_tracked_entity: Option<TrackedEntityFn>,

    last_discovery: Option<Instant>,

    /// Lazily created in `ensure_waitset()`.
    waitset: Option<WaitSet<ipc::Service>>,

    /// Per-node frame-index gap detection for DetectionMsg.
    frame_tracker: HashMap<NodeId, FrameTrack>,
}

/// Gap detection state for one node's detection stream.
#[derive(Debug, Clone, Copy)]
struct FrameTrack {
    last_idx: u32,
    dropped: u64,
    initialized: bool,
}

impl Watcher {
    /// Create a new watcher with defaults:
    /// - discovery every 1 s
    /// - drain every 100 ms
    pub fn new() -> Result<Self, ManaBusError> {
        let node = Node::current()?;
        Ok(Self {
            node,
            filter: Vec::new(),
            discovery_interval: Duration::from_secs(1),
            drain_interval: Duration::from_millis(100),
            interner: Interner::default(),
            subs: BTreeMap::new(),
            on_detection: None,
            on_pulse: None,
            on_event: None,
            on_pose: None,
            on_segment: None,
            on_tracked_entity: None,
            last_discovery: None,
            waitset: None,
            frame_tracker: HashMap::new(),
        })
    }

    /// Register a callback for detection samples.
    pub fn on_detection<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str, &DetectionMsg) + 'static,
    {
        self.on_detection = Some(Box::new(f));
        self
    }

    /// Register a callback for pulse snapshots.
    pub fn on_pulse<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str, &PulseSnapshotMsg) + 'static,
    {
        self.on_pulse = Some(Box::new(f));
        self
    }

    /// Register a callback for critical events.
    pub fn on_event<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str, &CriticalEventMsg) + 'static,
    {
        self.on_event = Some(Box::new(f));
        self
    }

    /// Register a callback for pose samples.
    pub fn on_pose<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str, &PoseMsg) + 'static,
    {
        self.on_pose = Some(Box::new(f));
        self
    }

    /// Register a callback for segment samples.
    pub fn on_segment<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str, &SegmentMsg) + 'static,
    {
        self.on_segment = Some(Box::new(f));
        self
    }

    /// Register a callback for tracked‑entity samples (carrier signal).
    pub fn on_tracked_entity<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str, &TrackedEntityMsg) + 'static,
    {
        self.on_tracked_entity = Some(Box::new(f));
        self
    }

    /// Limit discovery to these kinds.  Empty = all registered callbacks.
    pub fn filter(mut self, kinds: &[&'static str]) -> Self {
        self.filter = kinds.to_vec();
        self
    }

    /// Override the discovery poll interval.
    pub fn discovery_interval(mut self, d: Duration) -> Self {
        self.discovery_interval = d;
        self
    }

    /// Override the sample drain interval.
    pub fn drain_interval(mut self, d: Duration) -> Self {
        self.drain_interval = d;
        self
    }

    fn ensure_waitset(&mut self) -> Result<(), ManaBusError> {
        if self.waitset.is_some() {
            return Ok(());
        }
        let ws = WaitSetBuilder::new()
            .create::<ipc::Service>()
            .map_err(|_| ManaBusError::NodeCreate("WaitSet internal error".into()))?;
        self.waitset = Some(ws);
        Ok(())
    }

    /// Block the calling thread until SIGINT or SIGTERM.
    pub fn run(&mut self) -> Result<(), ManaBusError> {
        self.ensure_waitset()?;
        self.reconcile_discovery();

        loop {
            let result = {
                let ws = self.waitset.as_ref().unwrap();
                let _guard = ws
                    .attach_interval(self.drain_interval)
                    .map_err(|e| ManaBusError::NodeCreate(format!("WaitSet interval: {e:?}")))?;
                ws.wait_and_process_once(|_| CallbackProgression::Continue)
            };
            self.tick();
            match result {
                Ok(WaitSetRunResult::TerminationRequest | WaitSetRunResult::Interrupt) => break,
                Ok(WaitSetRunResult::StopRequest) => break,
                Ok(WaitSetRunResult::AllEventsHandled) => {}
                Err(WaitSetRunError::NoAttachments) => break,
                Err(e) => {
                    return Err(ManaBusError::Receive(format!(
                        "WaitSet run error: {e}"
                    )));
                }
            }
        }

        Ok(())
    }

    /// Poll once — for TUI use.  Blocks at most `timeout`.
    /// Returns `false` on termination signal.
    pub fn poll(&mut self, timeout: Duration) -> Result<bool, ManaBusError> {
        self.ensure_waitset()?;

        let result = {
            let ws = self.waitset.as_ref().unwrap();
            let _guard = ws
                .attach_interval(self.drain_interval)
                .map_err(|e| ManaBusError::NodeCreate(format!("WaitSet interval: {e:?}")))?;
            ws.wait_and_process_once_with_timeout(
                |_| CallbackProgression::Continue,
                timeout,
            )
        };
        self.tick();
        match result {
            Ok(WaitSetRunResult::TerminationRequest | WaitSetRunResult::Interrupt) => Ok(false),
            Ok(WaitSetRunResult::StopRequest) => Ok(false),
            Ok(WaitSetRunResult::AllEventsHandled) => Ok(true),
            Err(WaitSetRunError::NoAttachments) => Ok(true),
            Err(e) => Err(ManaBusError::Receive(format!(
                "WaitSet run error: {e}"
            ))),
        }
    }

    // ── tick ──────────────────────────────────────────────────────

    fn tick(&mut self) {
        let now = Instant::now();
        if self
            .last_discovery
            .map_or(true, |t| now.duration_since(t) >= self.discovery_interval)
        {
            self.reconcile_discovery();
            self.last_discovery = Some(now);
        }

        self.drain_all();
    }

    // ── discovery ─────────────────────────────────────────────────

    fn reconcile_discovery(&mut self) {
        let filter: Vec<&str> = self.resolve_filter();
        let services = match discovery::list_mana_services(&filter) {
            Ok(s) => s,
            Err(_) => return,
        };

        // Index active services by (node_id, kind).  Compound key
        // allows one node to have multiple kind subscribers (e.g.
        // `cam_north` with both `detections` and `pulse`).
        let mut active: BTreeMap<(NodeId, String), ()> = BTreeMap::new();
        for svc in &services {
            let node_id = self.interner.intern(&svc.node_id);
            active.insert((node_id, svc.kind.clone()), ());
        }

        // Remove stale subscribers
        self.subs.retain(|key, _| active.contains_key(key));

        // Add new subscribers
        for ((node_id, kind_str), _) in &active {
            let key = (node_id.clone(), kind_str.clone());
            if self.subs.contains_key(&key) {
                continue;
            }
            if let Some(sub) = self.open_sub(kind_str, node_id) {
                self.subs.insert(key, sub);
            }
        }
    }

    fn open_sub(&self, kind_str: &str, node_id: &str) -> Option<SubKind> {
        let result = match kind_str {
            "detections" if self.on_detection.is_some() => self
                .node
                .subscriber(&Topic::detections(node_id))
                .map(SubKind::Detections),
            "pulse" if self.on_pulse.is_some() => self
                .node
                .subscriber(&Topic::pulse(node_id))
                .map(SubKind::Pulse),
            "events" if self.on_event.is_some() => self
                .node
                .subscriber(&Topic::events(node_id))
                .map(SubKind::Events),
            "poses" if self.on_pose.is_some() => self
                .node
                .subscriber(&Topic::poses(node_id))
                .map(SubKind::Poses),
            "segments" if self.on_segment.is_some() => self
                .node
                .subscriber(&Topic::segments(node_id))
                .map(SubKind::Segments),
            "entities" if self.on_tracked_entity.is_some() => self
                .node
                .subscriber(&Topic::from_name(format!("mana/entities/{node_id}")))
                .map(SubKind::TrackedEntity),
            _ => return None,
        };

        match result {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    kind = kind_str,
                    node = %node_id,
                    "watcher: failed to open subscriber",
                );
                None
            }
        }
    }

    // ── drain ─────────────────────────────────────────────────────

    fn drain_all(&mut self) {
        for ((node_id, _kind), sub) in &self.subs {
            match sub {
                SubKind::Detections(s) => {
                    if let Some(ref mut cb) = self.on_detection {
                        let mut local_tracker = std::mem::take(&mut self.frame_tracker);
                        let _ = s.drain(256, |sample| {
                            let track = local_tracker
                                .entry(node_id.clone())
                                .or_insert(FrameTrack {
                                    last_idx: 0,
                                    dropped: 0,
                                    initialized: false,
                                });
                            if track.initialized {
                                let gap = sample
                                    .frame_index
                                    .wrapping_sub(track.last_idx)
                                    .saturating_sub(1) as u64;
                                track.dropped += gap;
                            } else {
                                track.initialized = true;
                            }
                            track.last_idx = sample.frame_index;
                            cb(node_id, sample);
                            CallbackProgression::Continue
                        });
                        self.frame_tracker = local_tracker;
                    }
                }
                SubKind::Pulse(s) => {
                    if let Some(ref mut cb) = self.on_pulse {
                        let _ = s.drain(64, |sample| {
                            cb(node_id, sample);
                            CallbackProgression::Continue
                        });
                    }
                }
                SubKind::Events(s) => {
                    if let Some(ref mut cb) = self.on_event {
                        let _ = s.drain(64, |sample| {
                            cb(node_id, sample);
                            CallbackProgression::Continue
                        });
                    }
                }
                SubKind::Poses(s) => {
                    if let Some(ref mut cb) = self.on_pose {
                        let _ = s.drain(64, |sample| {
                            cb(node_id, sample);
                            CallbackProgression::Continue
                        });
                    }
                }
                SubKind::Segments(s) => {
                    if let Some(ref mut cb) = self.on_segment {
                        let _ = s.drain(64, |sample| {
                            cb(node_id, sample);
                            CallbackProgression::Continue
                        });
                    }
                }
                SubKind::TrackedEntity(s) => {
                    if let Some(ref mut cb) = self.on_tracked_entity {
                        let _ = s.drain(64, |sample| {
                            cb(node_id, sample);
                            CallbackProgression::Continue
                        });
                    }
                }
            }
        }
    }

    /// Total frames dropped due to `frame_index` gaps in `DetectionMsg`
    /// for a given node.  Returns `None` if the node has never been
    /// observed.
    pub fn dropped_frames(&self, node_id: &str) -> Option<u64> {
        // FrameTrack is keyed by Arc<str>; do a linear scan.
        self.frame_tracker
            .iter()
            .find(|(k, _)| k.as_ref() == node_id)
            .map(|(_, t)| t.dropped)
    }

    fn resolve_filter(&self) -> Vec<&str> {
        if !self.filter.is_empty() {
            return self.filter.clone();
        }
        let mut kinds = Vec::new();
        if self.on_detection.is_some() {
            kinds.push("detections");
        }
        if self.on_pulse.is_some() {
            kinds.push("pulse");
        }
        if self.on_event.is_some() {
            kinds.push("events");
        }
        if self.on_pose.is_some() {
            kinds.push("poses");
        }
        if self.on_segment.is_some() {
            kinds.push("segments");
        }
        if self.on_tracked_entity.is_some() {
            kinds.push("entities");
        }
        kinds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::time::Duration;

    #[test]
    fn detection_callback_fires_on_published_sample() {
        let node = Node::current().expect("iceoryx2 node");
        let topic: Topic<DetectionMsg> = Topic::detections("watcher_test");
        let publisher = node.publisher(&topic).expect("publisher");

        let seen = Rc::new(RefCell::new(Vec::new()));
        let seen2 = seen.clone();

        let mut watcher = Watcher::new()
            .expect("watcher")
            .on_detection(move |node_id, det| {
                seen2.borrow_mut().push((node_id.to_string(), det.count));
            })
            .drain_interval(Duration::from_millis(10));

        // Let discovery find the publisher's service
        for _ in 0..20 {
            watcher.poll(Duration::from_millis(10)).unwrap();
        }

        // Publish AFTER subscriber is open
        let mut msg = DetectionMsg::default();
        msg.count = 3;
        msg.detections[0].class_id = 42;
        msg.detections[0].confidence = 0.95;
        publisher.send(msg).expect("send");

        // Drain the sample
        for _ in 0..10 {
            watcher.poll(Duration::from_millis(10)).unwrap();
        }

        let received = seen.borrow();
        let ours: Vec<_> = received
            .iter()
            .filter(|(n, _)| n == "watcher_test")
            .collect();
        assert!(!ours.is_empty(), "detection callback was never called — received {} total events", received.len());
        assert_eq!(ours[0].1, 3, "wrong detection count");
    }

    #[test]
    fn pulse_callback_fires_on_published_snapshot() {
        let node = Node::current().expect("iceoryx2 node");
        let topic: Topic<PulseSnapshotMsg> = Topic::pulse("watcher_pulse_test");
        let publisher = node.publisher(&topic).expect("publisher");

        let seen = Rc::new(RefCell::new(false));
        let seen2 = seen.clone();

        let mut watcher = Watcher::new()
            .expect("watcher")
            .on_pulse(move |node_id, _pulse| {
                if node_id == "watcher_pulse_test" {
                    *seen2.borrow_mut() = true;
                }
            })
            .drain_interval(Duration::from_millis(10));

        for _ in 0..20 {
            watcher.poll(Duration::from_millis(10)).unwrap();
        }

        publisher.send(PulseSnapshotMsg::default()).expect("send");

        for _ in 0..10 {
            watcher.poll(Duration::from_millis(10)).unwrap();
        }

        assert!(*seen.borrow(), "pulse callback was never called");
    }

    #[test]
    fn multiple_kinds_on_same_node_work() {
        let node = Node::current().expect("iceoryx2 node");
        let det_topic: Topic<DetectionMsg> = Topic::detections("multi_test");
        let pulse_topic: Topic<PulseSnapshotMsg> = Topic::pulse("multi_test");
        let det_pub = node.publisher(&det_topic).expect("det publisher");
        let pulse_pub = node.publisher(&pulse_topic).expect("pulse publisher");

        let det_seen = Rc::new(RefCell::new(false));
        let pulse_seen = Rc::new(RefCell::new(false));
        let det_seen2 = det_seen.clone();
        let pulse_seen2 = pulse_seen.clone();

        let mut watcher = Watcher::new()
            .expect("watcher")
            .on_detection(move |node_id, _det| {
                if node_id == "multi_test" {
                    *det_seen2.borrow_mut() = true;
                }
            })
            .on_pulse(move |node_id, _pulse| {
                if node_id == "multi_test" {
                    *pulse_seen2.borrow_mut() = true;
                }
            })
            .drain_interval(Duration::from_millis(10));

        for _ in 0..20 {
            watcher.poll(Duration::from_millis(10)).unwrap();
        }

        // Publish both
        det_pub.send(DetectionMsg::default()).expect("send");
        pulse_pub.send(PulseSnapshotMsg::default()).expect("send");

        for _ in 0..10 {
            watcher.poll(Duration::from_millis(10)).unwrap();
        }

        assert!(*det_seen.borrow(), "detection callback was never called on multi-kind node");
        assert!(*pulse_seen.borrow(), "pulse callback was never called on multi-kind node");
    }
}
