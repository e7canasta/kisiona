//! Perception spec — the **control plane** of the seam, brain → fabric.
//!
//! This is *not* a per-frame request and there is no response to it.  It is a
//! **declarative desired-state** message: the brain declares the set of
//! perceptions it needs in its current state, and the fabric (`mana-engine`)
//! **reconciles** its running pipeline to match — level-triggered, like a
//! Kubernetes controller reconciling to a spec, or a PLC tracking a setpoint.
//! The brain emits a new [`PerceptionSpecMsg`] only when its state changes the
//! set (an FSM transition), *not* every tick.
//!
//! The fabric then runs those perceptions continuously and publishes results
//! into per-`(stream, model)` slots (see [`crate::topics::perception_slot_topic`]);
//! the brain reads the freshest slot each scan and never blocks.  Reading a
//! register never waits — that is the literal mechanic of "el rey no se ahoga".
//!
//! # Ubiquitous language note
//!
//! The brain's own vocabulary for one of these is a *guard*
//! (`coffe-infer states/guard.rs`: a `Guard { policy, request }` attached to an
//! FSM node).  That is the brain's *internal* language.  On the wire — the
//! shared, published language — the neutral name is [`PerceptionNode`]; the
//! brain translates `Guard → PerceptionNode` at its boundary (anti-corruption
//! layer), dropping internal bookkeeping (cooldown keys, roi label ids) that
//! the fabric does not need.

use std::time::Duration;

use super::{read_str, truncate_into};

/// Fixed byte length of a model id (e.g. `"person_detect_n_320"`).
pub const PERCEPTION_MODEL_ID_LEN: usize = 48;

/// Fixed byte length of a stream id (e.g. `"main"`, `"cam_north"`).
pub const PERCEPTION_STREAM_ID_LEN: usize = 48;

/// Maximum perception nodes in one spec.  Sized for the active guard set of a
/// single FSM state (a handful in practice); bump with a schema-version change
/// if a state ever needs more.
pub const MAX_PERCEPTION_NODES: usize = 16;

/// Wire encoding of the cadence kind — the flat `u8` tag stored on a node.
/// Use the typed [`Cadence`] for anything beyond the wire; these constants are
/// the on-wire values it maps to.
pub mod cadence {
    /// Run whenever the stream produces a new frame.
    pub const ON_FRAME_CHANGE: u8 = 0;
    /// Run at a fixed period (`interval_ns`).
    pub const PERIODIC: u8 = 1;
    /// Run no more often than a cooldown (`interval_ns`).
    pub const CRON: u8 = 2;
    /// Run exactly once.
    pub const ONCE: u8 = 3;
}

/// How often the fabric should run a perception node — the typed view of the
/// brain's `GuardPolicy` (`coffe-infer states/guard.rs`).  This is the runtime
/// type; on the wire it is stored flat as `(cadence_kind, cadence_ns)` so the
/// node stays `#[repr(C)]`.  Consumers should match on this enum, not on raw
/// `u8` tags — an unknown tag becomes an explicit `None` from
/// [`PerceptionNode::cadence`] instead of a silently-never-runs node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cadence {
    /// Run whenever the stream produces a new frame.
    OnFrameChange,
    /// Run at a fixed period.
    Periodic(Duration),
    /// Run no more often than this cooldown.
    Cron(Duration),
    /// Run exactly once.
    Once,
}

impl Cadence {
    /// The flat wire encoding `(cadence_kind, cadence_ns)`.
    #[must_use]
    pub fn encode(self) -> (u8, u64) {
        match self {
            Cadence::OnFrameChange => (cadence::ON_FRAME_CHANGE, 0),
            Cadence::Periodic(d) => (cadence::PERIODIC, d.as_nanos() as u64),
            Cadence::Cron(d) => (cadence::CRON, d.as_nanos() as u64),
            Cadence::Once => (cadence::ONCE, 0),
        }
    }

    /// Decode a wire `(cadence_kind, cadence_ns)` pair, or `None` if the tag is
    /// not a known [`cadence`] value.
    #[must_use]
    pub fn decode(kind: u8, interval_ns: u64) -> Option<Self> {
        match kind {
            cadence::ON_FRAME_CHANGE => Some(Cadence::OnFrameChange),
            cadence::PERIODIC => Some(Cadence::Periodic(Duration::from_nanos(interval_ns))),
            cadence::CRON => Some(Cadence::Cron(Duration::from_nanos(interval_ns))),
            cadence::ONCE => Some(Cadence::Once),
            _ => None,
        }
    }
}

/// One desired perception: run `model_id` on `stream_id` (optionally cropped to
/// `roi`) at the given cadence.  The fabric keys a result slot by
/// `(stream_id, model_id)`.
///
/// The brain declares **what** (`model_id`), **where** (`stream_id` + `roi`),
/// and **when** (`cadence`).  It deliberately does **not** carry the tensor
/// input size: that is a property of the model, which the fabric owns
/// (`InferBackend::metadata().imgsz`) and `model_id` already implies (e.g.
/// `person_detect_n_320`).  Putting it here would leak a fabric/model detail
/// into the control contract.
///
/// Field order gives the `#[repr(C)]` layout no implicit padding (a
/// [`bytemuck::Pod`] requirement): the `u64` leads at offset 0, the `u32`s
/// follow, then the byte arrays, then the small `u8`s and explicit tail pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerceptionNode {
    /// Cadence interval in ns (period for `PERIODIC`, cooldown for `CRON`; `0`
    /// for `ON_FRAME_CHANGE`/`ONCE`).
    pub cadence_ns: u64,
    /// ROI AABB x (source pixels). Valid only when `has_roi != 0`.
    pub roi_x: u32,
    /// ROI AABB y (source pixels).
    pub roi_y: u32,
    /// ROI AABB width (source pixels).
    pub roi_w: u32,
    /// ROI AABB height (source pixels).
    pub roi_h: u32,
    /// Source stream id, zero-padded UTF-8 (see [`Self::stream_id_str`]).
    pub stream_id: [u8; PERCEPTION_STREAM_ID_LEN],
    /// Model to run, zero-padded UTF-8 (see [`Self::model_id_str`]).
    pub model_id: [u8; PERCEPTION_MODEL_ID_LEN],
    /// `0` = full frame; `1` = crop to the `roi_*` AABB.
    pub has_roi: u8,
    /// Scheduling priority (`0` = highest).
    pub priority: u8,
    /// Cadence kind — one of the [`cadence`] constants.
    pub cadence_kind: u8,
    /// Explicit padding to the struct's 8-byte alignment.
    pub _pad: [u8; 5],
}

impl PerceptionNode {
    /// Build a node.  `roi` is `Some([x, y, w, h])` for a crop or `None` for
    /// the full frame; `cadence` is the typed [`Cadence`].
    #[must_use]
    pub fn new(
        stream_id: &str,
        model_id: &str,
        roi: Option<[u32; 4]>,
        priority: u8,
        cadence: Cadence,
    ) -> Self {
        let (cadence_kind, cadence_ns) = cadence.encode();
        let mut node = Self {
            priority,
            cadence_kind,
            cadence_ns,
            ..Default::default()
        };
        truncate_into(stream_id, &mut node.stream_id);
        truncate_into(model_id, &mut node.model_id);
        if let Some([x, y, w, h]) = roi {
            node.roi_x = x;
            node.roi_y = y;
            node.roi_w = w;
            node.roi_h = h;
            node.has_roi = 1;
        }
        node
    }

    /// Stream id as UTF-8.
    #[must_use]
    pub fn stream_id_str(&self) -> &str {
        read_str(&self.stream_id)
    }

    /// Model id as UTF-8.
    #[must_use]
    pub fn model_id_str(&self) -> &str {
        read_str(&self.model_id)
    }

    /// ROI AABB `[x, y, w, h]`, or `None` for a full-frame node.
    #[must_use]
    pub fn roi(&self) -> Option<[u32; 4]> {
        (self.has_roi != 0).then_some([self.roi_x, self.roi_y, self.roi_w, self.roi_h])
    }

    /// The typed [`Cadence`], or `None` if `cadence_kind` is not a known tag
    /// (e.g. a newer producer used a kind this build does not understand).  The
    /// consumer should treat `None` as a node it cannot schedule and say so —
    /// not silently drop it.
    #[must_use]
    pub fn cadence(&self) -> Option<Cadence> {
        Cadence::decode(self.cadence_kind, self.cadence_ns)
    }
}

impl Default for PerceptionNode {
    fn default() -> Self {
        Self {
            cadence_ns: 0,
            roi_x: 0,
            roi_y: 0,
            roi_w: 0,
            roi_h: 0,
            stream_id: [0; PERCEPTION_STREAM_ID_LEN],
            model_id: [0; PERCEPTION_MODEL_ID_LEN],
            has_roi: 0,
            priority: 0,
            cadence_kind: cadence::ON_FRAME_CHANGE,
            _pad: [0; 5],
        }
    }
}

/// The brain's declared desired perception state — the active DAG of its
/// current FSM state.  The fabric reconciles its pipeline to this; it is not a
/// request and carries no reply.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerceptionSpecMsg {
    /// Wire schema version, must be [`Self::SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Number of valid entries in `nodes` (`0..=MAX_PERCEPTION_NODES`).
    pub node_count: u32,
    /// Monotonic generation of this spec.  Bumped on every change so the fabric
    /// can tell specs apart and a replay can show which spec was active when.
    pub epoch: u64,
    /// The desired perceptions; only the first `node_count` are valid.
    pub nodes: [PerceptionNode; MAX_PERCEPTION_NODES],
}

impl PerceptionSpecMsg {
    /// Current wire protocol version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Build a spec from an ordered set of nodes at generation `epoch`.  Nodes
    /// beyond [`MAX_PERCEPTION_NODES`] are dropped (and reported via the
    /// returned count being clamped) — the caller should keep its set within
    /// capacity.
    #[must_use]
    pub fn new(epoch: u64, nodes: &[PerceptionNode]) -> Self {
        let mut msg = Self {
            schema_version: Self::SCHEMA_VERSION,
            node_count: 0,
            epoch,
            nodes: [PerceptionNode::default(); MAX_PERCEPTION_NODES],
        };
        let n = nodes.len().min(MAX_PERCEPTION_NODES);
        msg.nodes[..n].copy_from_slice(&nodes[..n]);
        msg.node_count = n as u32;
        msg
    }

    /// The valid nodes (`&nodes[..node_count]`).
    #[must_use]
    pub fn nodes(&self) -> &[PerceptionNode] {
        let n = (self.node_count as usize).min(MAX_PERCEPTION_NODES);
        &self.nodes[..n]
    }
}

impl Default for PerceptionSpecMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            node_count: 0,
            epoch: 0,
            nodes: [PerceptionNode::default(); MAX_PERCEPTION_NODES],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_schema_v1_empty() {
        let msg = PerceptionSpecMsg::default();
        assert_eq!(msg.schema_version, 1);
        assert_eq!(msg.node_count, 0);
        assert!(msg.nodes().is_empty());
    }

    #[test]
    fn node_full_frame_on_frame_change() {
        let node = PerceptionNode::new(
            "main",
            "person_detect_n_320",
            None,
            0,
            Cadence::OnFrameChange,
        );
        assert_eq!(node.stream_id_str(), "main");
        assert_eq!(node.model_id_str(), "person_detect_n_320");
        assert!(node.roi().is_none());
        assert_eq!(node.cadence(), Some(Cadence::OnFrameChange));
    }

    #[test]
    fn node_with_roi_and_periodic_cadence() {
        let node = PerceptionNode::new(
            "cam_north",
            "pose_m_640",
            Some([10, 20, 100, 200]),
            1,
            Cadence::Periodic(Duration::from_millis(500)),
        );
        assert_eq!(node.roi(), Some([10, 20, 100, 200]));
        assert_eq!(node.priority, 1);
        assert_eq!(node.cadence(), Some(Cadence::Periodic(Duration::from_millis(500))));
        assert_eq!(node.cadence_ns, 500_000_000);
    }

    #[test]
    fn unknown_cadence_tag_decodes_to_none() {
        // A node from a newer producer with a kind this build does not know must
        // surface as None — an explicit "cannot schedule", never a silent skip.
        let mut node = PerceptionNode::new("s", "m", None, 0, Cadence::Once);
        node.cadence_kind = 200;
        assert_eq!(node.cadence(), None);
    }

    #[test]
    fn spec_keeps_node_order_and_count() {
        let a = PerceptionNode::new("main", "person", None, 0, Cadence::Once);
        let b = PerceptionNode::new(
            "sub",
            "pose",
            None,
            1,
            Cadence::Cron(Duration::from_millis(250)),
        );
        let msg = PerceptionSpecMsg::new(7, &[a, b]);
        assert_eq!(msg.epoch, 7);
        assert_eq!(msg.node_count, 2);
        assert_eq!(msg.nodes()[0].model_id_str(), "person");
        assert_eq!(msg.nodes()[1].model_id_str(), "pose");
    }

    #[test]
    fn over_capacity_is_clamped() {
        let node = PerceptionNode::new("s", "m", None, 0, Cadence::Once);
        let many = vec![node; MAX_PERCEPTION_NODES + 4];
        let msg = PerceptionSpecMsg::new(0, &many);
        assert_eq!(msg.node_count as usize, MAX_PERCEPTION_NODES);
    }

    #[test]
    fn survives_byte_round_trip() {
        // The fabric reads the spec from the bus as opaque bytes, so the
        // routing fields must survive a Pod reinterpret unchanged.
        let node = PerceptionNode::new(
            "main",
            "fall_detect_l_640",
            Some([1, 2, 3, 4]),
            2,
            Cadence::Periodic(Duration::from_nanos(100)),
        );
        let msg = PerceptionSpecMsg::new(99, &[node]);
        let bytes = bytemuck::bytes_of(&msg);
        let restored: PerceptionSpecMsg = bytemuck::pod_read_unaligned(bytes);
        assert_eq!(restored.epoch, 99);
        assert_eq!(restored.node_count, 1);
        assert_eq!(restored.nodes()[0].model_id_str(), "fall_detect_l_640");
        assert_eq!(restored.nodes()[0].roi(), Some([1, 2, 3, 4]));
        assert_eq!(restored.nodes()[0].cadence_ns, 100);
    }
}
