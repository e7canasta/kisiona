//! Typed topic handles with the `mana/<kind>/<node_id>` naming convention.
//!
//! Detection topics also support a source suffix for multi-source producers:
//! `mana/detections/<node_id>/<source_id>`.

use core::marker::PhantomData;

/// The role a topic plays in the system.
///
/// Each variant maps to a path segment in the canonical service name.
/// See the crate docs for the full taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Rolling-window metrics + events (`mana-pulse`).
    Pulse,
    /// Critical system events.
    Events,
    /// Post-NMS inference detections.
    Detections,
    /// Pose detections with COCO keypoints.
    Poses,
    /// Segmentation polygons.
    Segments,
    /// Raw decode frames (HEAVY, opt-in).
    Frames,
    /// Centred crop / ROI.
    Crops,
    /// Control commands toward a node.
    Control,
    /// Custom user-defined kind (escape hatch).
    Custom(&'static str),
}

impl Kind {
    /// The path segment used inside the service name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pulse => "pulse",
            Self::Events => "events",
            Self::Detections => "detections",
            Self::Poses => "poses",
            Self::Segments => "segments",
            Self::Frames => "frames",
            Self::Crops => "crops",
            Self::Control => "control",
            Self::Custom(s) => s,
        }
    }
}

/// A typed handle to a bus topic.
///
/// `Topic<T>` carries the wire-format type `T` so the compiler enforces
/// that publishers and subscribers agree on the payload at every site.
///
/// The canonical wire string is `mana/<kind>/<node_id>` — derived once at
/// construction and reused. Detection topics may append a source segment:
/// `mana/detections/<node_id>/<source_id>`.
#[derive(Debug, Clone)]
pub struct Topic<T> {
    name: String,
    _payload: PhantomData<fn() -> T>,
}

impl<T> Topic<T> {
    /// Build a topic with an explicit kind and node id.
    pub fn new(kind: Kind, node_id: &str) -> Self {
        Self {
            name: format!("mana/{}/{}", kind.as_str(), node_id),
            _payload: PhantomData,
        }
    }

    /// Build a topic from a fully-qualified name. Use sparingly — the
    /// canonical form is [`Topic::new`].
    pub fn from_name(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            _payload: PhantomData,
        }
    }

    /// `mana/pulse/{node_id}`.
    pub fn pulse(node_id: &str) -> Self {
        Self::new(Kind::Pulse, node_id)
    }

    /// `mana/events/{node_id}`.
    pub fn events(node_id: &str) -> Self {
        Self::new(Kind::Events, node_id)
    }

    /// `mana/detections/{node_id}`.
    pub fn detections(node_id: &str) -> Self {
        Self::new(Kind::Detections, node_id)
    }

    /// `mana/detections/{node_id}/{source_id}`.
    ///
    /// `source_id` must be a single topic segment (no `/`). This helper does
    /// not change the [`DetectionMsg`](crate::payload::DetectionMsg) payload;
    /// source routing stays in the topic name.
    pub fn detections_for_source(node_id: &str, source_id: &str) -> Self {
        debug_assert!(
            !source_id.contains('/'),
            "source_id must be a single topic segment"
        );
        Self::from_name(format!(
            "mana/{}/{}/{}",
            Kind::Detections.as_str(),
            node_id,
            source_id
        ))
    }

    /// `mana/poses/{node_id}`.
    pub fn poses(node_id: &str) -> Self {
        Self::new(Kind::Poses, node_id)
    }

    /// `mana/segments/{node_id}`.
    pub fn segments(node_id: &str) -> Self {
        Self::new(Kind::Segments, node_id)
    }

    /// `mana/frames/{node_id}` — raw decoded frames (HEAVY, opt-in).
    pub fn frames(node_id: &str) -> Self {
        Self::new(Kind::Frames, node_id)
    }

    /// `mana/crops/{node_id}` — per-detection ROI crops.
    pub fn crops(node_id: &str) -> Self {
        Self::new(Kind::Crops, node_id)
    }

    /// `mana/control/{node_id}`.
    pub fn control(node_id: &str) -> Self {
        Self::new(Kind::Control, node_id)
    }

    /// `mana/perception/spec/{node_id}` — the desired perception spec a brain
    /// publishes to the fabric (control plane).  The canonical name comes from
    /// the shared contract ([`mana_contracts::topics::perception_spec_topic`]);
    /// this only *realizes* it as a typed transport handle.
    pub fn perception_spec(node_id: &str) -> Self {
        Self::from_name(mana_contracts::topics::perception_spec_topic(node_id))
    }

    /// `mana/perception/slot/{node_id}/{stream_id}/{model_id}` — the per-`(stream,
    /// model)` result slot the brain polls (latest-wins, data plane).  Canonical
    /// name from [`mana_contracts::topics::perception_slot_topic`].
    pub fn perception_slot(node_id: &str, stream_id: &str, model_id: &str) -> Self {
        Self::from_name(mana_contracts::topics::perception_slot_topic(
            node_id, stream_id, model_id,
        ))
    }

    /// The wire-format service name.
    pub fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_names() {
        let t: Topic<()> = Topic::pulse("cam_north");
        assert_eq!(t.name(), "mana/pulse/cam_north");

        let t: Topic<()> = Topic::new(Kind::Custom("vision"), "node-42");
        assert_eq!(t.name(), "mana/vision/node-42");

        let t: Topic<()> = Topic::poses("cam_north");
        assert_eq!(t.name(), "mana/poses/cam_north");

        let t: Topic<()> = Topic::segments("cam_north");
        assert_eq!(t.name(), "mana/segments/cam_north");
    }

    #[test]
    fn detection_source_name() {
        let t: Topic<()> = Topic::detections_for_source("node", "cam_north");
        assert_eq!(t.name(), "mana/detections/node/cam_north");
    }
}
