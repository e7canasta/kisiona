//! Canonical bus topic names for the perception seam — the **address** half of
//! the published language.
//!
//! The payload types in [`crate::payload`] are `#[repr(C)]` and versioned, and
//! their *addresses* must be just as governed: the brain and the fabric only
//! meet if they format the exact same topic string.  Leaving that format in a
//! doc comment lets each service `format!` its own guess and drift apart
//! silently — the address would be folklore while the bytes are rigorous.
//!
//! So the format lives here, in the shared contract, as functions with tests.
//! A change to the routing is then a visible, deliberate edit to the published
//! language (and the tests that pin the strings will flag it), not an
//! invisible disagreement between two processes.  This crate stays
//! transport-agnostic: these are plain `String`s, with no dependency on
//! iceoryx2 or any bus — `mana-bus::Topic` *realizes* them, the same way ROS
//! separates a topic's name (interface) from its `rmw` transport.
//!
//! Two planes:
//! - **Control** ([`perception_spec_topic`]): the brain publishes its desired
//!   [`PerceptionSpecMsg`](crate::payload::PerceptionSpecMsg) here; the fabric
//!   reconciles its pipeline to it.  One per fabric node.
//! - **Data** ([`perception_slot_topic`]): the fabric publishes results into a
//!   per-`(stream, model)` slot here; the brain reads the freshest, never
//!   blocking.

/// Root namespace segment shared by every mana bus topic (`mana/...`).
pub const ROOT: &str = "mana";

/// The control topic a brain publishes its desired perception spec to:
/// `mana/perception/spec/<node_id>`.  The fabric for `node_id` subscribes here
/// and reconciles its running pipeline to the latest
/// [`PerceptionSpecMsg`](crate::payload::PerceptionSpecMsg).  This is a
/// declarative desired-state, not a request — there is no reply on this topic.
#[must_use]
pub fn perception_spec_topic(node_id: &str) -> String {
    format!("{ROOT}/perception/spec/{node_id}")
}

/// The result **slot** topic for one `(stream, model)` pair:
/// `mana/perception/slot/<node_id>/<stream_id>/<model_id>`, latest-sample-wins.
///
/// The fabric publishes the result payload here continuously; the brain reads
/// this exact slot on a later scan tick and judges freshness from the result's
/// own `frame_index` (see [`crate::payload::frame_freshness`]).  One slot per
/// `(stream, model)` is what makes the read a non-blocking register poll rather
/// than a blocking RPC.
#[must_use]
pub fn perception_slot_topic(node_id: &str, stream_id: &str, model_id: &str) -> String {
    format!("{ROOT}/perception/slot/{node_id}/{stream_id}/{model_id}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_topic_is_canonical() {
        assert_eq!(
            perception_spec_topic("cam_north"),
            "mana/perception/spec/cam_north"
        );
    }

    #[test]
    fn slot_topic_is_canonical() {
        assert_eq!(
            perception_slot_topic("cam_north", "main", "person_detect_n_320"),
            "mana/perception/slot/cam_north/main/person_detect_n_320"
        );
    }

    #[test]
    fn both_planes_share_the_perception_namespace() {
        // Control and data both live under `mana/perception/` so discovery and
        // tooling can find the whole seam by prefix.
        assert!(perception_spec_topic("n").starts_with("mana/perception/"));
        assert!(perception_slot_topic("n", "s", "m").starts_with("mana/perception/"));
    }
}
