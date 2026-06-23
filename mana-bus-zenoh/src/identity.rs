//! Value objects for identifying a single bridged service.
//!
//! `(KindCode, String)` was passed around the bridge as the canonical
//! handle for "one mana-bus topic the bridge cares about".  Promote
//! that pair to a proper Value Object so:
//!
//! - call sites pass one parameter, not two.
//! - the type carries the invariant that a `node_id` belongs to a
//!   specific `kind` — you can't accidentally use an events node_id
//!   for a detections handler.
//! - future fields (e.g. a `host_tag` for multi-router topologies)
//!   live in one place.
//!
//! See Fowler, *Refactoring* — "Introduce Parameter Object".

use crate::intern::NodeId;
use crate::wire::KindCode;

/// Canonical handle for a single mana-bus topic the bridge has
/// observed (either locally via discovery or remotely via Zenoh).
///
/// Value-equal iff the (kind, node_id) pair matches.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceKey {
    /// Topic kind, e.g. `events` or `detections`.
    pub kind: KindCode,
    /// Node identifier — interned, so cloning is cheap.
    pub node_id: NodeId,
}

impl ServiceKey {
    /// Build a key from its parts.
    pub fn new(kind: KindCode, node_id: NodeId) -> Self {
        Self { kind, node_id }
    }

    /// Canonical mana-bus topic name: `mana/<kind>/<node_id>`.
    pub fn topic_name(&self) -> String {
        format!("mana/{}/{}", self.kind.as_str(), &*self.node_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intern::Interner;

    #[test]
    fn topic_name_matches_canonical_form() {
        let mut i = Interner::default();
        let k = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        assert_eq!(k.topic_name(), "mana/events/cam_north");
    }

    #[test]
    fn equal_keys_have_equal_hash() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut i = Interner::default();
        let a = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        let b = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        let mut ha = DefaultHasher::new();
        let mut hb = DefaultHasher::new();
        a.hash(&mut ha);
        b.hash(&mut hb);
        assert_eq!(ha.finish(), hb.finish());
        assert_eq!(a, b);
    }

    #[test]
    fn different_kinds_distinguish() {
        let mut i = Interner::default();
        let a = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        let b = ServiceKey::new(KindCode::Detections, i.intern("cam_north"));
        assert_ne!(a, b);
    }
}
