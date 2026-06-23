//! String interning for repeated `node_id`s.
//!
//! Same pattern as `mana-monitor`: every node identifier becomes an
//! `Arc<str>`, allocated once at first discovery and cheaply cloneable
//! everywhere the bridge tracks it (egress map, ingress mailboxes,
//! [`crate::registry::IngressedRegistry`] keys).
//!
//! Discovery is the only source of node names: the egress poller hands
//! out `Arc<str>` via [`Interner::intern`], and the ingress side does
//! the same when it parses an incoming key expression.

use std::collections::HashMap;
use std::sync::Arc;

/// Owned, cheaply cloneable node identifier.
pub type NodeId = Arc<str>;

/// Interns `&str` keys into shared `Arc<str>` so the bridge avoids
/// allocating a fresh `String` per discovery sample.
#[derive(Debug, Default, Clone)]
pub struct Interner {
    map: HashMap<String, NodeId>,
}

impl Interner {
    /// Look up `s` in the interner, allocating a new `Arc<str>` and
    /// inserting it on first sight.  Returns the canonical `Arc<str>`
    /// — calling `intern` twice on equal inputs returns `Arc`s that
    /// point to the same allocation.
    pub fn intern(&mut self, s: &str) -> NodeId {
        if let Some(existing) = self.map.get(s) {
            return existing.clone();
        }
        let arc: NodeId = Arc::from(s);
        self.map.insert(s.to_string(), arc.clone());
        arc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intern_returns_same_arc_for_same_input() {
        let mut i = Interner::default();
        let a = i.intern("cam_north");
        let b = i.intern("cam_north");
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn distinct_inputs_produce_distinct_arcs() {
        let mut i = Interner::default();
        let a = i.intern("cam_north");
        let b = i.intern("cam_south");
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(&*a, "cam_north");
        assert_eq!(&*b, "cam_south");
    }
}
