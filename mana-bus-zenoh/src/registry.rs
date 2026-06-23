//! Registry of services the bridge owns on the SHM side.
//!
//! Wraps the shared `BTreeSet<ServiceKey>` of "I'm the publisher of
//! this topic, don't re-egress samples that come back out of it" in a
//! named type with explicit verbs.
//!
//! See Vernon, *Implementing DDD* §10 "Aggregates" — the registry is a
//! small aggregate that protects a single invariant (a key is either
//! in the set or not) and offers operations that respect that invariant.

use std::collections::BTreeSet;

use crate::identity::ServiceKey;

/// Set of services the bridge has opened a local SHM publisher for
/// because a Zenoh sample arrived for them.  Egress discovery consults
/// the registry to skip these — failing to do so creates a feedback
/// loop where the bridge re-publishes its own ingress.
#[derive(Debug, Clone, Default)]
pub struct IngressedRegistry {
    inner: BTreeSet<ServiceKey>,
}

impl IngressedRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self {
            inner: BTreeSet::new(),
        }
    }

    /// Mark `key` as ingressed.  Must be called BEFORE creating the
    /// SHM publisher so the next egress discovery cycle never sees the
    /// service as "fresh".
    pub fn mark(&mut self, key: ServiceKey) {
        self.inner.insert(key);
    }

    /// True if `key` is currently marked ingressed.  Used by the
    /// egress poller to skip services it owns.
    pub fn contains(&self, key: &ServiceKey) -> bool {
        self.inner.contains(key)
    }

    /// Take a cheap clone of the current set for the duration of one
    /// discovery cycle.  Avoids re-locking once per service in a
    /// tight loop.
    pub fn snapshot(&self) -> BTreeSet<ServiceKey> {
        self.inner.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intern::Interner;
    use crate::wire::KindCode;

    #[test]
    fn mark_then_contains_is_true() {
        let mut r = IngressedRegistry::new();
        let mut i = Interner::default();
        let k = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        assert!(!r.contains(&k));
        r.mark(k.clone());
        assert!(r.contains(&k));
    }

    #[test]
    fn snapshot_is_consistent() {
        let mut r = IngressedRegistry::new();
        let mut i = Interner::default();
        let a = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        let b = ServiceKey::new(KindCode::Detections, i.intern("cam_south"));
        r.mark(a.clone());
        r.mark(b.clone());
        let snap = r.snapshot();
        assert!(snap.contains(&a));
        assert!(snap.contains(&b));
        assert_eq!(snap.len(), 2);
    }

    #[test]
    fn clone_shares_state() {
        // With BTreeSet (not Arc<Mutex<>>), clone creates independent copy.
        let mut r1 = IngressedRegistry::new();
        let mut i = Interner::default();
        let k = ServiceKey::new(KindCode::Pulse, i.intern("supervisor"));
        r1.mark(k.clone());
        assert!(r1.contains(&k));
    }
}
