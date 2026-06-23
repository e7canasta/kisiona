//! Anti-corruption layer between the federation BC and the local pub/sub BC.
//!
//! `mana-bus-zenoh` has its own bounded context — *federation*, with its
//! own ubiquitous language ([`KindCode`], wire framing, peer endpoints).
//! `mana-bus` has a different bounded context — *local pub/sub*, with
//! its own ([`mana_bus::Kind`], iceoryx2 services, SHM slots).
//!
//! They overlap because both name the same kinds (`events`,
//! `detections`, etc.) — but the types are distinct on purpose: a future
//! change to `mana_bus::Kind` (e.g. adding `Control` variants) must not
//! force a wire-format break here.
//!
//! This module is the **only place** where the two contexts touch.
//! Adding a new shared kind means editing exactly this file plus
//! [`crate::wire::KindCode`].
//!
//! See Evans, *Domain-Driven Design* §14 "Anti-Corruption Layer".

use crate::wire::KindCode;

/// Translate a bridge-side [`KindCode`] to the mana-bus topic kind used
/// when constructing a typed [`mana_bus::Topic`].
///
/// The mapping is 1:1 and total — every `KindCode` variant must have a
/// concrete `mana_bus::Kind` mate.  If you add a variant to one without
/// the other, this match becomes non-exhaustive and the compiler will
/// stop you here.  That's intentional.
pub fn bus_kind_for(k: KindCode) -> mana_bus::Kind {
    match k {
        KindCode::Events => mana_bus::Kind::Events,
        KindCode::Detections => mana_bus::Kind::Detections,
        KindCode::Poses => mana_bus::Kind::Poses,
        KindCode::Pulse => mana_bus::Kind::Pulse,
        KindCode::Frames => mana_bus::Kind::Frames,
        KindCode::Crops => mana_bus::Kind::Crops,
        KindCode::Segments => mana_bus::Kind::Segments,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_has_a_bus_mate() {
        // Exhaustive over KindCode — adding a variant without a mapping
        // would fail to compile in `bus_kind_for` itself.
        for k in [
            KindCode::Events,
            KindCode::Detections,
            KindCode::Poses,
            KindCode::Pulse,
            KindCode::Frames,
            KindCode::Crops,
            KindCode::Segments,
        ] {
            let bus_k = bus_kind_for(k);
            assert_eq!(bus_k.as_str(), k.as_str());
        }
    }
}
