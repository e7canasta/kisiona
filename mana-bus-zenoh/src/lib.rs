#![warn(missing_docs)]

//! `mana-bus-zenoh` — cross-host bridge for the local `mana-bus` SHM bus.
//!
//! `mana-bus` is intentionally SHM-only: zero-copy, daemon-less, single
//! host.  PROTOCOL.md §9 makes the boundary explicit.  This crate is the
//! escape hatch when you need to federate two boxes — typically one with
//! the cameras and another with `mana-supervisor` or a dashboard.
//!
//! ## Topology
//!
//! One process per box (`mana-bus-zenoh` binary).  Each instance:
//!
//! - **Egress**: subscribes to every local `mana/<kind>/<node>` service
//!   discovered via iceoryx2, forwards each sample over Zenoh under the
//!   same key expression.
//! - **Ingress**: subscribes to wildcard Zenoh keys `mana/<kind>/*`,
//!   re-publishes each received sample into local SHM under the same
//!   topic name.
//!
//! Topics are not renamed crossing the bridge — the `<node_id>` segment
//! is the operator's responsibility for uniqueness across hosts.
//!
//! ## Loop prevention
//!
//! Without care, a bridge would re-egress its own ingress samples.  The
//! [`Bridge`] keeps a `HashSet<(kind, node_id)>` of services it owns on
//! the SHM side; egress discovery skips those entries.

pub mod acl;
pub mod bridge;
pub mod config;
pub mod identity;
pub mod intern;
pub mod registry;
pub mod wire;

pub use bridge::Bridge;
pub use config::Config;
pub use identity::ServiceKey;
pub use intern::{Interner, NodeId};
pub use registry::IngressedRegistry;
pub use wire::{Header, KindCode, MAGIC};
