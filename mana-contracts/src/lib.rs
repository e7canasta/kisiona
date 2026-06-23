#![warn(missing_docs)]

//! `mana-contracts` — the **published language** of the mana edge-OS.
//!
//! These are the typed, `#[repr(C)]` wire payloads exchanged between the
//! inference fabric (`mana-engine`) and the control brain, plus the schema
//! discipline that guards their evolution ([`payload::check_schema`],
//! [`payload::BusPayload`]).
//!
//! The crate is **transport-agnostic** on purpose: it depends only on
//! `bytemuck` (zero-copy reinterpret) and `thiserror`, never on `iceoryx2`
//! or any bus.  A producer or consumer can depend on the *contract* without
//! pulling the transport — the same separation ROS draws between its
//! `*_msgs` packages and the `rmw`/DDS middleware.  `mana-bus` builds the
//! iceoryx2 transport on top of these types and re-exports them.
//!
//! # Design notes (conscious decisions, not drift)
//!
//! - **Shared Kernel discipline.** This crate is a DDD *Shared Kernel*
//!   between the inference-fabric and control-brain contexts.  Keep it
//!   *small and governed*: it holds wire payloads only, no behaviour beyond
//!   the schema/freshness rules.  If a context's messages start evolving on
//!   their own cadence, split them out rather than letting this become a
//!   coupling magnet.
//! - **Consumers translate, they do not adopt.** A consumer keeps its own
//!   rich domain model and translates to/from these flat `#[repr(C)]` types
//!   at its boundary (an anti-corruption layer), exactly as
//!   `mana-engine::bus_bridge` maps `Results → DetectionMsg`.  Do **not**
//!   replace a domain type with a wire type — that leaks the wire's fixed
//!   sizes and missing fields into the domain and makes it anaemic.
//! - **Ids are self-describing strings, on purpose.** Model/stream ids are
//!   fixed-size UTF-8, not interned integer handles.  At inference-request
//!   cadence (~10–50 Hz) the copy cost is noise next to the inference it
//!   triggers, and a safety-critical care deployment needs **record/replay
//!   that is auditable without the registry** that produced it.  Do not
//!   "optimise" these into opaque handles without restoring that property.

pub mod payload;
pub mod ring_buffer;
pub mod topics;
