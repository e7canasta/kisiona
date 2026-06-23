//! Bridge runtime — single-threaded event loop with [`WaitSet`].
//!
//! No OS threads per stream, no `thread::sleep()`.  One
//! [`iceoryx2::waitset::WaitSet`] blocks at kernel level between ticks
//! (default 100 ms).  On each tick:
//!
//! - **Discovery**: poll [`mana_bus::discovery::list_mana_services`],
//!   reconcile subscribers/publishers.
//! - **Egress**: drain each known iceoryx2 subscriber non-blocking,
//!   forward samples to Zenoh with the wire [`Header`].
//! - **Ingress**: drain each Zenoh wildcard subscriber non-blocking,
//!   decode, validate schema, publish to iceoryx2 SHM.
//!
//! Loop prevention is the same [`IngressedRegistry`] as before: services
//! the bridge creates SHM publishers for are skipped during egress
//! discovery so the bridge never re-publishes its own ingress.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use iceoryx2::prelude::*;
use iceoryx2::waitset::{WaitSetBuilder, WaitSetRunError, WaitSetRunResult};
use mana_bus::payload::{BusPayload, CriticalEventMsg, DetectionMsg, PoseMsg, PulseSnapshotMsg, SegmentMsg};
use mana_bus::{CallbackProgression, Node, Publisher, Subscriber, Topic};
use tracing::{info, warn};
use zenoh::handlers::FifoChannel;
use zenoh::sample::Locality;
use zenoh::Session;
use zenoh::Wait;

use crate::acl::bus_kind_for;
use crate::config::Config;
use crate::identity::ServiceKey;
use crate::intern::Interner;
use crate::registry::IngressedRegistry;
use crate::wire::{Header, KindCode};

// ── Egress subscriber enum ────────────────────────────────────────────

enum EgressSub {
    Events(Subscriber<CriticalEventMsg>),
    Detections(Subscriber<DetectionMsg>),
    Poses(Subscriber<PoseMsg>),
    Segments(Subscriber<SegmentMsg>),
    Pulse(Subscriber<PulseSnapshotMsg>),
}

impl EgressSub {
    fn drain<F>(&self, key: &ServiceKey, put: &mut F) -> anyhow::Result<()>
    where
        F: FnMut(&ServiceKey, &[u8]) -> anyhow::Result<()>,
    {
        match self {
            Self::Events(sub) => drain_sub(sub, key, put),
            Self::Detections(sub) => drain_sub(sub, key, put),
            Self::Poses(sub) => drain_sub(sub, key, put),
            Self::Segments(sub) => drain_sub(sub, key, put),
            Self::Pulse(sub) => drain_sub(sub, key, put),
        }
    }
}

fn drain_sub<T, F>(sub: &Subscriber<T>, key: &ServiceKey, put: &mut F) -> anyhow::Result<()>
where
    T: Default + std::fmt::Debug + Copy + 'static + bytemuck::Pod,
    F: FnMut(&ServiceKey, &[u8]) -> anyhow::Result<()>,
{
    sub.drain(1024, |sample| {
        if let Err(e) = put(key, bytemuck::bytes_of(sample)) {
            warn!(
                error = %e,
                kind = key.kind.as_str(),
                node = %key.node_id,
                "egress put failed",
            );
        }
        CallbackProgression::Continue
    })?;
    Ok(())
}

// ── Ingress publisher enum ────────────────────────────────────────────

enum IngressPub {
    Events(Publisher<CriticalEventMsg>),
    Detections(Publisher<DetectionMsg>),
    Poses(Publisher<PoseMsg>),
    Segments(Publisher<SegmentMsg>),
    Pulse(Publisher<PulseSnapshotMsg>),
}

impl IngressPub {
    fn publish_bytes(&self, kind: KindCode, node_id: &str, bytes: &[u8]) -> anyhow::Result<()> {
        match self {
            Self::Events(pubsh) => publish_checked::<CriticalEventMsg>(pubsh, kind, node_id, bytes),
            Self::Detections(pubsh) => publish_detection_ingress(pubsh, node_id, bytes),
            Self::Poses(pubsh) => publish_checked::<PoseMsg>(pubsh, kind, node_id, bytes),
            Self::Segments(pubsh) => publish_checked::<SegmentMsg>(pubsh, kind, node_id, bytes),
            Self::Pulse(pubsh) => publish_checked::<PulseSnapshotMsg>(pubsh, kind, node_id, bytes),
        }
    }
}

fn publish_detection_ingress(
    pubsh: &Publisher<DetectionMsg>,
    node_id: &str,
    bytes: &[u8],
) -> anyhow::Result<()> {
    if let Err(e) = mana_bus::payload::check_schema::<DetectionMsg>(bytes) {
        anyhow::bail!("schema rejected for det/{node_id}: {e}");
    }
    let mut msg: DetectionMsg = bytemuck::pod_read_unaligned(bytes);
    msg.origin_flags |= mana_bus::payload::origin::BRIDGED;
    let clamped = msg.clamp_confidence();
    if clamped > 0 {
        tracing::warn!(
            remote_node = %node_id,
            anomalous_count = clamped,
            total_count = msg.count,
            "ingress detection confidence out of [0,1] — clamped at bridge boundary"
        );
    }
    pubsh.send(msg).map_err(|e| anyhow::anyhow!("publish det/{node_id}: {e}"))?;
    Ok(())
}

/// — snip: sanitize_ingress_detection removed, unnecessary with DetectionMsg::clamp_confidence —

fn publish_checked<T>(
    pubsh: &Publisher<T>,
    kind: KindCode,
    node_id: &str,
    bytes: &[u8],
) -> anyhow::Result<()>
where
    T: Default + std::fmt::Debug + Copy + 'static + BusPayload + bytemuck::Pod,
{
    if let Err(e) = mana_bus::payload::check_schema::<T>(bytes) {
        anyhow::bail!(
            "schema rejected for {}/{}: {e}",
            kind.as_str(),
            node_id
        );
    }
    let msg: T = bytemuck::pod_read_unaligned(bytes);
    pubsh.send(msg).map_err(|e| anyhow::anyhow!("publish: {e}"))?;
    Ok(())
}

// ── Egress relay entry ────────────────────────────────────────────────

struct EgressEntry {
    sub: EgressSub,
    zenoh_key: String,
    seq: std::cell::Cell<u16>,
}

// ── Ingress relay entry ───────────────────────────────────────────────

struct IngressEntry {
    pubsh: IngressPub,
}

// ── Zenoh ingress wildcard subscriber ─────────────────────────────────

struct ZenohIngress {
    kind: KindCode,
    zenoh_sub: zenoh::pubsub::Subscriber<zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>>,
}

// ── Bridge ─────────────────────────────────────────────────────────────

/// Single-threaded bridge runtime — one per host.
///
/// Connects the local mana-bus SHM to a Zenoh peer-to-peer network.
/// Uses [`WaitSet`] internally — no OS threads, no busy loops.
pub struct Bridge {
    session: Session,
    config: Config,
    bridge_id: String,
    ingressed: IngressedRegistry,
}

impl Bridge {
    /// Open a Zenoh session from `config` and return a [`Bridge`]
    /// ready to enter the supervising loop via [`Bridge::run`].
    pub fn start(config: Config) -> anyhow::Result<Self> {
        let mut zcfg = zenoh::Config::default();
        for ep in &config.listen {
            zcfg.insert_json5("listen/endpoints", &format!("[\"{ep}\"]"))
                .map_err(|e| anyhow::anyhow!("invalid listen endpoint {ep:?}: {e}"))?;
        }
        for ep in &config.connect {
            zcfg.insert_json5("connect/endpoints", &format!("[\"{ep}\"]"))
                .map_err(|e| anyhow::anyhow!("invalid connect endpoint {ep:?}: {e}"))?;
        }

        let session = zenoh::open(zcfg)
            .wait()
            .map_err(|e| anyhow::anyhow!("zenoh open: {e}"))?;
        info!(
            listen = ?config.listen,
            connect = ?config.connect,
            "zenoh session up",
        );

        let bridge_id = mana_bus::node_id_default();
        info!(%bridge_id, "bridge identity");

        Ok(Self {
            session,
            config,
            bridge_id,
            ingressed: IngressedRegistry::new(),
        })
    }

    /// Enter the single-threaded supervising loop.  Blocks until the
    /// runtime is shut down (Ctrl-C via SIGINT/SIGTERM).
    pub fn run(self) -> anyhow::Result<()> {
        let kinds = self.config.resolved_kinds();
        if kinds.is_empty() {
            anyhow::bail!("no kinds enabled — nothing to bridge");
        }
        info!(?kinds, "bridging kinds");

        let Bridge {
            session,
            config,
            bridge_id,
            mut ingressed,
        } = self;

        let node = Node::current()?;
        let mut interner = Interner::default();

        // ── Egress state ──────────────────────────────────────────
        let mut egress: BTreeMap<ServiceKey, EgressEntry> = BTreeMap::new();

        // ── Ingress state ─────────────────────────────────────────
        let mut zenoh_ingress: Vec<ZenohIngress> = Vec::new();
        let mut ingress_pubs: BTreeMap<ServiceKey, IngressEntry> = BTreeMap::new();

        // Declare wildcard Zenoh subscribers for ingress
        for kind in &kinds {
            if !config.ingress {
                continue;
            }
            let keyexpr = format!("mana/{}/**", kind.as_str());
            let zenoh_sub = session
                .declare_subscriber(&keyexpr)
                .with(FifoChannel::new(16))
                .allowed_origin(Locality::Remote)
                .wait()
                .map_err(|e| anyhow::anyhow!("ingress subscribe {keyexpr}: {e}"))?;
            info!(keyexpr = %keyexpr, "ingress started");
            zenoh_ingress.push(ZenohIngress {
                kind: *kind,
                zenoh_sub,
            });
        }

        // ── WaitSet for the main loop ─────────────────────────────
        let waitset = WaitSetBuilder::new()
            .create::<ipc::Service>()
            .map_err(|e| anyhow::anyhow!("WaitSet create: {e:?}"))?;

        let drain_interval = Duration::from_millis(config.poll_ms.max(50));
        let _interval_guard = waitset
            .attach_interval(drain_interval)
            .map_err(|e| anyhow::anyhow!("WaitSet interval: {e:?}"))?;

        // ── Heartbeat publisher ─────────────────────────────────────
        //
        // Publishes an info-level CriticalEventMsg on
        // `mana/events/<bridge_id>` every `heartbeat_interval`.  Remote
        // watchers can detect a dead bridge by observing heartbeat gap.
        let heartbeat_pub = node
            .publisher(&Topic::events(&bridge_id))
            .map_err(|e| anyhow::anyhow!("heartbeat publisher: {e}"))?;
        let last_heartbeat = std::cell::Cell::new(Instant::now());
        let heartbeat_interval = Duration::from_secs(2);

        let last_discovery = std::cell::Cell::new(Instant::now());
        let discovery_period = Duration::from_millis(config.poll_ms);
        let last_stats = std::cell::Cell::new(Instant::now());
        let stats_interval = Duration::from_secs(30);

        // Per-kind counters for production observability.
        let egress_samples = std::cell::Cell::new(0u64);
        let egress_bytes = std::cell::Cell::new(0u64);
        let ingress_samples = std::cell::Cell::new(0u64);
        let ingress_dropped = std::cell::Cell::new(0u64);

        info!(
            drain_ms = drain_interval.as_millis(),
            discovery_ms = discovery_period.as_millis(),
            "bridge event loop started",
        );

        loop {
            match waitset.wait_and_process_once(|_| {
                let now = Instant::now();
                if now.duration_since(last_discovery.get()) >= discovery_period {
                    if config.egress {
                        reconcile_egress(
                            &node,
                            &mut interner,
                            &mut egress,
                            &ingressed,
                            &kinds,
                        );
                    }
                    if config.ingress {
                        reconcile_ingress(&mut interner, &mut ingress_pubs, &zenoh_ingress);
                    }
                    last_discovery.set(now);
                }

                if config.egress {
                    let (n, b) = drain_egress(&egress, &session);
                    egress_samples.set(egress_samples.get() + n);
                    egress_bytes.set(egress_bytes.get() + b);
                }
                if config.ingress {
                    let (n, d) = drain_ingress(
                        &mut interner,
                        &zenoh_ingress,
                        &mut ingress_pubs,
                        &mut ingressed,
                    );
                    ingress_samples.set(ingress_samples.get() + n);
                    ingress_dropped.set(ingress_dropped.get() + d);
                }

                // Periodic stats
                if now.duration_since(last_stats.get()) >= stats_interval {
                    info!(
                        egress_samples = egress_samples.get(),
                        egress_bytes = egress_bytes.get(),
                        ingress_samples = ingress_samples.get(),
                        ingress_dropped = ingress_dropped.get(),
                        egress_relays = egress.len(),
                        ingress_relays = ingress_pubs.len(),
                        "bridge stats",
                    );
                    last_stats.set(now);
                }

                // Heartbeat: prove the event loop is alive.
                if now.duration_since(last_heartbeat.get()) >= heartbeat_interval {
                    let msg = CriticalEventMsg::info("bridge_heartbeat", "");
                    if let Err(e) = heartbeat_pub.send(msg) {
                        warn!(error = %e, "heartbeat publish failed");
                    }
                    last_heartbeat.set(now);
                }

                CallbackProgression::Continue
            }) {
                Ok(
                    WaitSetRunResult::TerminationRequest
                    | WaitSetRunResult::Interrupt
                    | WaitSetRunResult::StopRequest,
                ) => break,
                Ok(WaitSetRunResult::AllEventsHandled) => {}
                Err(WaitSetRunError::NoAttachments) => break,
                Err(e) => {
                    warn!(error = %e, "WaitSet run error; exiting");
                    break;
                }
            }
        }

        info!("bridge event loop stopped");
        Ok(())
    }
}

// ── Egress reconciliation ──────────────────────────────────────────────

fn reconcile_egress(
    node: &Node,
    interner: &mut Interner,
    egress: &mut BTreeMap<ServiceKey, EgressEntry>,
    ingressed: &IngressedRegistry,
    kinds: &[KindCode],
) {
    let filter: Vec<&str> = kinds.iter().map(|k| k.as_str()).collect();
    let services = match mana_bus::discovery::list_mana_services(&filter) {
        Ok(s) => s,
        Err(e) => {
            warn!(error = %e, "discovery failed");
            return;
        }
    };

    // Remove stale egress entries
    let mut active_keys: BTreeMap<ServiceKey, bool> = BTreeMap::new();
    for svc in &services {
        let kind = match KindCode::from_wire_str(&svc.kind) {
            Some(k) => k,
            None => continue,
        };
        let node_id = interner.intern(&svc.node_id);
        let key = ServiceKey::new(kind, node_id);
        active_keys.insert(key.clone(), true);
    }

    egress.retain(|key, _| active_keys.contains_key(key));

    // Add new egress entries — skip services owned by ingress
    // to prevent feedback loops (bridge re-publishing its own ingress).
    let ingressed_snapshot = ingressed.snapshot();

    for svc in &services {
        let kind = match KindCode::from_wire_str(&svc.kind) {
            Some(k) => k,
            None => continue,
        };
        let node_id = interner.intern(&svc.node_id);
        let key = ServiceKey::new(kind, node_id.clone());

        if egress.contains_key(&key) {
            continue;
        }
        // Loop prevention: skip services the bridge itself publishes
        if ingressed_snapshot.contains(&key) {
            continue;
        }

        let sub = match open_egress_sub(node, kind, &svc.node_id) {
            Ok(s) => s,
            Err(e) => {
                warn!(
                    error = %e,
                    kind = kind.as_str(),
                    node = %svc.node_id,
                    "egress: failed to open subscriber",
                );
                continue;
            }
        };

        let zenoh_key = key.topic_name();
        egress.insert(key, EgressEntry {
            sub,
            zenoh_key,
            seq: std::cell::Cell::new(0),
        });
        info!(
            kind = kind.as_str(),
            node = %svc.node_id,
            "egress relay created",
        );
    }
}

fn open_egress_sub(node: &Node, kind: KindCode, node_id: &str) -> anyhow::Result<EgressSub> {
    let bus_kind = bus_kind_for(kind);
    match kind {
        KindCode::Events => node
            .subscriber(&Topic::new(bus_kind, node_id))
            .map(EgressSub::Events)
            .map_err(|e| anyhow::anyhow!("{e}")),
        KindCode::Detections => node
            .subscriber(&Topic::new(bus_kind, node_id))
            .map(EgressSub::Detections)
            .map_err(|e| anyhow::anyhow!("{e}")),
        KindCode::Poses => node
            .subscriber(&Topic::new(bus_kind, node_id))
            .map(EgressSub::Poses)
            .map_err(|e| anyhow::anyhow!("{e}")),
        KindCode::Segments => node
            .subscriber(&Topic::new(bus_kind, node_id))
            .map(EgressSub::Segments)
            .map_err(|e| anyhow::anyhow!("{e}")),
        KindCode::Pulse => node
            .subscriber(&Topic::new(bus_kind, node_id))
            .map(EgressSub::Pulse)
            .map_err(|e| anyhow::anyhow!("{e}")),
        KindCode::Frames | KindCode::Crops => {
            anyhow::bail!("heavy kinds not routed in v1")
        }
    }
}

// ── Egress drain ───────────────────────────────────────────────────────

fn drain_egress(egress: &BTreeMap<ServiceKey, EgressEntry>, session: &Session) -> (u64, u64) {
    let samples = std::cell::Cell::new(0u64);
    let bytes = std::cell::Cell::new(0u64);
    for (key, entry) in egress {
        let zenoh_key = entry.zenoh_key.to_string();
        let mut put = |k: &ServiceKey, payload: &[u8]| -> anyhow::Result<()> {
            let seq = entry.seq.get();
            entry.seq.set(seq.wrapping_add(1));
            let framed = Header::encode(k.kind, seq, payload);
            bytes.set(bytes.get() + framed.len() as u64);
            samples.set(samples.get() + 1);
            session
                .put(&zenoh_key, framed)
                .wait()
                .map_err(|e| anyhow::anyhow!("zenoh put {zenoh_key}: {e}"))
        };
        if let Err(e) = entry.sub.drain(key, &mut put) {
            warn!(
                error = %e,
                kind = key.kind.as_str(),
                node = %key.node_id,
                "egress drain failed",
            );
        }
    }
    (samples.get(), bytes.get())
}

// ── Ingress reconciliation ─────────────────────────────────────────────

fn reconcile_ingress(
    _interner: &mut Interner,
    _pubs: &mut BTreeMap<ServiceKey, IngressEntry>,
    zenoh_ingress: &[ZenohIngress],
) {
    let _ = zenoh_ingress;
    // Ingress publishers are created lazily in drain_ingress when first
    // sample arrives on a wildcard subscription.  Nothing to reconcile
    // ahead of time — the Zenoh subs are already declared.
}

// ── Ingress drain ──────────────────────────────────────────────────────

fn drain_ingress(
    interner: &mut Interner,
    zenoh_ingress: &[ZenohIngress],
    pubs: &mut BTreeMap<ServiceKey, IngressEntry>,
    ingressed: &mut IngressedRegistry,
) -> (u64, u64) {
    let mut samples: u64 = 0;
    let mut dropped: u64 = 0;

    for zi in zenoh_ingress {
        loop {
            let sample = match zi.zenoh_sub.handler().try_recv() {
                Ok(Some(s)) => s,
                Ok(None) => break,
                Err(e) => {
                    warn!(error = %e, kind = zi.kind.as_str(), "ingress recv error");
                    break;
                }
            };

            let zkey = sample.key_expr().as_str().to_string();
            let node_id_str = match topic_suffix_from_key(&zkey, zi.kind) {
                Some(s) => s,
                None => {
                    warn!(key = %zkey, "ingress: malformed key");
                    dropped += 1;
                    continue;
                }
            };
            let node_id = interner.intern(&node_id_str);
            let key = ServiceKey::new(zi.kind, node_id.clone());

            let payload_bytes = sample.payload().to_bytes();
            let (decoded_kind, _seq, body) = match Header::decode(&payload_bytes) {
                Ok(v) => (v.0, v.1, v.2.to_vec()),
                Err(e) => {
                    warn!(error = %e, "ingress: wire decode failed");
                    dropped += 1;
                    continue;
                }
            };
            if decoded_kind != zi.kind {
                warn!(
                    expected = zi.kind.as_str(),
                    got = decoded_kind.as_str(),
                    "ingress: kind code mismatch",
                );
                dropped += 1;
                continue;
            }

            // Mark BEFORE publishing so egress skips our own ingress.
            ingressed.mark(key.clone());

            // Lazy-create the iceoryx2 publisher if needed.
            if !pubs.contains_key(&key) {
                match open_ingress_pub(key.kind, &key.node_id) {
                    Ok(entry) => {
                        pubs.insert(key.clone(), entry);
                        info!(
                            kind = key.kind.as_str(),
                            node = %key.node_id,
                            "ingress publisher created",
                        );
                    }
                    Err(e) => {
                        warn!(
                            error = %e,
                            kind = key.kind.as_str(),
                            node = %key.node_id,
                            "ingress: failed to create publisher",
                        );
                        dropped += 1;
                        continue;
                    }
                }
            }

            // Forward the payload bytes to the SHM publisher.
            if let Some(entry) = pubs.get(&key) {
                if let Err(e) = entry.pubsh.publish_bytes(key.kind, &key.node_id, &body) {
                    warn!(
                        error = %e,
                        kind = key.kind.as_str(),
                        node = %key.node_id,
                        "ingress publish failed",
                    );
                    dropped += 1;
                } else {
                    samples += 1;
                }
            }
        }
    }
    (samples, dropped)
}

fn open_ingress_pub(kind: KindCode, node_id: &str) -> anyhow::Result<IngressEntry> {
    let node = Node::current()?;
    let bus_kind = bus_kind_for(kind);
    let pubsh = match kind {
        KindCode::Events => node
            .publisher(&Topic::new(bus_kind, node_id))
            .map(IngressPub::Events)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        KindCode::Detections => node
            .publisher(&Topic::new(bus_kind, node_id))
            .map(IngressPub::Detections)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        KindCode::Poses => node
            .publisher(&Topic::new(bus_kind, node_id))
            .map(IngressPub::Poses)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        KindCode::Segments => node
            .publisher(&Topic::new(bus_kind, node_id))
            .map(IngressPub::Segments)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        KindCode::Pulse => node
            .publisher(&Topic::new(bus_kind, node_id))
            .map(IngressPub::Pulse)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        KindCode::Frames | KindCode::Crops => {
            anyhow::bail!("heavy kinds not routed in v1")
        }
    };
    Ok(IngressEntry { pubsh })
}

// ── Shared helpers ─────────────────────────────────────────────────────

fn topic_suffix_from_key(zkey: &str, kind: KindCode) -> Option<String> {
    let parts: Vec<&str> = zkey.split('/').collect();
    if !(parts.len() == 3 || parts.len() == 4) {
        return None;
    }
    if parts[0] != "mana" || parts[1] != kind.as_str() {
        return None;
    }
    if parts.iter().any(|part| part.is_empty()) {
        return None;
    }
    Some(parts[2..].join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topic_suffix_accepts_three_segment_keys() {
        assert_eq!(
            topic_suffix_from_key("mana/events/node", KindCode::Events).as_deref(),
            Some("node")
        );
    }

    #[test]
    fn topic_suffix_accepts_source_segment() {
        assert_eq!(
            topic_suffix_from_key("mana/detections/node/cam_north", KindCode::Detections)
                .as_deref(),
            Some("node/cam_north")
        );
    }

    #[test]
    fn topic_suffix_rejects_wrong_kind_and_deeper_keys() {
        assert!(topic_suffix_from_key("mana/pulse/node", KindCode::Detections).is_none());
        assert!(
            topic_suffix_from_key("mana/detections/node/cam/north", KindCode::Detections)
                .is_none()
        );
    }
}
