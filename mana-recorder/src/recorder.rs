//! `record` subcommand main loop.
//!
//! Mirrors the supervisor's discovery+drain shape: one iceoryx2 node,
//! a `HashMap<(kind, node), Subscriber<T>>` per kind, periodic
//! reconciliation against `list_mana_services`.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use mana_bus::discovery::list_mana_services;
use mana_bus::payload::{CriticalEventMsg, DetectionMsg, PulseSnapshotMsg};
use mana_bus::{Node, Subscriber, Topic};

use crate::config::RecorderConfig;
use crate::jsonl::{DetectionRecord, EventRecord, PulseRecord};
use crate::reporter::Reporter;
use crate::session::Session;
use crate::writer::WriterMux;

/// One pending `Ctrl-C` style stop signal.  Passed in so the binary
/// can wire `signal_hook` without dragging it into the library.
pub type StopFlag = std::sync::Arc<std::sync::atomic::AtomicBool>;

/// The recording loop.
pub struct RecorderLoop {
    node: Node,
    config: RecorderConfig,
    session: Session,
    writer: WriterMux,
    reporter: Option<Reporter>,
    events_subs: HashMap<String, Subscriber<CriticalEventMsg>>,
    detections_subs: HashMap<String, Subscriber<DetectionMsg>>,
    pulse_subs: HashMap<String, Subscriber<PulseSnapshotMsg>>,
    last_discovery: Instant,
    record_events: bool,
    record_detections: bool,
    record_pulse: bool,
}

impl RecorderLoop {
    /// Bootstrap a recording loop — creates a session directory and
    /// opens the iceoryx2 node.
    pub fn new(mut config: RecorderConfig) -> Result<Self, anyhow::Error> {
        let node = Node::current()?;
        // Auto-skip the recorder's own events so we don't tail-loop.
        if !config.recorder.disable_reporter {
            let me = config.recorder.reporter_node_id.clone();
            if !config.recorder.skip_event_sources.iter().any(|s| s == "recorder") {
                config.recorder.skip_event_sources.push("recorder".into());
            }
            let _ = me;
        }
        let label = config.recorder.label.as_deref();
        let session = Session::create(&config.recorder.output_dir, label)?;
        eprintln!("session: {}", session.dir.display());
        let writer = WriterMux::new(
            session.dir.clone(),
            config.recorder.buffer_bytes,
            config.recorder.flush_every_n,
        );
        let reporter = if config.recorder.disable_reporter {
            None
        } else {
            match Reporter::new(&node, &config.recorder.reporter_node_id) {
                Ok(r) => {
                    let _ = r.report_session_started(&session.dir.display().to_string());
                    Some(r)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "reporter init failed, continuing without it");
                    None
                }
            }
        };
        let kinds = config.effective_kinds();
        Ok(Self {
            record_events: kinds.contains(&"events"),
            record_detections: kinds.contains(&"detections"),
            record_pulse: kinds.contains(&"pulse"),
            node,
            config,
            session,
            writer,
            reporter,
            events_subs: HashMap::new(),
            detections_subs: HashMap::new(),
            pulse_subs: HashMap::new(),
            last_discovery: Instant::now()
                .checked_sub(Duration::from_secs(3600))
                .unwrap_or_else(Instant::now),
        })
    }

    /// Run until `stop` flips to `true`.  Closes the session on exit.
    pub fn run_until(&mut self, stop: StopFlag) -> Result<(), anyhow::Error> {
        let drain = Duration::from_millis(self.config.recorder.drain_interval_ms);
        while !stop.load(std::sync::atomic::Ordering::SeqCst) {
            self.tick()?;
            std::thread::sleep(drain);
        }
        self.shutdown()
    }

    /// One iteration — discovery (when due) + drain + flush.
    ///
    /// The trailing flush bounds the on-crash loss window to one
    /// `drain_interval_ms` regardless of how slow a given topic is —
    /// a sparse events stream would otherwise sit in its `BufWriter`
    /// for hours waiting for the `flush_every_n` threshold.
    pub fn tick(&mut self) -> Result<(), anyhow::Error> {
        let now = Instant::now();
        if now.duration_since(self.last_discovery)
            >= Duration::from_millis(self.config.recorder.discovery_interval_ms)
        {
            self.reconcile_discovery()?;
            self.last_discovery = now;
        }
        self.drain_all()?;
        self.writer.flush_all()?;
        Ok(())
    }

    /// Flush + finalise the session manifest.
    pub fn shutdown(&mut self) -> Result<(), anyhow::Error> {
        self.writer.flush_all()?;
        self.refresh_manifest_counts();
        let total_records: u64 = self.session.manifest.topics.iter().map(|t| t.records).sum();
        let n_topics = self.session.manifest.topics.len();
        self.session.close()?;
        if let Some(r) = &self.reporter {
            let _ = r.report_session_closed(
                &self.session.dir.display().to_string(),
                n_topics,
                total_records,
            );
        }
        eprintln!(
            "session closed: {} ({} topics, {} records)",
            self.session.dir.display(),
            n_topics,
            total_records,
        );
        Ok(())
    }

    /// Snapshot of the session in progress.
    pub fn session_dir(&self) -> &std::path::Path {
        &self.session.dir
    }

    fn reconcile_discovery(&mut self) -> Result<(), anyhow::Error> {
        let kinds = self.config.effective_kinds();
        let services = list_mana_services(&kinds)?;

        // Bucket by kind into owned sets so we can mutate self below.
        let mut events_alive: HashSet<String> = HashSet::new();
        let mut detections_alive: HashSet<String> = HashSet::new();
        let mut pulse_alive: HashSet<String> = HashSet::new();
        for s in &services {
            match s.kind.as_str() {
                "events" => {
                    events_alive.insert(s.node_id.clone());
                }
                "detections" => {
                    detections_alive.insert(s.node_id.clone());
                }
                "pulse" => {
                    pulse_alive.insert(s.node_id.clone());
                }
                _ => {}
            }
        }

        if self.record_events {
            self.reconcile_events(events_alive)?;
        }
        if self.record_detections {
            self.reconcile_detections(detections_alive)?;
        }
        if self.record_pulse {
            self.reconcile_pulse(pulse_alive)?;
        }
        Ok(())
    }

    fn reconcile_events(&mut self, alive: HashSet<String>) -> Result<(), anyhow::Error> {
        for node_id in &alive {
            if self.events_subs.contains_key(node_id) {
                continue;
            }
            let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
            match self.node.subscriber(&topic) {
                Ok(sub) => {
                    tracing::info!(node_id, "subscribed events");
                    self.events_subs.insert(node_id.clone(), sub);
                }
                Err(e) => tracing::warn!(node_id, error = %e, "subscribe events"),
            }
        }
        let gone: Vec<String> = self
            .events_subs
            .keys()
            .filter(|k| !alive.contains(*k))
            .cloned()
            .collect();
        for g in gone {
            tracing::info!(node_id = %g, "events gone");
            self.events_subs.remove(&g);
        }
        Ok(())
    }

    fn reconcile_detections(&mut self, alive: HashSet<String>) -> Result<(), anyhow::Error> {
        for node_id in &alive {
            if self.detections_subs.contains_key(node_id) {
                continue;
            }
            let topic: Topic<DetectionMsg> = Topic::detections(node_id);
            match self.node.subscriber(&topic) {
                Ok(sub) => {
                    tracing::info!(node_id, "subscribed detections");
                    self.detections_subs.insert(node_id.clone(), sub);
                }
                Err(e) => tracing::warn!(node_id, error = %e, "subscribe detections"),
            }
        }
        let gone: Vec<String> = self
            .detections_subs
            .keys()
            .filter(|k| !alive.contains(*k))
            .cloned()
            .collect();
        for g in gone {
            tracing::info!(node_id = %g, "detections gone");
            self.detections_subs.remove(&g);
        }
        Ok(())
    }

    fn reconcile_pulse(&mut self, alive: HashSet<String>) -> Result<(), anyhow::Error> {
        for node_id in &alive {
            if self.pulse_subs.contains_key(node_id) {
                continue;
            }
            let topic: Topic<PulseSnapshotMsg> = Topic::pulse(node_id);
            match self.node.subscriber(&topic) {
                Ok(sub) => {
                    tracing::info!(node_id, "subscribed pulse");
                    self.pulse_subs.insert(node_id.clone(), sub);
                }
                Err(e) => tracing::warn!(node_id, error = %e, "subscribe pulse"),
            }
        }
        let gone: Vec<String> = self
            .pulse_subs
            .keys()
            .filter(|k| !alive.contains(*k))
            .cloned()
            .collect();
        for g in gone {
            tracing::info!(node_id = %g, "pulse gone");
            self.pulse_subs.remove(&g);
        }
        Ok(())
    }

    fn drain_all(&mut self) -> Result<(), anyhow::Error> {
        let skip: HashSet<&str> = self
            .config
            .recorder
            .skip_event_sources
            .iter()
            .map(String::as_str)
            .collect();

        // Events.
        let event_ids: Vec<String> = self.events_subs.keys().cloned().collect();
        for node_id in event_ids {
            let Some(sub) = self.events_subs.get(&node_id) else { continue };
            loop {
                match sub.try_receive() {
                    Ok(Some(sample)) => {
                        if skip.contains(sample.source_str()) {
                            continue;
                        }
                        let rec = EventRecord::from_payload(&sample);
                        let outcome =
                            self.writer.write_record("events", &node_id, &rec)?;
                        if outcome.is_first_write {
                            self.session.register_topic(
                                "events",
                                &node_id,
                                &WriterMux::file_name("events", &node_id),
                            );
                            if let Some(r) = &self.reporter {
                                let _ = r.report_first_write("events", &node_id);
                            }
                        }
                        self.session.bump_records("events", &node_id, 1);
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id, error = %e, "events recv");
                        break;
                    }
                }
            }
        }

        // Detections.
        let det_ids: Vec<String> = self.detections_subs.keys().cloned().collect();
        for node_id in det_ids {
            let Some(sub) = self.detections_subs.get(&node_id) else { continue };
            loop {
                match sub.try_receive() {
                    Ok(Some(sample)) => {
                        let rec = DetectionRecord::from_payload(&sample);
                        let outcome =
                            self.writer.write_record("detections", &node_id, &rec)?;
                        if outcome.is_first_write {
                            self.session.register_topic(
                                "detections",
                                &node_id,
                                &WriterMux::file_name("detections", &node_id),
                            );
                            if let Some(r) = &self.reporter {
                                let _ = r.report_first_write("detections", &node_id);
                            }
                        }
                        self.session.bump_records("detections", &node_id, 1);
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id, error = %e, "detections recv");
                        break;
                    }
                }
            }
        }

        // Pulse.
        let pulse_ids: Vec<String> = self.pulse_subs.keys().cloned().collect();
        for node_id in pulse_ids {
            let Some(sub) = self.pulse_subs.get(&node_id) else { continue };
            loop {
                match sub.try_receive() {
                    Ok(Some(sample)) => {
                        let rec = PulseRecord::from_payload(&sample);
                        let outcome =
                            self.writer.write_record("pulse", &node_id, &rec)?;
                        if outcome.is_first_write {
                            self.session.register_topic(
                                "pulse",
                                &node_id,
                                &WriterMux::file_name("pulse", &node_id),
                            );
                            if let Some(r) = &self.reporter {
                                let _ = r.report_first_write("pulse", &node_id);
                            }
                        }
                        self.session.bump_records("pulse", &node_id, 1);
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id, error = %e, "pulse recv");
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn refresh_manifest_counts(&mut self) {
        for (kind, node, total, _file) in self.writer.topics() {
            if let Some(t) = self
                .session
                .manifest
                .topics
                .iter_mut()
                .find(|t| t.kind == kind && t.node == node)
            {
                t.records = total;
            }
        }
    }
}
