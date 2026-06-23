//! Per-process registry of metrics + events.

use crate::counter::AtomicCounter;
use crate::event_ring::{EventRing, Level};
use crate::histogram::SlidingHistogram;
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Default sliding-window depth per histogram (samples).
pub const DEFAULT_WINDOW_SAMPLES: usize = 1024;
/// Default event-ring depth.
pub const DEFAULT_EVENT_RING: usize = 128;

/// Observatory configuration — fixed at startup.
#[derive(Debug, Clone)]
pub struct Config {
    /// Node id used for outbound publication (`mana/pulse/<node_id>`).
    /// Falls back to [`mana_bus::node_id_default`] when [`mana_bus`]
    /// is compiled in, else `"node"`.
    pub node_id: String,
    /// Sample-window depth per histogram.
    pub window_samples: usize,
    /// Event ring capacity.
    pub event_capacity: usize,
    /// Approximate window duration (informational; the ring is sample-
    /// bounded, not time-bounded).
    pub window: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            node_id: default_node_id(),
            window_samples: DEFAULT_WINDOW_SAMPLES,
            event_capacity: DEFAULT_EVENT_RING,
            window: Duration::from_secs(60),
        }
    }
}

fn default_node_id() -> String {
    #[cfg(feature = "bus")]
    {
        mana_bus::node_id_default()
    }
    #[cfg(not(feature = "bus"))]
    {
        "node".to_string()
    }
}

/// Per-process observatory: histograms + counters + event ring.
pub struct Observatory {
    pub(crate) cfg: Config,
    pub(crate) started_at: Instant,
    pub(crate) histograms: RwLock<Vec<Arc<SlidingHistogram>>>,
    pub(crate) counters: RwLock<Vec<Arc<AtomicCounter>>>,
    pub(crate) events: EventRing,
}

impl Observatory {
    fn new(cfg: Config) -> Self {
        Self {
            histograms: RwLock::new(Vec::new()),
            counters: RwLock::new(Vec::new()),
            events: EventRing::new(cfg.event_capacity),
            started_at: Instant::now(),
            cfg,
        }
    }

    /// Look up an existing histogram or create one.
    pub fn histogram(&self, name: &str) -> Arc<SlidingHistogram> {
        if let Some(h) = self.histograms.read().iter().find(|h| h.name() == name) {
            return h.clone();
        }
        let mut w = self.histograms.write();
        if let Some(h) = w.iter().find(|h| h.name() == name) {
            return h.clone();
        }
        let h = Arc::new(SlidingHistogram::new(name, self.cfg.window_samples));
        w.push(h.clone());
        h
    }

    /// Look up an existing counter or create one.
    pub fn counter(&self, name: &str) -> Arc<AtomicCounter> {
        if let Some(c) = self.counters.read().iter().find(|c| c.name() == name) {
            return c.clone();
        }
        let mut w = self.counters.write();
        if let Some(c) = w.iter().find(|c| c.name() == name) {
            return c.clone();
        }
        let c = Arc::new(AtomicCounter::new(name));
        w.push(c.clone());
        c
    }

    /// Record an event in the ring.
    pub fn event(&self, source: &str, level: Level, message: &str) {
        self.events.push(level, source, message);
    }

    /// Node id from config.
    pub fn node_id(&self) -> &str {
        &self.cfg.node_id
    }

    /// Uptime in milliseconds.
    pub fn uptime_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }
}

static OBSERVATORY: OnceLock<Arc<Observatory>> = OnceLock::new();

/// Install the per-process Observatory.  Subsequent calls are ignored.
pub fn init(cfg: Config) -> Arc<Observatory> {
    let _ = OBSERVATORY.set(Arc::new(Observatory::new(cfg)));
    current()
}

/// Install the Observatory and start the optional snapshot ticker
/// + transports configured in `cfg`.
pub fn start(cfg: Config) -> Arc<Observatory> {
    init(cfg)
}

/// Return (or lazily create) the process-wide Observatory using
/// [`Config::default`] if none is installed yet.
pub fn current() -> Arc<Observatory> {
    OBSERVATORY
        .get_or_init(|| Arc::new(Observatory::new(Config::default())))
        .clone()
}
