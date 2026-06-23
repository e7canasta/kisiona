//! Multi-source combinator — N cameras, one pipeline, with reconnection.
//!
//! Each source is a factory closure that yields a [`FrameSource`]. Workers
//! run the source in a thread loop with automatic reconnection and
//! exponential backoff.  Each source writes to its own latest-frame slot
//! — no queueing, always the freshest frame.
//!
//! A pluggable [`SourceStrategy`] selects which source to serve next.
//! Graceful degradation: one dead camera never kills the pipeline.
//! Surviving cameras keep feeding frames.  Dead cameras retry in the
//! background and come back online automatically.

use crate::traits::{Frame, FrameSource};
use mana_core::ManaError;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Factory that creates a [`FrameSource`] on demand — once per connection
/// attempt.  Used by [`MultiSource`] to reconnect sources transparently.
pub type SourceFactory = Box<dyn Fn() -> Result<Box<dyn FrameSource>, ManaError> + Send>;

// ── Per-source slot ───────────────────────────────────────────────

/// Shared state between one source worker and the pipeline consumer.
struct SourceSlot {
    /// Source identifier from config.
    id: String,
    /// Latest decoded frame.  Worker overwrites; consumer clones on read.
    frame: Mutex<Option<Frame>>,
    /// Monotonic counter incremented each time the worker publishes a frame.
    generation: AtomicU64,
    /// Worker health state machine.
    state: Mutex<WorkerState>,
    /// Set to `false` when the worker exits (EOF, shutdown, panic, or fatal).
    alive: AtomicBool,
}

// ── Scheduling strategy ───────────────────────────────────────────

/// Pluggable scheduling strategy that determines which source to serve next
/// in a multi-source pipeline.
///
/// # Real-time guarantee
///
/// The pipeline always consumes the *latest* frame from the selected source
/// — there is no queueing.  If inference is slower than the camera rate,
/// intermediate frames are silently overwritten.
pub trait SourceStrategy: Send {
    /// Pick the index of the source to serve next.
    ///
    /// * `cycle` — monotonically increasing selection counter (wrapping).
    /// * `ready` — `ready[i]` is `true` if source `i` has published a frame
    ///   newer than what was last consumed.
    /// * `generations` — current generation counter per source.
    /// * `last_consumed` — generation at which each source was last served.
    ///
    /// Returns `None` when no source has a fresh frame.  The pipeline will
    /// block on the shared condvar until a worker publishes.
    fn select(
        &self,
        cycle: usize,
        ready: &[bool],
        generations: &[u64],
        last_consumed: &[u64],
    ) -> Option<usize>;

    /// Human-readable strategy name for logging.
    fn name(&self) -> &'static str;
}

/// Round-robin: cycles through sources in order, skipping those without
/// new frames.  Fair — every live source gets equal turns.
///
/// If the source at the current cycle position is not ready, the strategy
/// tries subsequent sources, wrapping around.  If none are ready, returns
/// `None` to let the pipeline sleep.
pub struct RoundRobin;

impl SourceStrategy for RoundRobin {
    fn select(
        &self,
        cycle: usize,
        ready: &[bool],
        _generations: &[u64],
        _last_consumed: &[u64],
    ) -> Option<usize> {
        let n = ready.len();
        for offset in 0..n {
            let idx = (cycle + offset) % n;
            if ready[idx] {
                return Some(idx);
            }
        }
        None
    }

    fn name(&self) -> &'static str {
        "round_robin"
    }
}

/// Selects the ready source whose latest frame has been waiting the longest
/// (largest generation gap since last consumed).  Minimises per-source
/// staleness — ideal when inference throughput is the bottleneck.
pub struct OldestFirst;

impl SourceStrategy for OldestFirst {
    fn select(
        &self,
        _cycle: usize,
        ready: &[bool],
        generations: &[u64],
        last_consumed: &[u64],
    ) -> Option<usize> {
        ready
            .iter()
            .enumerate()
            .filter(|(_, &r)| r)
            .max_by_key(|&(i, _)| {
                // Source with the largest generation gap is the most starved
                generations[i].saturating_sub(last_consumed[i])
            })
            .map(|(i, _)| i)
    }

    fn name(&self) -> &'static str {
        "oldest_first"
    }
}

// ── Health API ────────────────────────────────────────────────────

/// Per-source state exposed via the health API.
///
/// Snapshot taken atomically per source; individual fields may be
/// microseconds stale by the time they are read, which is acceptable
/// for an observability API.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SourceHealth {
    /// Source identifier from config.
    pub id: String,
    /// Human-readable state snapshot.
    pub state: String,
}

/// Internal state machine for a source worker.
#[derive(Debug, Clone)]
#[allow(dead_code)]
enum WorkerState {
    Starting,
    Connected,
    Reconnecting {
        attempt: u32,
        backoff_s: u64,
        last_error: String,
    },
    Exhausted(String),
}

// ── MultiSource ───────────────────────────────────────────────────

/// Multiplexes N independent [`FrameSource`] factories into a single
/// frame stream.  Each factory runs in its own OS thread with automatic
/// reconnection.
///
/// Unlike queue-based multiplexers, `MultiSource` uses per-source
/// latest-frame slots — the pipeline always processes the freshest
/// frame from the selected source.  Scheduling is controlled by a
/// pluggable [`SourceStrategy`].
pub struct MultiSource {
    slots: Vec<Arc<SourceSlot>>,
    /// Kept alive for thread lifetime management; never read directly.
    #[allow(dead_code)]
    handles: Vec<std::thread::JoinHandle<()>>,
    /// Mutex+Condvar pair: producers briefly lock before notifying so
    /// a notification is never delivered between the consumer's check
    /// and its `wait()` call.
    wake_lock: Arc<Mutex<()>>,
    wake_cvar: Arc<Condvar>,
    strategy: Box<dyn SourceStrategy>,
    cycle: usize,
    last_generations: Vec<u64>,
    /// Scratch buffer reused across `next_frame()` calls to avoid
    /// per-invocation heap allocation.
    ready: Vec<bool>,
    generations: Vec<u64>,
}

impl MultiSource {
    /// Build a multi-source from factory closures, their ids, and a
    /// scheduling strategy.
    ///
    /// Each factory is called once per connection attempt.
    /// Panics if `entries` is empty.
    pub fn new(entries: Vec<(String, SourceFactory)>, strategy: Box<dyn SourceStrategy>) -> Self {
        assert!(
            !entries.is_empty(),
            "MultiSource requires at least one source"
        );

        let n = entries.len();
        let wake_lock = Arc::new(Mutex::new(()));
        let wake_cvar = Arc::new(Condvar::new());
        let mut slots = Vec::with_capacity(n);
        let mut handles = Vec::with_capacity(n);

        for (id, factory) in entries {
            let slot = Arc::new(SourceSlot {
                id: id.clone(),
                frame: Mutex::new(None),
                generation: AtomicU64::new(0),
                state: Mutex::new(WorkerState::Starting),
                alive: AtomicBool::new(true),
            });
            slots.push(Arc::clone(&slot));

            let wl = Arc::clone(&wake_lock);
            let wc = Arc::clone(&wake_cvar);

            let handle = std::thread::Builder::new()
                .name(format!("mana-{}", id))
                .spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_worker(&id, factory, &slot, &wl, &wc);
                    }));
                    if result.is_err() {
                        tracing::error!(source_id = %id, "worker panicked");
                        slot.alive.store(false, Ordering::Release);
                        let _guard = wl.lock().unwrap();
                        wc.notify_one();
                    }
                })
                .expect("spawn source thread");

            handles.push(handle);
        }

        Self {
            last_generations: vec![0; n],
            ready: vec![false; n],
            generations: vec![0; n],
            slots,
            handles,
            wake_lock,
            wake_cvar,
            strategy,
            cycle: 0,
        }
    }

    /// Snapshot of per-source health.
    #[allow(dead_code)]
    pub fn health(&self) -> Vec<SourceHealth> {
        self.slots
            .iter()
            .map(|s| SourceHealth {
                id: s.id.clone(),
                state: format!("{:?}", *s.state.lock().unwrap()),
            })
            .collect()
    }
}

// ── Worker ────────────────────────────────────────────────────────

fn run_worker(
    id: &str,
    factory: Box<dyn Fn() -> Result<Box<dyn FrameSource>, ManaError> + Send>,
    slot: &SourceSlot,
    wake_lock: &Mutex<()>,
    wake_cvar: &Condvar,
) {
    let max_backoff = Duration::from_secs(60);
    let mut backoff = Duration::from_secs(1);

    'reconnect: loop {
        let mut source = match factory() {
            Ok(s) => {
                tracing::info!(source_id = %id, "connected");
                *slot.state.lock().unwrap() = WorkerState::Connected;
                backoff = Duration::from_secs(1);
                s
            }
            Err(e) => {
                tracing::error!(source_id = %id, error = %e, "connect failed, retry in {:.0}s", backoff.as_secs());
                *slot.state.lock().unwrap() = WorkerState::Reconnecting {
                    attempt: 0,
                    backoff_s: backoff.as_secs(),
                    last_error: e.to_string(),
                };
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(max_backoff);
                continue 'reconnect;
            }
        };

        let mut attempt: u32 = 0;
        loop {
            match source.next_frame() {
                Ok(Some(frame)) => {
                    let mut frame_guard = slot.frame.lock().unwrap();
                    *frame_guard = Some(frame);
                    slot.generation.fetch_add(1, Ordering::Release);
                    drop(frame_guard);
                    {
                        let _guard = wake_lock.lock().unwrap();
                        wake_cvar.notify_one();
                    }
                }
                Ok(None) => {
                    tracing::info!(source_id = %id, "source exhausted, worker exiting");
                    *slot.state.lock().unwrap() = WorkerState::Exhausted("EOF".into());
                    slot.alive.store(false, Ordering::Release);
                    {
                        let _guard = wake_lock.lock().unwrap();
                        wake_cvar.notify_one();
                    }
                    return;
                }
                Err(e) => {
                    attempt += 1;
                    tracing::error!(source_id = %id, attempt, error = %e, "source error, reconnecting in {:.0}s", backoff.as_secs());
                    *slot.state.lock().unwrap() = WorkerState::Reconnecting {
                        attempt,
                        backoff_s: backoff.as_secs(),
                        last_error: e.to_string(),
                    };
                    std::thread::sleep(backoff);
                    backoff = (backoff * 2).min(max_backoff);
                    continue 'reconnect;
                }
            }
        }
    }
}

// ── FrameSource impl ──────────────────────────────────────────────

impl FrameSource for MultiSource {
    fn next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
        let mut guard = self.wake_lock.lock().unwrap();
        loop {
            self.ready.clear();
            self.ready.extend(
                self.slots
                    .iter()
                    .zip(self.last_generations.iter())
                    .map(|(s, &lg)| s.generation.load(Ordering::Acquire) > lg),
            );

            self.generations.clear();
            self.generations.extend(
                self.slots
                    .iter()
                    .map(|s| s.generation.load(Ordering::Acquire)),
            );

            if let Some(idx) = self.strategy.select(
                self.cycle,
                &self.ready,
                &self.generations,
                &self.last_generations,
            ) {
                drop(guard);

                let slot = &self.slots[idx];
                let frame_guard = slot.frame.lock().unwrap();
                if let Some(ref frame) = *frame_guard {
                    let gen = slot.generation.load(Ordering::Acquire);
                    self.last_generations[idx] = gen;
                    self.cycle = self.cycle.wrapping_add(1);
                    return Ok(Some(frame.clone()));
                }

                guard = self.wake_lock.lock().unwrap();
                continue;
            }

            if !self.slots.iter().any(|s| s.alive.load(Ordering::Acquire)) {
                return Ok(None);
            }

            guard = self.wake_cvar.wait(guard).unwrap();
        }
    }

    fn try_next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
        let guard = self.wake_lock.lock().unwrap();

        self.ready.clear();
        self.ready.extend(
            self.slots
                .iter()
                .zip(self.last_generations.iter())
                .map(|(s, &lg)| s.generation.load(Ordering::Acquire) > lg),
        );

        self.generations.clear();
        self.generations.extend(
            self.slots
                .iter()
                .map(|s| s.generation.load(Ordering::Acquire)),
        );

        if let Some(idx) = self.strategy.select(
            self.cycle,
            &self.ready,
            &self.generations,
            &self.last_generations,
        ) {
            drop(guard);

            let slot = &self.slots[idx];
            let frame_guard = slot.frame.lock().unwrap();
            if let Some(ref frame) = *frame_guard {
                let gen = slot.generation.load(Ordering::Acquire);
                self.last_generations[idx] = gen;
                self.cycle = self.cycle.wrapping_add(1);
                return Ok(Some(frame.clone()));
            }
        }

        Ok(None)
    }
}

// ── Tests ─────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::FrameMeta;
    use image::DynamicImage;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn dummy_image() -> Arc<DynamicImage> {
        Arc::new(DynamicImage::new_rgb8(4, 4))
    }

    fn dummy_meta(source_id: &str, idx: u32) -> FrameMeta {
        FrameMeta {
            path: format!("mock://{source_id}"),
            index: idx,
            total_frames: None,
            fps: None,
            source_id: Some(mana_core::SourceId::new(source_id)),
            captured_at: None,
        }
    }

    struct MockSource {
        id: String,
        total: u32,
        counter: u32,
        fail_after: Option<u32>,
    }

    impl MockSource {
        fn new(id: &str, total: u32) -> Self {
            Self {
                id: id.into(),
                total,
                counter: 0,
                fail_after: None,
            }
        }

        fn with_fail_after(mut self, n: u32) -> Self {
            self.fail_after = Some(n);
            self
        }
    }

    impl FrameSource for MockSource {
        fn next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
            if let Some(fail_at) = self.fail_after {
                if self.counter >= fail_at {
                    return Err(ManaError::config("simulated disconnection"));
                }
            }
            if self.counter >= self.total {
                return Ok(None);
            }
            let idx = self.counter;
            self.counter += 1;
            std::thread::sleep(Duration::from_millis(5));
            Ok(Some(Frame {
                image: dummy_image(),
                meta: dummy_meta(&self.id, idx),
            }))
        }
    }

    fn drain(source: &mut dyn FrameSource) -> Result<Vec<Frame>, ManaError> {
        let mut frames = Vec::new();
        loop {
            match source.next_frame()? {
                Some(f) => frames.push(f),
                None => return Ok(frames),
            }
        }
    }

    #[test]
    fn two_sources_all_frames_arrive() {
        let mut multi = MultiSource::new(
            vec![
                (
                    "a".into(),
                    Box::new(|| Ok(Box::new(MockSource::new("a", 3)))),
                ),
                (
                    "b".into(),
                    Box::new(|| Ok(Box::new(MockSource::new("b", 5)))),
                ),
            ],
            Box::new(RoundRobin),
        );

        let frames = drain(&mut multi).unwrap();
        assert_eq!(frames.len(), 8);

        let a_count = frames
            .iter()
            .filter(|f| f.meta.source_id.as_deref() == Some("a"))
            .count();
        let b_count = frames
            .iter()
            .filter(|f| f.meta.source_id.as_deref() == Some("b"))
            .count();
        assert_eq!(a_count, 3);
        assert_eq!(b_count, 5);
    }

    #[test]
    fn three_sources_ordering_is_fair() {
        let mut multi = MultiSource::new(
            vec![
                (
                    "x".into(),
                    Box::new(|| Ok(Box::new(MockSource::new("x", 2)))),
                ),
                (
                    "y".into(),
                    Box::new(|| Ok(Box::new(MockSource::new("y", 3)))),
                ),
                (
                    "z".into(),
                    Box::new(|| Ok(Box::new(MockSource::new("z", 4)))),
                ),
            ],
            Box::new(RoundRobin),
        );

        let frames = drain(&mut multi).unwrap();
        assert_eq!(frames.len(), 9);

        let counts: std::collections::HashMap<&str, usize> = frames
            .iter()
            .filter_map(|f| f.meta.source_id.as_deref())
            .fold(std::collections::HashMap::new(), |mut m, id| {
                *m.entry(id).or_default() += 1;
                m
            });
        assert_eq!(counts["x"], 2);
        assert_eq!(counts["y"], 3);
        assert_eq!(counts["z"], 4);
    }

    #[test]
    fn reconnection_after_error() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);

        let factory = move || {
            let n = calls_clone.fetch_add(1, AtomicOrdering::SeqCst);
            if n == 0 {
                Ok(Box::new(MockSource::new("rc", 10).with_fail_after(2)) as Box<dyn FrameSource>)
            } else {
                Ok(Box::new(MockSource::new("rc", 3)) as Box<dyn FrameSource>)
            }
        };

        let mut multi =
            MultiSource::new(vec![("rc".into(), Box::new(factory))], Box::new(RoundRobin));

        let frames = drain(&mut multi).unwrap();
        assert!(
            frames.len() >= 5,
            "expected ≥ 5 frames, got {}",
            frames.len()
        );

        assert!(calls.load(AtomicOrdering::SeqCst) >= 2);
    }

    #[test]
    fn health_reports_initial_state() {
        let multi = MultiSource::new(
            vec![(
                "h1".into(),
                Box::new(|| Ok(Box::new(MockSource::new("h1", 1)))),
            )],
            Box::new(RoundRobin),
        );

        let health = multi.health();
        assert_eq!(health.len(), 1);
        assert_eq!(health[0].id, "h1");
        assert!(health[0].state.contains("Connected") || health[0].state.contains("Starting"));
    }
}
