//! Periodic snapshot publisher.
//!
//! Spawns a dedicated thread that takes a snapshot every `interval` and
//! pushes it to a bus publisher.  Drop joins the thread cleanly.

#[cfg(feature = "bus")]
mod with_bus {
    use crate::observatory::current;
    use crate::snapshot::take_snapshot;
    use mana_bus::payload::PulseSnapshotMsg;
    use mana_bus::{Node, Topic};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread::JoinHandle;
    use std::time::Duration;
    use tracing::warn;

    /// Background snapshot publisher.  Lives as long as the handle.
    pub struct SnapshotTicker {
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl SnapshotTicker {
        /// Spawn a ticker publishing every `interval` to
        /// `mana/pulse/{node_id}`.
        ///
        /// The publisher itself is constructed inside the worker thread
        /// because iceoryx2's `Publisher` isn't `Sync`.  Construction
        /// errors surface synchronously via a one-shot channel.
        pub fn start(interval: Duration) -> Result<Self, mana_bus::ManaBusError> {
            let obs = current();
            let node_id = obs.node_id().to_string();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_t = stop.clone();
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

            let handle = std::thread::Builder::new()
                .name("mana-pulse-ticker".into())
                .spawn(move || {
                    let node = match Node::current() {
                        Ok(n) => n,
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    };
                    let topic: Topic<PulseSnapshotMsg> = Topic::pulse(&node_id);
                    let publisher = match node.publisher(&topic) {
                        Ok(p) => p,
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    };
                    let _ = tx.send(Ok(()));

                    while !stop_t.load(Ordering::Relaxed) {
                        let snap = take_snapshot(&current());
                        if let Err(e) = publisher.send(snap) {
                            warn!(error = %e, "pulse publish failed");
                        }
                        std::thread::sleep(interval);
                    }
                })
                .map_err(|e| {
                    mana_bus::ManaBusError::PublisherCreate(
                        "mana-pulse-ticker".into(),
                        e.to_string(),
                    )
                })?;

            // Surface publisher-construction failure synchronously.
            match rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    return Err(mana_bus::ManaBusError::PublisherCreate(
                        "mana-pulse-ticker".into(),
                        "worker died before signalling".into(),
                    ));
                }
            }

            Ok(Self {
                stop,
                handle: Some(handle),
            })
        }
    }

    impl Drop for SnapshotTicker {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[cfg(feature = "bus")]
pub use with_bus::SnapshotTicker;
