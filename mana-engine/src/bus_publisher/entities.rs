use mana_bus::payload::TrackedEntityMsg;
use mana_bus::Topic;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::JoinHandle;
use tracing::{debug, warn};

pub struct EntitiesPublisher {
    tx: Option<SyncSender<TrackedEntityMsg>>,
    handle: Option<JoinHandle<()>>,
}

impl EntitiesPublisher {
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<TrackedEntityMsg>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-entities".into())
            .spawn(move || {
                let node = match mana_bus::Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                let topic: Topic<TrackedEntityMsg> =
                    Topic::from_name(format!("mana/entities/{node_id}"));
                let Ok(publisher) = node.publisher(&topic) else {
                    warn!("entities publisher create failed");
                    return;
                };

                while let Ok(msg) = rx.recv() {
                    if let Err(e) = publisher.send(msg) {
                        warn!(error = %e, "entities publish failed");
                    }
                }
                debug!("entities publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-entities".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-entities".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    pub fn try_send(&self, msg: TrackedEntityMsg) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(msg) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("entities publisher channel closed");
                }
            }
        }
    }
}

impl Drop for EntitiesPublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
