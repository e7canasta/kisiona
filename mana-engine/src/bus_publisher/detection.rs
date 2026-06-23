use mana_bus::payload::DetectionMsg;
use mana_bus::{Node, Topic};
use std::collections::HashMap;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::JoinHandle;
use tracing::{debug, warn};

/// Async detection-publisher.  Drop joins the worker.
pub struct DetectionPublisher {
    tx: Option<SyncSender<DetectionJob>>,
    handle: Option<JoinHandle<()>>,
}

struct DetectionJob {
    source_id: Option<String>,
    msg: DetectionMsg,
}

impl DetectionPublisher {
    /// Spawn a worker that publishes to detection topics for `node_id`.
    ///
    /// Jobs with no source id go to `mana/detections/{node_id}`. Jobs with a
    /// source id go to `mana/detections/{node_id}/{source_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<DetectionJob>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-detections".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                let mut publishers: HashMap<String, mana_bus::Publisher<DetectionMsg>> =
                    HashMap::new();

                while let Ok(job) = rx.recv() {
                    let topic = detection_topic(&node_id, job.source_id.as_deref());
                    let topic_name = topic.name().to_owned();
                    if !publishers.contains_key(&topic_name) {
                        match node.publisher(&topic) {
                            Ok(publisher) => {
                                publishers.insert(topic_name.clone(), publisher);
                            }
                            Err(e) => {
                                warn!(topic = %topic_name, error = %e, "detections publisher create failed");
                                continue;
                            }
                        }
                    }

                    let Some(publisher) = publishers.get(&topic_name) else {
                        continue;
                    };
                    if let Err(e) = publisher.send(job.msg) {
                        warn!(topic = %topic_name, error = %e, "detections publish failed");
                    }
                }
                debug!("detection publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-detections".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-detections".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit.  Drops the message if the worker queue is
    /// full instead of blocking — detection publishing must not back-
    /// pressure the inference path.
    pub fn try_send(&self, msg: DetectionMsg) {
        self.try_send_for_source(None, msg);
    }

    /// Best-effort submit with optional per-source routing.
    ///
    /// A `source_id` routes to `mana/detections/{node_id}/{source_id}`. `None`
    /// routes to the legacy `mana/detections/{node_id}` topic. Empty or
    /// slash-containing ids are treated as absent so invalid config cannot
    /// create undiscoverable topics.
    pub fn try_send_for_source(&self, source_id: Option<&str>, msg: DetectionMsg) {
        let source_id = match source_id {
            Some("") => None,
            Some(id) if id.contains('/') => {
                warn!(source_id = %id, "invalid detection source_id; publishing on node topic");
                None
            }
            Some(id) => Some(id.to_owned()),
            None => None,
        };
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(DetectionJob { source_id, msg }) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("detection publisher channel closed");
                }
            }
        }
    }
}

fn detection_topic(node_id: &str, source_id: Option<&str>) -> Topic<DetectionMsg> {
    match source_id {
        Some(source_id) => Topic::detections_for_source(node_id, source_id),
        None => Topic::detections(node_id),
    }
}

impl Drop for DetectionPublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
