use mana_bus::{Node, Topic};
use std::fmt::Debug;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::JoinHandle;
use tracing::{debug, warn};

/// Background worker that owns a single-topic iceoryx2 publisher.
#[allow(dead_code)]
pub(super) struct TopicWorker<T: Default + Debug + Copy + Send + 'static> {
    tx: Option<SyncSender<T>>,
    handle: Option<JoinHandle<()>>,
}

impl<T: Default + Debug + Copy + Send + 'static> TopicWorker<T> {
    #[allow(dead_code)]
    pub fn start(
        thread_name: &'static str,
        node_id: String,
        capacity: usize,
        make_topic: fn(&str) -> Topic<T>,
        failure_label: &'static str,
    ) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<T>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(node) => node,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let topic = make_topic(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(publisher) => publisher,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                while let Ok(msg) = rx.recv() {
                    if let Err(error) = publisher.send(msg) {
                        warn!(%error, "{failure_label} publish failed");
                    }
                }
                debug!("{failure_label} publisher worker exiting");
            })
            .map_err(|error| {
                mana_bus::ManaBusError::PublisherCreate(thread_name.into(), error.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                thread_name.into(),
                "worker died before signalling".into(),
            )),
        }
    }

    #[allow(dead_code)]
    pub fn try_send(&self, msg: T) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(msg) {
                Ok(()) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("publisher channel closed");
                }
            }
        }
    }
}

impl<T: Default + Debug + Copy + Send + 'static> Drop for TopicWorker<T> {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
