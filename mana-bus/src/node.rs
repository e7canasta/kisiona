//! Per-process iceoryx2 node — singleton lifecycle wrapper.

use crate::error::ManaBusError;
use crate::publisher::Publisher;
use crate::subscriber::Subscriber;
use crate::topic::Topic;
use core::fmt::Debug;
use iceoryx2::prelude::*;
use std::sync::{Arc, OnceLock};

/// Resolve the canonical node identifier for this process.
///
/// Order of precedence:
/// 1. `MANA_NODE_ID` env variable
/// 2. `{hostname}-{pid}` fallback
pub fn node_id_default() -> String {
    if let Ok(id) = std::env::var("MANA_NODE_ID") {
        if !id.is_empty() {
            return id;
        }
    }
    let host = std::env::var("HOSTNAME")
        .ok()
        .or_else(|| {
            std::fs::read_to_string("/etc/hostname")
                .ok()
                .map(|s| s.trim().to_string())
        })
        .unwrap_or_else(|| "host".to_string());
    let pid = std::process::id();
    format!("{host}-{pid}")
}

type IoxNode = iceoryx2::node::Node<ipc::Service>;

/// A handle to the per-process iceoryx2 node.
///
/// All publishers and subscribers on the bus share a single node so the
/// SHM machinery is bootstrapped once.  Cloneable — internally `Arc`.
#[derive(Clone)]
pub struct Node {
    inner: Arc<IoxNode>,
}

static NODE: OnceLock<Node> = OnceLock::new();

impl Node {
    /// Return the shared node for this process, creating it on first call.
    pub fn current() -> Result<Self, ManaBusError> {
        if let Some(n) = NODE.get() {
            return Ok(n.clone());
        }

        let built = NodeBuilder::new()
            .create::<ipc::Service>()
            .map_err(|e| ManaBusError::NodeCreate(e.to_string()))?;
        let node = Node {
            inner: Arc::new(built),
        };
        let _ = NODE.set(node.clone());
        Ok(NODE.get().cloned().unwrap_or(node))
    }

    /// Create a publisher port for `topic`.
    pub fn publisher<T>(&self, topic: &Topic<T>) -> Result<Publisher<T>, ManaBusError>
    where
        T: Default + Debug + Copy + 'static,
    {
        let service_name: ServiceName = topic.name().try_into().map_err(|e| {
            ManaBusError::InvalidServiceName(topic.name().to_string(), format!("{e:?}"))
        })?;

        let service = self
            .inner
            .service_builder(&service_name)
            .publish_subscribe::<T>()
            .subscriber_max_borrowed_samples(32)
            .open_or_create()
            .map_err(|e| ManaBusError::ServiceOpen {
                name: topic.name().to_string(),
                reason: e.to_string(),
            })?;

        let pubsh = service
            .publisher_builder()
            .create()
            .map_err(|e| ManaBusError::PublisherCreate(topic.name().to_string(), e.to_string()))?;

        Ok(Publisher::new(pubsh))
    }

    /// Create a subscriber port for `topic`.
    /// Accepts the service with whatever capacity already exists
    /// (does not set `subscriber_max_borrowed_samples`), so services
    /// created by older binaries with capacity 2 remain compatible.
    pub fn subscriber<T>(&self, topic: &Topic<T>) -> Result<Subscriber<T>, ManaBusError>
    where
        T: Default + Debug + Copy + 'static,
    {
        let service_name: ServiceName = topic.name().try_into().map_err(|e| {
            ManaBusError::InvalidServiceName(topic.name().to_string(), format!("{e:?}"))
        })?;

        let service = self
            .inner
            .service_builder(&service_name)
            .publish_subscribe::<T>()
            .open_or_create()
            .map_err(|e| ManaBusError::ServiceOpen {
                name: topic.name().to_string(),
                reason: e.to_string(),
            })?;

        let sub = service
            .subscriber_builder()
            .create()
            .map_err(|e| ManaBusError::SubscriberCreate(topic.name().to_string(), e.to_string()))?;

        Ok(Subscriber::new(sub))
    }
}
