use mana_bus::payload::PoseMsg;
use mana_bus::Topic;

/// Async pose publisher. Drop joins the worker.
pub struct PosePublisher(super::worker::TopicWorker<PoseMsg>);

impl PosePublisher {
    /// Spawn a publisher for `mana/poses/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        Ok(Self(super::worker::TopicWorker::start(
            "mana-bus-poses",
            node_id,
            capacity,
            Topic::poses,
            "poses",
        )?))
    }

    /// Best-effort submit. Full queues drop messages without blocking inference.
    pub fn try_send(&self, msg: PoseMsg) {
        self.0.try_send(msg);
    }
}
