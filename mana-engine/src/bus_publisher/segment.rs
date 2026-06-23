use mana_bus::payload::SegmentMsg;
use mana_bus::Topic;

/// Async segment publisher. Drop joins the worker.
pub struct SegmentPublisher(super::worker::TopicWorker<SegmentMsg>);

impl SegmentPublisher {
    /// Spawn a publisher for `mana/segments/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        Ok(Self(super::worker::TopicWorker::start(
            "mana-bus-segments",
            node_id,
            capacity,
            Topic::segments,
            "segments",
        )?))
    }

    /// Best-effort submit. Full queues drop messages without blocking inference.
    pub fn try_send(&self, msg: SegmentMsg) {
        self.0.try_send(msg);
    }
}
