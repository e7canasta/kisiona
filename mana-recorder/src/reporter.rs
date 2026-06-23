//! Publishes the recorder's own lifecycle events on
//! `mana/events/<reporter_node_id>` so downstream tools (a second
//! recorder, an HMI, a supervisor) can audit when sessions start, what
//! topics they pick up, and how they finish.

use mana_bus::payload::CriticalEventMsg;
use mana_bus::{ManaBusError, Node, Publisher, Topic};

/// Thin wrapper holding the events publisher.
pub struct Reporter {
    publisher: Publisher<CriticalEventMsg>,
    node_id: String,
}

impl Reporter {
    /// Open `mana/events/<node_id>`.
    pub fn new(node: &Node, node_id: &str) -> Result<Self, ManaBusError> {
        let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
        let publisher = node.publisher(&topic)?;
        Ok(Self {
            publisher,
            node_id: node_id.to_string(),
        })
    }

    /// `info session started: <dir>`.
    pub fn report_session_started(&self, session_dir: &str) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::info(
            "recorder",
            &format!("session started: {session_dir}"),
        );
        self.publisher.send(msg)
    }

    /// `info recording <kind> <node>` — once per topic, on first write.
    pub fn report_first_write(&self, kind: &str, node: &str) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::info(
            "recorder",
            &format!("recording {kind} {node}"),
        );
        self.publisher.send(msg)
    }

    /// `info session closed: <dir> topics=<n> records=<m>`.
    pub fn report_session_closed(
        &self,
        session_dir: &str,
        topics: usize,
        records: u64,
    ) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::info(
            "recorder",
            &format!(
                "session closed: {session_dir} topics={topics} records={records}"
            ),
        );
        self.publisher.send(msg)
    }

    /// The node id under which we publish.
    pub fn node_id(&self) -> &str {
        &self.node_id
    }
}
