//! Critical event payload.

use super::{read_str, truncate_into};

/// Fixed length of the source field (`"inference"`, `"decode"`, …).
pub const EVENT_SOURCE_LEN: usize = 32;
/// Fixed length of the human-readable message.
pub const EVENT_MSG_LEN: usize = 192;

/// Severity level for events.  Matches the conventional log levels.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EventLevel {
    /// Informational.
    #[default]
    Info = 0,
    /// Something looked wrong but the system continued.
    Warn = 1,
    /// A stage failed; the frame may be lost.
    Error = 2,
    /// The process is about to die or restart.
    Fatal = 3,
}

/// A critical event published on the `mana/events/{node}` topic.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CriticalEventMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Severity (see [`EventLevel`]).  Stored as `u8` to keep `repr(C)`.
    pub level: u8,
    /// Padding for alignment.
    pub _pad: [u8; 3],
    /// Nanoseconds since the unix epoch.
    pub timestamp_ns: u64,
    /// Origin (subsystem) — truncated to [`EVENT_SOURCE_LEN`].
    pub source: [u8; EVENT_SOURCE_LEN],
    /// Free-form message — truncated to [`EVENT_MSG_LEN`].
    pub message: [u8; EVENT_MSG_LEN],
}

impl Default for CriticalEventMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            level: EventLevel::Info as u8,
            _pad: [0; 3],
            timestamp_ns: 0,
            source: [0; EVENT_SOURCE_LEN],
            message: [0; EVENT_MSG_LEN],
        }
    }
}

impl CriticalEventMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Build a new event with the current timestamp.
    pub fn new(level: EventLevel, source: &str, message: &str) -> Self {
        let mut msg = Self {
            schema_version: Self::SCHEMA_VERSION,
            level: level as u8,
            _pad: [0; 3],
            timestamp_ns: now_ns(),
            source: [0; EVENT_SOURCE_LEN],
            message: [0; EVENT_MSG_LEN],
        };
        truncate_into(source, &mut msg.source);
        truncate_into(message, &mut msg.message);
        msg
    }

    /// Convenience: a single info event.
    pub fn info(source: &str, message: &str) -> Self {
        Self::new(EventLevel::Info, source, message)
    }

    /// Convenience: a warning event.
    pub fn warn(source: &str, message: &str) -> Self {
        Self::new(EventLevel::Warn, source, message)
    }

    /// Convenience: an error event.
    pub fn error(source: &str, message: &str) -> Self {
        Self::new(EventLevel::Error, source, message)
    }

    /// Read the source string.
    pub fn source_str(&self) -> &str {
        read_str(&self.source)
    }

    /// Read the message string.
    pub fn message_str(&self) -> &str {
        read_str(&self.message)
    }
}

fn now_ns() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}
