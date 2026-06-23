//! Recorder configuration — sane defaults + optional TOML override.

use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Top-level config under `[recorder]`.
#[derive(Debug, Clone, Deserialize)]
pub struct RecorderConfig {
    /// Top-level recorder block.
    #[serde(default)]
    pub recorder: RecorderGlobal,
}

/// Recorder parameters.
#[derive(Debug, Clone, Deserialize)]
pub struct RecorderGlobal {
    /// Parent directory under which session folders are created.
    #[serde(default = "default_output_dir")]
    pub output_dir: PathBuf,

    /// Optional human-readable label appended to the session folder
    /// name (`<utc-stamp>_<label>`).
    #[serde(default)]
    pub label: Option<String>,

    /// How often to re-poll iceoryx2 discovery for new / gone nodes.
    #[serde(default = "default_discovery_interval_ms")]
    pub discovery_interval_ms: u64,

    /// How often the main loop drains subscribers between discovery polls.
    #[serde(default = "default_drain_interval_ms")]
    pub drain_interval_ms: u64,

    /// `BufWriter` capacity per topic file.
    #[serde(default = "default_buffer_bytes")]
    pub buffer_bytes: usize,

    /// Flush every N records.  Set to 0 to flush only on drop.
    #[serde(default = "default_flush_every_n")]
    pub flush_every_n: u64,

    /// Skip events whose source matches this list — used to avoid
    /// recording the recorder's own events when a `mana-events`
    /// reporter is added later.
    #[serde(default)]
    pub skip_event_sources: Vec<String>,

    /// Whitelist of kinds to record.  Empty = `events`+`detections`+`pulse`.
    #[serde(default)]
    pub kinds: Vec<String>,

    /// Publish the recorder's own lifecycle events on
    /// `mana/events/<reporter_node_id>`.  Default `recorder`.  The
    /// recorder auto-adds this id to `skip_event_sources` to avoid
    /// recording its own messages.
    #[serde(default = "default_reporter_node_id")]
    pub reporter_node_id: String,

    /// Disable the embedded reporter — recorder will not publish any
    /// events of its own.  Useful in tests.
    #[serde(default)]
    pub disable_reporter: bool,
}

impl Default for RecorderGlobal {
    fn default() -> Self {
        Self {
            output_dir: default_output_dir(),
            label: None,
            discovery_interval_ms: default_discovery_interval_ms(),
            drain_interval_ms: default_drain_interval_ms(),
            buffer_bytes: default_buffer_bytes(),
            flush_every_n: default_flush_every_n(),
            skip_event_sources: Vec::new(),
            kinds: Vec::new(),
            reporter_node_id: default_reporter_node_id(),
            disable_reporter: false,
        }
    }
}

impl Default for RecorderConfig {
    fn default() -> Self {
        Self {
            recorder: RecorderGlobal::default(),
        }
    }
}

impl RecorderConfig {
    /// Parse a config from a TOML file on disk.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(&path).map_err(ConfigError::Io)?;
        Self::from_toml(&text)
    }

    /// Parse a config from a TOML string.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        toml::from_str(text).map_err(ConfigError::Parse)
    }

    /// Effective list of kinds to subscribe — defaults when empty.
    pub fn effective_kinds(&self) -> Vec<&str> {
        if self.recorder.kinds.is_empty() {
            vec!["events", "detections", "pulse"]
        } else {
            self.recorder.kinds.iter().map(String::as_str).collect()
        }
    }
}

/// Failure modes when loading a config.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Failed to read the file.
    #[error("io: {0}")]
    Io(#[source] std::io::Error),
    /// Failed to parse the TOML body.
    #[error("parse: {0}")]
    Parse(#[source] toml::de::Error),
}

fn default_output_dir() -> PathBuf {
    PathBuf::from("recordings")
}
fn default_discovery_interval_ms() -> u64 {
    1000
}
fn default_drain_interval_ms() -> u64 {
    50
}
fn default_buffer_bytes() -> usize {
    64 * 1024
}
fn default_flush_every_n() -> u64 {
    64
}
fn default_reporter_node_id() -> String {
    "recorder".to_string()
}
