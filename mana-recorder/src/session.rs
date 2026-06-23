//! Session = one recording on disk.
//!
//! Layout:
//!
//! ```text
//! <output_dir>/<utc-stamp>[_<label>]/
//!     manifest.toml
//!     <kind>_<node>.jsonl
//! ```
//!
//! The manifest is written once on session open and rewritten on
//! `Session::close()` with the final wall-clock end time and the list
//! of files recorded.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Manifest written at the root of a session directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// Wire format version of the manifest itself.
    #[serde(default = "default_version")]
    pub version: u32,
    /// UTC start time (RFC 3339).
    pub started_at: DateTime<Utc>,
    /// UTC end time (RFC 3339).  Only populated on `close`.
    pub ended_at: Option<DateTime<Utc>>,
    /// Human-readable label, when one was provided.
    pub label: Option<String>,
    /// Hostname of the recording box (best-effort).
    pub host: String,
    /// One entry per `(kind, node)` pair written.
    #[serde(default)]
    pub topics: Vec<TopicEntry>,
}

/// One recorded topic file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopicEntry {
    /// `events` / `detections` / `pulse` / …
    pub kind: String,
    /// Originating `node_id`.
    pub node: String,
    /// File path relative to the session directory.
    pub file: String,
    /// Number of records appended (best-effort, updated on close).
    #[serde(default)]
    pub records: u64,
}

impl Manifest {
    /// Build a fresh manifest with the start time set to *now*.
    pub fn new(label: Option<String>) -> Self {
        let host = std::env::var("HOSTNAME")
            .ok()
            .or_else(|| {
                std::fs::read_to_string("/etc/hostname")
                    .ok()
                    .map(|s| s.trim().to_string())
            })
            .unwrap_or_else(|| "host".into());
        Self {
            version: 1,
            started_at: Utc::now(),
            ended_at: None,
            label,
            host,
            topics: Vec::new(),
        }
    }

    /// Serialize to TOML.
    pub fn to_toml(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    /// Parse from TOML.
    pub fn from_toml(text: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(text)
    }

    /// Read a manifest from a directory containing `manifest.toml`.
    pub fn read<P: AsRef<Path>>(dir: P) -> Result<Self, SessionError> {
        let path = dir.as_ref().join("manifest.toml");
        let text = std::fs::read_to_string(&path).map_err(SessionError::Io)?;
        Self::from_toml(&text).map_err(SessionError::ParseManifest)
    }
}

/// A live, append-only recording session on disk.
pub struct Session {
    /// Root directory of this session.
    pub dir: PathBuf,
    /// In-memory manifest — flushed on `close()`.
    pub manifest: Manifest,
}

impl Session {
    /// Create a new session directory under `output_dir`, named
    /// `<utc-stamp>[_<label>]`.  Writes a stub `manifest.toml` so the
    /// directory is immediately recognisable as a session.
    pub fn create<P: AsRef<Path>>(
        output_dir: P,
        label: Option<&str>,
    ) -> Result<Self, SessionError> {
        std::fs::create_dir_all(&output_dir).map_err(SessionError::Io)?;
        let manifest = Manifest::new(label.map(str::to_string));
        let stamp = manifest.started_at.format("%Y%m%dT%H%M%SZ").to_string();
        let dirname = match label {
            Some(l) if !l.is_empty() => format!("{stamp}_{l}"),
            _ => stamp,
        };
        let dir = output_dir.as_ref().join(dirname);
        std::fs::create_dir_all(&dir).map_err(SessionError::Io)?;
        let me = Self { dir, manifest };
        me.write_manifest()?;
        Ok(me)
    }

    /// Register a `(kind, node)` pair so it shows up in the manifest.
    /// Idempotent — duplicate registrations are merged.
    pub fn register_topic(&mut self, kind: &str, node: &str, file: &str) {
        if !self
            .manifest
            .topics
            .iter()
            .any(|t| t.kind == kind && t.node == node)
        {
            self.manifest.topics.push(TopicEntry {
                kind: kind.into(),
                node: node.into(),
                file: file.into(),
                records: 0,
            });
        }
    }

    /// Bump the record count for a `(kind, node)` topic.
    pub fn bump_records(&mut self, kind: &str, node: &str, delta: u64) {
        if let Some(t) = self
            .manifest
            .topics
            .iter_mut()
            .find(|t| t.kind == kind && t.node == node)
        {
            t.records += delta;
        }
    }

    /// Finalise the manifest and write it to disk.
    pub fn close(&mut self) -> Result<(), SessionError> {
        self.manifest.ended_at = Some(Utc::now());
        self.write_manifest()
    }

    fn write_manifest(&self) -> Result<(), SessionError> {
        let text = self
            .manifest
            .to_toml()
            .map_err(SessionError::SerialiseManifest)?;
        std::fs::write(self.dir.join("manifest.toml"), text).map_err(SessionError::Io)?;
        Ok(())
    }
}

/// Session-level failure modes.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// Filesystem error.
    #[error("io: {0}")]
    Io(#[source] std::io::Error),
    /// Failed to parse `manifest.toml`.
    #[error("manifest parse: {0}")]
    ParseManifest(#[source] toml::de::Error),
    /// Failed to serialise the manifest.
    #[error("manifest write: {0}")]
    SerialiseManifest(#[source] toml::ser::Error),
}

fn default_version() -> u32 {
    1
}
