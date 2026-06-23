//! Buffered JSONL writers — one file handle per `(kind, node)`.
//!
//! Handles are opened lazily on first write, then reused.  A
//! `flush_every_n` knob bounds the data loss window on crash without
//! paying for a flush per record.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Failure modes when writing JSONL.
#[derive(Debug, thiserror::Error)]
pub enum WriterError {
    /// Filesystem error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// Failed to serialise the record to JSON.
    #[error("serialise: {0}")]
    Json(#[from] serde_json::Error),
}

struct OneWriter {
    buf: BufWriter<File>,
    written_since_flush: u64,
    total_records: u64,
}

/// Returned by [`WriterMux::write_record`].
#[derive(Debug, Clone, Copy)]
pub struct WriteOutcome {
    /// Running per-topic count after this write.
    pub total_records: u64,
    /// True when this call opened the underlying file for the first time.
    pub is_first_write: bool,
}

/// Multiplexer keyed by `(kind, node)` → buffered writer.
pub struct WriterMux {
    dir: PathBuf,
    buffer_bytes: usize,
    flush_every_n: u64,
    map: HashMap<(String, String), OneWriter>,
}

impl WriterMux {
    /// Build a mux rooted at `dir`.
    pub fn new(dir: impl Into<PathBuf>, buffer_bytes: usize, flush_every_n: u64) -> Self {
        Self {
            dir: dir.into(),
            buffer_bytes,
            flush_every_n,
            map: HashMap::new(),
        }
    }

    /// Canonical file name for a `(kind, node)` topic.
    pub fn file_name(kind: &str, node: &str) -> String {
        format!("{kind}_{node}.jsonl")
    }

    /// Outcome of a single [`WriterMux::write_record`] call.
    /// Append a record as one JSON line.  Opens the underlying file on
    /// the first call for a given `(kind, node)`.  Returns the running
    /// per-topic record count plus an `is_first_write` flag so callers
    /// can register the topic in the manifest only when data flows.
    pub fn write_record<T: serde::Serialize>(
        &mut self,
        kind: &str,
        node: &str,
        record: &T,
    ) -> Result<WriteOutcome, WriterError> {
        let key = (kind.to_string(), node.to_string());
        let is_first_write = !self.map.contains_key(&key);
        if is_first_write {
            let path = self.dir.join(Self::file_name(kind, node));
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)?;
            let buf = BufWriter::with_capacity(self.buffer_bytes, file);
            self.map.insert(
                key.clone(),
                OneWriter {
                    buf,
                    written_since_flush: 0,
                    total_records: 0,
                },
            );
        }
        let w = self.map.get_mut(&key).expect("just inserted");
        let line = serde_json::to_string(record)?;
        w.buf.write_all(line.as_bytes())?;
        w.buf.write_all(b"\n")?;
        w.written_since_flush += 1;
        w.total_records += 1;
        if self.flush_every_n > 0 && w.written_since_flush >= self.flush_every_n {
            w.buf.flush()?;
            w.written_since_flush = 0;
        }
        Ok(WriteOutcome {
            total_records: w.total_records,
            is_first_write,
        })
    }

    /// Flush every open writer.  Called from drop and the periodic
    /// drain tick.
    pub fn flush_all(&mut self) -> Result<(), WriterError> {
        for w in self.map.values_mut() {
            w.buf.flush()?;
            w.written_since_flush = 0;
        }
        Ok(())
    }

    /// True if this topic has at least one open file handle.
    pub fn is_open(&self, kind: &str, node: &str) -> bool {
        self.map.contains_key(&(kind.into(), node.into()))
    }

    /// Snapshot of `(kind, node, total_records, file_name)` for every
    /// open topic — used to refresh the session manifest.
    pub fn topics(&self) -> Vec<(String, String, u64, String)> {
        self.map
            .iter()
            .map(|((k, n), w)| (k.clone(), n.clone(), w.total_records, Self::file_name(k, n)))
            .collect()
    }

    /// Root directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for WriterMux {
    fn drop(&mut self) {
        let _ = self.flush_all();
    }
}
