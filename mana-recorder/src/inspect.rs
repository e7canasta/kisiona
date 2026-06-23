//! `inspect` subcommand — walk an existing session and report a
//! rosbag-info-style summary.

use crate::session::{Manifest, SessionError};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// One row of the inspect report.
#[derive(Debug, Clone)]
pub struct TopicReport {
    /// `events` / `detections` / `pulse`.
    pub kind: String,
    /// Source `node_id`.
    pub node: String,
    /// File name relative to the session directory.
    pub file: String,
    /// File size in bytes — `None` if the file cannot be stat-ed.
    pub size_bytes: Option<u64>,
    /// Counted JSONL records.
    pub records: u64,
}

/// Aggregate summary of a session directory.
#[derive(Debug, Clone)]
pub struct Report {
    /// Path of the session directory.
    pub dir: PathBuf,
    /// Manifest parsed from `manifest.toml`.
    pub manifest: Manifest,
    /// One entry per `(kind, node)` topic.
    pub topics: Vec<TopicReport>,
    /// Sum of `records` across `topics`.
    pub total_records: u64,
    /// Sum of `size_bytes` across `topics` (skipping `None`).
    pub total_size_bytes: u64,
}

/// Walk `dir`, parse the manifest, count lines per topic file.
pub fn inspect<P: AsRef<Path>>(dir: P) -> Result<Report, InspectError> {
    let dir = dir.as_ref().to_path_buf();
    let manifest = Manifest::read(&dir).map_err(InspectError::Session)?;
    let mut topics = Vec::with_capacity(manifest.topics.len());
    let mut total_records: u64 = 0;
    let mut total_size_bytes: u64 = 0;
    for t in &manifest.topics {
        let path = dir.join(&t.file);
        let size_bytes = std::fs::metadata(&path).ok().map(|m| m.len());
        let records = match File::open(&path) {
            Ok(f) => {
                let mut count: u64 = 0;
                for line in BufReader::new(f).lines().map_while(Result::ok) {
                    if !line.trim().is_empty() {
                        count += 1;
                    }
                }
                count
            }
            Err(_) => 0,
        };
        if let Some(sz) = size_bytes {
            total_size_bytes += sz;
        }
        total_records += records;
        topics.push(TopicReport {
            kind: t.kind.clone(),
            node: t.node.clone(),
            file: t.file.clone(),
            size_bytes,
            records,
        });
    }
    Ok(Report {
        dir,
        manifest,
        topics,
        total_records,
        total_size_bytes,
    })
}

/// Pretty-print a report to stdout — mirrors `rosbag info` shape.
pub fn print_report(report: &Report) {
    println!("session  : {}", report.dir.display());
    println!("host     : {}", report.manifest.host);
    if let Some(label) = &report.manifest.label {
        println!("label    : {label}");
    }
    println!(
        "started  : {}",
        report.manifest.started_at.to_rfc3339()
    );
    if let Some(ended) = &report.manifest.ended_at {
        let dur = ended.signed_duration_since(report.manifest.started_at);
        println!(
            "ended    : {} (duration {}s)",
            ended.to_rfc3339(),
            dur.num_seconds().max(0)
        );
    } else {
        println!("ended    : (none — session may be live or unclean exit)");
    }
    println!(
        "records  : {} across {} topic(s)",
        report.total_records,
        report.topics.len()
    );
    println!(
        "size     : {} ({} bytes)",
        human_bytes(report.total_size_bytes),
        report.total_size_bytes
    );
    println!();
    println!(
        "  {:<11}  {:<24}  {:>8}  {:>10}  {}",
        "kind", "node", "records", "size", "file"
    );
    for t in &report.topics {
        println!(
            "  {:<11}  {:<24}  {:>8}  {:>10}  {}",
            t.kind,
            t.node,
            t.records,
            t.size_bytes
                .map(human_bytes)
                .unwrap_or_else(|| "—".into()),
            t.file
        );
    }
}

fn human_bytes(n: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    if n >= GB {
        format!("{:.1}G", n as f64 / GB as f64)
    } else if n >= MB {
        format!("{:.1}M", n as f64 / MB as f64)
    } else if n >= KB {
        format!("{:.1}K", n as f64 / KB as f64)
    } else {
        format!("{n}B")
    }
}

/// Inspect-side failure modes.
#[derive(Debug, thiserror::Error)]
pub enum InspectError {
    /// Session manifest parse failure.
    #[error("session: {0}")]
    Session(#[source] SessionError),
}
