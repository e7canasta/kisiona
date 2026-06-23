#![warn(missing_docs)]

//! `mana-recorder` — rosbag-style recorder for the mana-vision bus.
//!
//! Three subcommands:
//!
//! - `record`  — discover every `mana/{events,detections,pulse}/*` topic
//!   on the local host and append each sample as JSONL into a session
//!   directory under [`RecorderConfig::output_dir`].
//! - `inspect` — walk an existing session, count records by `(kind,
//!   node)`, report start/end timestamps and file sizes.
//! - `replay`  — read a session and re-publish samples on
//!   `mana/<kind>/replay_<node>` respecting timestamps (scaled by
//!   `--rate`).
//!
//! Layout on disk (mirrors rosbag2: one file per topic):
//!
//! ```text
//! recordings/<utc-stamp>_<label>/
//!     manifest.toml
//!     events_<node>.jsonl
//!     detections_<node>.jsonl
//!     pulse_<node>.jsonl
//! ```

pub mod config;
pub mod inspect;
pub mod jsonl;
pub mod recorder;
pub mod replay;
pub mod reporter;
pub mod session;
pub mod writer;

#[cfg(feature = "sqlite")]
pub mod sqlite;

pub use config::RecorderConfig;
pub use recorder::RecorderLoop;
pub use session::{Manifest, Session};
