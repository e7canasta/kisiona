#![warn(missing_docs)]

//! Pipeline engine with swappable components.
//!
//! Defines traits for each stage ([`FrameSource`], [`InferBackend`],
//! [`Postprocessor`], [`Annotator`]) and a [`Pipeline`] orchestrator.
//! Components are wired from a TOML config file via [`build_from_toml`].
//!
//! # Component Registry
//!
//! Implementations register themselves in the global [`registry`] at
//! startup via [`register_all`]. Feature flags gate which implementations
//! are compiled in. TOML config selects implementations by name:
//!
//! | TOML key              | Trait              | Registry              |
//! |-----------------------|--------------------|------------------------|
//! | `source.type`         | [`FrameSource`]    | [`sources`]           |
//! | `inference.backend`   | [`InferBackend`]   | [`backends`]          |
//! | (auto)                | [`Postprocessor`]  | [`postprocessors`]    |
//! | (auto)                | [`Annotator`]      | [`annotators`]        |
//!
//! # Example TOML
//!
//! ```toml
//! [source]
//! type = "video"
//! path = "../media/videos/d2/main/2_gop6.mp4"
//!
//! [model]
//! name = "yolo11x-seg"
//! dir = "../models/public"
//! precision = "fp16"
//!
//! [inference]
//! backend = "openvino"
//! device = "cpu"
//!
//! [postprocess]
//! confidence = 0.25
//! iou = 0.45
//!
//! [output]
//! save = true
//! dir = "outputs/run_01"
//! ```

pub mod annotators;
pub mod backends;
pub mod builder;
pub mod config;
pub mod engine;
pub mod metrics;
pub mod postprocessors;
pub mod registry;
pub mod run;
pub mod sink;
pub mod sources;
pub mod traits;

#[cfg(feature = "bus")]
pub mod bus_bridge;

#[cfg(feature = "bus")]
pub mod bus_publisher;

#[cfg(feature = "bus")]
pub mod perception_runner;

pub mod tracker;

pub mod scene_gauge;

pub mod scene_sync;

pub use tracker::{RawDetection, TrackerConfig};

#[cfg(feature = "bus")]
pub mod perception_bridge;

pub use backends::SessionBackend;
pub use builder::build_from_toml;
pub use config::PipelineConfig;
pub use config::OutputConfig;
pub use engine::Pipeline;
pub use registry::Registry;
pub use run::Runner;
pub use run::try_save_debug_output;
pub use traits::{
    Annotator, Frame, FrameMeta, FrameSource, InferBackend, InferOutput, Postprocessor,
    ProcessedFrame,
};

/// Register all compiled-in component implementations.
///
/// Must be called once before building any pipeline. This is the single
/// entry point — individual module `register_all()` functions are
/// `pub(crate)` and only called from here.
pub fn register_all() {
    sources::register_all();
    backends::register_all();
    postprocessors::register_all();
    annotators::register_all();
}
