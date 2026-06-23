#![warn(missing_docs)]

//! Model registry and OpenVINO inference session.
//!
//! This crate provides two main capabilities:
//!
//! 1. **Model discovery** — scan a directory tree for OpenVINO IR models
//!    (`.xml` + `.bin` + `metadata.yaml`) and build a queryable registry.
//!
//! 2. **Inference execution** — load a model onto a device, create input
//!    tensors, run synchronous inference, and extract output data.
//!
//! The two responsibilities live in the same crate until the separation
//! becomes painful (different lifecycles, different test profiles).
//!
//! # Example
//!
//! ```no_run
//! use mana_models::{ModelRegistry, ManaSession};
//! use mana_core::Device;
//!
//! let registry = ModelRegistry::discover("models/public".as_ref())?;
//! let entry = registry.get("yolo11s-pose@fp16").unwrap();
//!
//! let mut session = ManaSession::load(
//!     &entry.xml_path, &entry.bin_path,
//!     Device::Cpu, entry.metadata.clone(), 0,
//! )?;
//!
//! let input_data = vec![0.0f32; 3 * 640 * 640];
//! let tensor = session.create_input_tensor(&input_data, 1)?;
//! let output = session.infer(&tensor)?;
//! let output_f32 = session.get_output_data_f32(&output)?;
//! # Ok::<(), mana_core::ManaError>(())
//! ```

pub mod registry;
pub mod session;

pub use registry::ModelRegistry;
pub use session::ManaSession;
