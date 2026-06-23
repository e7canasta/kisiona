//! Unified error type for the mana-vision workspace.
//!
//! String-based variants serve as an anti-corruption layer for foreign
//! error types (OpenVINO, ffmpeg). Native Rust errors (`io::Error`,
//! `image::ImageError`) use `#[from]` to preserve the full error chain.

/// Result type alias using [`ManaError`].
pub type Result<T> = std::result::Result<T, ManaError>;

/// Unified error for all mana-vision operations.
///
/// # Error bridge pattern
///
/// String variants (`ModelLoad`, `Inference`, `Config`, `Video`) are
/// constructed at foreign-crate boundaries to avoid coupling `mana-core`
/// to infrastructure crates like `openvino` or `ffmpeg`.
///
/// Native Rust errors (`Io`, `Image`) use `#[from]` so the original
/// error chain is preserved via [`std::error::Error::source`].
#[derive(Debug, thiserror::Error)]
pub enum ManaError {
    /// Failed to load or compile a model.
    #[error("model load error: {0}")]
    ModelLoad(String),
    /// Inference execution failed.
    #[error("inference error: {0}")]
    Inference(String),
    /// Image loading or decoding failed.
    #[error("image error")]
    Image(#[from] image::ImageError),
    /// Invalid configuration or model metadata.
    #[error("config error: {0}")]
    Config(String),
    /// Filesystem I/O operation failed.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// Video decoding or encoding failed.
    #[error("video error: {0}")]
    Video(String),
}

impl ManaError {
    /// Convenience constructor: wrap a message in an `Io` error.
    pub fn io(msg: impl Into<String>) -> Self {
        Self::Io(std::io::Error::other(msg.into()))
    }

    /// Convenience constructor: wrap a message in a `Config` error.
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }
}
