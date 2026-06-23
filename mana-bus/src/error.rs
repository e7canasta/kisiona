//! Uniform error type for `mana-bus`.

use thiserror::Error;

/// Failures that can arise interacting with the bus.
#[derive(Debug, Error)]
pub enum ManaBusError {
    /// Service name was invalid (empty, too long, reserved chars).
    #[error("invalid service name '{0}': {1}")]
    InvalidServiceName(String, String),

    /// The underlying iceoryx2 node could not be created.
    #[error("node create failed: {0}")]
    NodeCreate(String),

    /// Service open-or-create failed (locked, mismatching config, OOM, …).
    #[error("service '{name}' open_or_create failed: {reason}")]
    ServiceOpen {
        /// Service name that was being opened.
        name: String,
        /// Underlying error message.
        reason: String,
    },

    /// Could not create a publisher port on the service.
    #[error("publisher create failed for '{0}': {1}")]
    PublisherCreate(String, String),

    /// Could not create a subscriber port on the service.
    #[error("subscriber create failed for '{0}': {1}")]
    SubscriberCreate(String, String),

    /// `loan()` failed — usually backpressure (no free SHM chunks).
    #[error("loan failed: {0}")]
    Loan(String),

    /// `send()` failed — receiver gone or fatal SHM error.
    #[error("send failed: {0}")]
    Send(String),

    /// `receive()` failed — fatal SHM error.
    #[error("receive failed: {0}")]
    Receive(String),
}
