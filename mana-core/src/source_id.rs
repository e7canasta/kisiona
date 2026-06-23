//! Source identity value object.

use std::sync::Arc;

/// Stable identifier for a frame source in a multi-source pipeline
/// (e.g. `"cam_north"`).
///
/// Backed by `Arc<str>` so cloning it once per frame is a refcount bump
/// rather than a string allocation.  It [`Deref`](std::ops::Deref)s to
/// `&str`, so `Option<SourceId>::as_deref()` keeps yielding `Option<&str>`
/// for the metric, bus, and logging call sites that take a borrowed slice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SourceId(Arc<str>);

impl SourceId {
    /// Create a `SourceId` from any string-like value.
    #[must_use]
    pub fn new(id: impl AsRef<str>) -> Self {
        Self(Arc::from(id.as_ref()))
    }

    /// Borrow the identifier as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for SourceId {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for SourceId {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for SourceId {
    fn from(s: String) -> Self {
        Self(Arc::from(s))
    }
}

impl std::fmt::Display for SourceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
