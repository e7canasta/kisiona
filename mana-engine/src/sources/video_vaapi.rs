//! Intel VA-API hardware-accelerated video source.
//!
//! Registers `"video-vaapi"` in the source registry. The actual VA-API
//! decode lives in [`mana_io::Source::VideoVaapi`] — this module is just
//! the TOML-to-source factory.
//!
//! Example TOML:
//!
//! ```toml
//! [source]
//! type = "video-vaapi"
//! path = "/dev/shm/cam01.mp4"
//! ```

#[cfg(feature = "video-vaapi")]
pub(crate) fn register() {
    use crate::registry;
    use crate::traits::FrameSource;
    use mana_core::ManaError;
    use mana_io::{Source, SourceIterator};
    use std::path::PathBuf;

    registry::sources().register("video-vaapi", |config| {
        let path = registry::require_str(config, "path", "source.video-vaapi")?;
        let source = Source::VideoVaapi(PathBuf::from(path));
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("video-vaapi source: {e}")))?;
        Ok(Box::new(super::IterSource::from_iter(iter)) as Box<dyn FrameSource>)
    });
}
