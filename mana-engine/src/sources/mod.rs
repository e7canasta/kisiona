//! Frame-source implementations, feature-gated by hardware support.

use crate::registry;
use crate::traits::{Frame, FrameSource};
use mana_core::ManaError;
use mana_io::{Source, SourceIterator};
use std::path::Path;

mod multi;
mod video_vaapi;

pub(crate) use multi::MultiSource;
pub use multi::{OldestFirst, RoundRobin, SourceFactory, SourceHealth, SourceStrategy};

// ── IterSource (directory / image / video) — always compiled ──

/// Single frame-source implementation for all `SourceIterator`-based
/// sources. The same struct is used for images, directories, and video
/// files. Only the constructor path differs and may be feature-gated.
pub(super) struct IterSource {
    iter: SourceIterator,
}

#[cfg(feature = "video-vaapi")]
impl IterSource {
    /// Wrap an existing [`SourceIterator`] without re-validating paths.
    /// Used by feature-gated source factories (video-vaapi, …).
    pub(super) fn from_iter(iter: SourceIterator) -> Self {
        Self { iter }
    }
}

impl FrameSource for IterSource {
    fn next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
        match self.iter.next() {
            Some(Ok((img, sm))) => Ok(Some(Frame {
                image: img,
                meta: sm.into(),
            })),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }
}

// SAFETY:
//
//   IterSource owns a SourceIterator whose ffmpeg-backed decoders contain
//   `*mut SwsContext` — a raw pointer to libswscale state that is `!Send`.
//   This `unsafe impl Send` is sound *iff* every IterSource is moved to a
//   dedicated OS thread before any `next_frame()` call and never shared
//   with another thread thereafter.
//
//   That invariant is enforced by MultiSource: each source is constructed
//   inside `thread::spawn` and the scaler is never touched by the consumer
//   thread (which only drains the mpsc channel).  If you bypass MultiSource
//   you must uphold the same invariant yourself.
//
/// safety: see module-level comment above
unsafe impl Send for IterSource {}

fn make_iter_source(path: &Path) -> Result<IterSource, ManaError> {
    let source = if path.is_file() {
        Source::Image(path.to_path_buf())
    } else if path.is_dir() {
        Source::Directory(path.to_path_buf())
    } else {
        return Err(ManaError::config(format!(
            "source path not found: {}",
            path.display()
        )));
    };
    let iter = SourceIterator::new(source)?;
    Ok(IterSource { iter })
}

// ── image / directory registration ──

fn register_directory_image() {
    registry::sources().register("image", |config| {
        let path = registry::require_str(config, "path", "source.image")?;
        let p = Path::new(path);
        if !p.is_file() {
            return Err(ManaError::config(format!(
                "image source: path not a file: {path}"
            )));
        }
        make_iter_source(p)
            .map(|s| Box::new(s) as Box<dyn FrameSource>)
            .map_err(|e| ManaError::config(format!("image source: {e}")))
    });

    registry::sources().register("directory", |config| {
        let path = registry::require_str(config, "path", "source.directory")?;
        let p = Path::new(path);
        if !p.is_dir() {
            return Err(ManaError::config(format!(
                "directory source: path not a directory: {path}"
            )));
        }
        make_iter_source(p)
            .map(|s| Box::new(s) as Box<dyn FrameSource>)
            .map_err(|e| ManaError::config(format!("directory source: {e}")))
    });
}

// ── video software (video-rs) ──

#[cfg(feature = "video")]
fn register_video_software() {
    use mana_io::Source as IoSource;
    use std::path::PathBuf;

    registry::sources().register("video", |config| {
        let path = registry::require_str(config, "path", "source.video")?;
        let source = IoSource::Video(PathBuf::from(path));
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("video source: {e}")))?;
        Ok(Box::new(IterSource { iter }) as Box<dyn FrameSource>)
    });
}

// ── RTSP camera source (retina + ffmpeg decode) ──

#[cfg(any(feature = "source-rtsp", feature = "source-rtsp-vaapi"))]
fn build_rtsp_config(config: &toml::Value) -> Result<mana_io::rtsp::RtspConfig, ManaError> {
    use mana_io::rtsp::{RtspConfig, RtspDecode, RtspTransport};

    let url = registry::require_str(config, "url", "source.rtsp")?;
    let username = config
        .get("username")
        .and_then(|v| v.as_str())
        .map(String::from);
    let password = config
        .get("password")
        .and_then(|v| v.as_str())
        .map(String::from);
    // Reject unknown values instead of silently falling back — a typo like
    // `transport = "tpc"` must fail loudly, not boot on the wrong transport.
    let transport = match config.get("transport").and_then(|v| v.as_str()) {
        None => RtspTransport::default(),
        Some(s) => match s.to_lowercase().as_str() {
            "tcp" => RtspTransport::Tcp,
            "udp" => RtspTransport::Udp,
            other => {
                return Err(ManaError::config(format!(
                    "RTSP transport must be 'tcp' or 'udp', got '{other}'"
                )))
            }
        },
    };
    let keyframe_only = config
        .get("keyframe_only")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let source_id = config
        .get("id")
        .and_then(|v| v.as_str())
        .map(mana_core::SourceId::new);

    // The `decode` field is the single source of truth for the decode
    // backend; `register_rtsp` dispatches on it (no parallel bool).
    let decode = match config.get("decode").and_then(|v| v.as_str()) {
        None => RtspDecode::Software,
        Some(s) => match s.to_lowercase().as_str() {
            "software" => RtspDecode::Software,
            "vaapi" => {
                #[cfg(feature = "source-rtsp-vaapi")]
                {
                    RtspDecode::Vaapi
                }
                #[cfg(not(feature = "source-rtsp-vaapi"))]
                {
                    return Err(ManaError::config(
                        "RTSP decode=vaapi requires --features source-rtsp-vaapi",
                    ));
                }
            }
            other => {
                return Err(ManaError::config(format!(
                    "RTSP decode must be 'software' or 'vaapi', got '{other}'"
                )))
            }
        },
    };

    Ok(RtspConfig {
        url: url.to_owned(),
        username,
        password,
        transport,
        decode,
        keyframe_only,
        source_id,
    })
}

#[cfg(feature = "source-rtsp")]
fn register_rtsp() {
    use mana_io::rtsp::RtspDecode;

    registry::sources().register("rtsp", |config| {
        let rtsp_config = build_rtsp_config(config)?;
        // Exhaustive on the variants compiled in: with `source-rtsp-vaapi`
        // off, `RtspDecode` has only `Software`, so no catch-all is needed
        // and there is no unreachable branch.
        let source = match rtsp_config.decode {
            #[cfg(feature = "source-rtsp-vaapi")]
            RtspDecode::Vaapi => mana_io::Source::RtspVaapi(rtsp_config),
            RtspDecode::Software => mana_io::Source::Rtsp(rtsp_config),
        };
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("rtsp source: {e}")))?;
        Ok(Box::new(IterSource { iter }) as Box<dyn FrameSource>)
    });
}

#[cfg(feature = "source-rtsp-vaapi")]
fn register_rtsp_vaapi() {
    registry::sources().register("rtsp-vaapi", |config| {
        let rtsp_config = build_rtsp_config(config)?;
        let source = mana_io::Source::RtspVaapi(rtsp_config);
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("rtsp-vaapi source: {e}")))?;
        Ok(Box::new(IterSource { iter }) as Box<dyn FrameSource>)
    });
}

/// Register all compiled-in frame sources.
pub fn register_all() {
    register_directory_image();

    #[cfg(feature = "video")]
    register_video_software();

    #[cfg(feature = "video-vaapi")]
    video_vaapi::register();

    #[cfg(feature = "source-rtsp")]
    register_rtsp();

    #[cfg(feature = "source-rtsp-vaapi")]
    register_rtsp_vaapi();
}

#[cfg(all(test, feature = "source-rtsp"))]
mod rtsp_config_tests {
    use super::build_rtsp_config;
    use mana_io::rtsp::{RtspDecode, RtspTransport};

    fn cfg(toml_src: &str) -> toml::Value {
        toml::from_str(toml_src).expect("valid toml")
    }

    #[test]
    fn defaults_to_tcp_software() {
        let c = build_rtsp_config(&cfg("url = \"rtsp://cam/stream\"")).unwrap();
        assert_eq!(c.transport, RtspTransport::Tcp);
        assert_eq!(c.decode, RtspDecode::Software);
    }

    #[test]
    fn parses_explicit_udp() {
        let c = build_rtsp_config(&cfg("url = \"rtsp://cam\"\ntransport = \"UDP\"")).unwrap();
        assert_eq!(c.transport, RtspTransport::Udp);
    }

    #[test]
    fn rejects_unknown_transport() {
        // A typo must fail loudly rather than silently booting on TCP.
        let err = build_rtsp_config(&cfg("url = \"rtsp://cam\"\ntransport = \"tpc\"")).unwrap_err();
        assert!(err.to_string().contains("transport"), "got: {err}");
    }

    #[test]
    fn rejects_unknown_decode() {
        let err = build_rtsp_config(&cfg("url = \"rtsp://cam\"\ndecode = \"nvdec\"")).unwrap_err();
        assert!(err.to_string().contains("decode"), "got: {err}");
    }
}
