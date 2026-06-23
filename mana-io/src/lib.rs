#![warn(missing_docs)]

//! Image and video input sources for mana-vision.
//!
//! Provides [`Source`] enumeration and [`SourceIterator`] for loading images
//! from files, directories, in-memory buffers, and (with the `video` feature)
//! video files.

use image::DynamicImage;
use mana_core::ManaError;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Trait for lazy-initialised frame sources (video, vaapi, rtsp).
///
/// Implementors share the same `next_frame` signature, which lets
/// [`SourceIterator`] handle all streaming sources through a single
/// generic path instead of duplicating the init/consume logic.
#[cfg(any(feature = "video", feature = "source-rtsp"))]
pub(crate) trait LazySource: Sized {
    /// Configuration needed to open the source.
    type Config;

    /// Open the source. Called once, on first access.
    fn open(config: &Self::Config) -> Result<Self, ManaError>;

    /// Decode the next frame, or `None` at end-of-stream.
    /// Returns pixel data behind `Arc` for zero-copy sharing
    /// (RTSP sources clone the Arc; file sources wrap in Arc::new).
    fn next_frame(&mut self) -> Option<Result<(Arc<DynamicImage>, SourceMeta), ManaError>>;

    /// Total frames if known ahead of time (e.g. video files).
    fn total_frames(&self) -> Option<usize> {
        None
    }
}

#[cfg(feature = "video")]
mod video;

#[cfg(feature = "video-vaapi")]
mod video_vaapi;

#[cfg(feature = "source-rtsp")]
/// RTSP camera streaming via [`retina`] + ffmpeg H.264 decode.
pub mod rtsp;

fn img_err(msg: impl Into<String>) -> ManaError {
    ManaError::Image(image::ImageError::IoError(std::io::Error::other(
        msg.into(),
    )))
}

/// Metadata for a single frame or image produced by [`SourceIterator`].
#[derive(Debug, Clone)]
pub struct SourceMeta {
    /// Human-readable path for this frame.
    pub path: String,
    /// Zero-based index of this frame within the source.
    pub index: u32,
    /// Total number of frames, if known ahead of time.
    pub total_frames: Option<usize>,
    /// Frames per second, if the source is a video.
    pub fps: Option<f32>,
    /// Identifies the source in a multi-source pipeline (e.g. `"cam_north"`).
    /// `None` when running with a single source.
    pub source_id: Option<mana_core::SourceId>,
}

/// Input source for inference.
#[derive(Debug, Clone)]
pub enum Source {
    /// A single image file on disk.
    Image(PathBuf),
    /// An in-memory image.
    ImageBuffer(DynamicImage),
    /// A list of image file paths.
    ImageList(Vec<PathBuf>),
    /// A directory to glob for image files.
    Directory(PathBuf),
    /// A glob pattern (e.g. `"images/*.jpg"`).
    Glob(String),
    /// A video file on disk.
    Video(PathBuf),
    /// A video file decoded with Intel VA-API hardware acceleration.
    #[cfg(feature = "video-vaapi")]
    VideoVaapi(PathBuf),
    /// A live RTSP camera stream with H.264 software decoding.
    #[cfg(feature = "source-rtsp")]
    Rtsp(rtsp::RtspConfig),
    /// A live RTSP camera stream with Intel VA-API hardware decode.
    #[cfg(feature = "source-rtsp-vaapi")]
    RtspVaapi(rtsp::RtspConfig),
}

/// Iterates over frames/images from a [`Source`].
pub struct SourceIterator {
    source: Source,
    current_frame: usize,
    image_paths: Vec<PathBuf>,
    #[cfg(feature = "video")]
    decoder: Option<video::VideoDecoder>,
    #[cfg(feature = "video-vaapi")]
    vaapi_decoder: Option<video_vaapi::VaapiVideoDecoder>,
    #[cfg(feature = "source-rtsp")]
    rtsp_client: Option<rtsp::RtspClient>,
    #[cfg(feature = "source-rtsp-vaapi")]
    rtsp_vaapi_client: Option<rtsp::RtspClient>,
}

impl SourceIterator {
    /// Create a new iterator over `source`.
    ///
    /// Pre-collects image paths for `Directory` and `Glob` sources
    /// so the iterator always knows the total frame count.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::Image`] if a directory does not exist or a glob
    /// pattern is invalid.
    pub fn new(source: Source) -> Result<Self, ManaError> {
        let image_paths = match &source {
            Source::Directory(path) => Self::collect_images_from_dir(path)?,
            Source::Glob(pattern) => Self::collect_from_glob(pattern)?,
            Source::Image(path) => vec![path.clone()],
            Source::ImageList(paths) => paths.clone(),
            _ => vec![],
        };
        Ok(Self {
            source,
            current_frame: 0,
            image_paths,
            #[cfg(feature = "video")]
            decoder: None,
            #[cfg(feature = "video-vaapi")]
            vaapi_decoder: None,
            #[cfg(feature = "source-rtsp")]
            rtsp_client: None,
            #[cfg(feature = "source-rtsp-vaapi")]
            rtsp_vaapi_client: None,
        })
    }

    fn collect_images_from_dir(dir: &Path) -> Result<Vec<PathBuf>, ManaError> {
        if !dir.is_dir() {
            return Err(img_err(format!("Not a directory: {}", dir.display())));
        }
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| img_err(format!("Cannot read directory: {e}")))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| Self::is_image_file(p))
            .collect();
        paths.sort();
        Ok(paths)
    }

    fn collect_from_glob(pattern: &str) -> Result<Vec<PathBuf>, ManaError> {
        if let Some(star_pos) = pattern.find('*') {
            let dir_part = &pattern[..star_pos];
            let dir = if dir_part.is_empty() {
                Path::new(".")
            } else {
                Path::new(dir_part.trim_end_matches('/').trim_end_matches('\\'))
            };
            let ext_filter: Option<String> = pattern[star_pos..]
                .strip_prefix("*.")
                .map(str::to_lowercase);
            if !dir.is_dir() {
                return Err(img_err(format!("Directory not found: {}", dir.display())));
            }
            let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
                .map_err(|e| img_err(format!("Cannot read dir: {e}")))?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    ext_filter.as_ref().map_or_else(
                        || Self::is_image_file(p),
                        |ext| {
                            p.extension()
                                .is_some_and(|e| e.to_string_lossy().to_lowercase() == *ext)
                        },
                    )
                })
                .collect();
            paths.sort();
            Ok(paths)
        } else {
            Ok(vec![PathBuf::from(pattern)])
        }
    }

    fn is_image_file(path: &Path) -> bool {
        path.extension().is_some_and(|ext| {
            let ext = ext.to_string_lossy().to_lowercase();
            matches!(
                ext.as_str(),
                "jpg" | "jpeg" | "png" | "bmp" | "gif" | "webp" | "tiff" | "tif"
            )
        })
    }

    fn next_image(&mut self) -> Option<Result<(Arc<DynamicImage>, SourceMeta), ManaError>> {
        if self.current_frame >= self.image_paths.len() {
            return None;
        }
        let path = &self.image_paths[self.current_frame];
        let meta = SourceMeta {
            path: path.to_string_lossy().to_string(),
            index: self.current_frame as u32,
            total_frames: Some(self.image_paths.len()),
            fps: None,
            source_id: None,
        };
        self.current_frame += 1;
        match image::open(path) {
            Ok(img) => Some(Ok((Arc::new(img), meta))),
            Err(e) => Some(Err(ManaError::Image(e))),
        }
    }

    /// Unified lazy-init + consume for all streaming sources.
    ///
    /// On first call, opens the source via [`LazySource::open`].
    /// Subsequent calls delegate to [`LazySource::next_frame`],
    /// updating the per-frame index and total-frames metadata.
    #[cfg(any(feature = "video", feature = "source-rtsp"))]
    fn next_lazy<S: LazySource>(
        slot: &mut Option<S>,
        config: &S::Config,
        frame_idx: &mut usize,
    ) -> Option<Result<(Arc<DynamicImage>, SourceMeta), ManaError>> {
        if slot.is_none() {
            match S::open(config) {
                Ok(src) => *slot = Some(src),
                Err(e) => return Some(Err(e)),
            }
        }
        let src = slot.as_mut().expect("slot initialised above");
        match src.next_frame() {
            Some(Ok((img, mut meta))) => {
                if meta.index == 0 {
                    meta.index = *frame_idx as u32;
                }
                meta.total_frames = src.total_frames();
                *frame_idx += 1;
                Some(Ok((img, meta)))
            }
            Some(Err(e)) => Some(Err(e)),
            None => None,
        }
    }
}

impl Iterator for SourceIterator {
    type Item = Result<(Arc<DynamicImage>, SourceMeta), ManaError>;

    fn next(&mut self) -> Option<Self::Item> {
        match &self.source {
            Source::Image(_) | Source::Directory(_) | Source::Glob(_) | Source::ImageList(_) => {
                self.next_image()
            }
            Source::ImageBuffer(img) if self.current_frame == 0 => {
                self.current_frame += 1;
                let meta = SourceMeta {
                    path: String::from("buffer"),
                    index: 0,
                    total_frames: Some(1),
                    fps: None,
                    source_id: None,
                };
                Some(Ok((Arc::new(img.clone()), meta)))
            }
            Source::ImageBuffer(_) => None,
            #[cfg(feature = "video")]
            Source::Video(path) => {
                Self::next_lazy(&mut self.decoder, path, &mut self.current_frame)
            }
            #[cfg(not(feature = "video"))]
            Source::Video(_) => Some(Err(img_err(
                "Video support not enabled (rebuild with --features video)",
            ))),
            #[cfg(feature = "video-vaapi")]
            Source::VideoVaapi(path) => {
                Self::next_lazy(&mut self.vaapi_decoder, path, &mut self.current_frame)
            }
            #[cfg(feature = "source-rtsp")]
            Source::Rtsp(config) => {
                Self::next_lazy(&mut self.rtsp_client, config, &mut self.current_frame)
            }
            #[cfg(feature = "source-rtsp-vaapi")]
            Source::RtspVaapi(config) => {
                Self::next_lazy(&mut self.rtsp_vaapi_client, config, &mut self.current_frame)
            }
        }
    }
}

/// Load an image from a file path.
///
/// # Errors
///
/// Returns [`ManaError::Image`] if the file does not exist or cannot be decoded.
pub fn load_image(path: impl AsRef<Path>) -> Result<DynamicImage, ManaError> {
    let path = path.as_ref();
    image::open(path).map_err(ManaError::Image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_image_buffer_yields_once() {
        let img = DynamicImage::new_rgb8(10, 10);
        let source = Source::ImageBuffer(img);
        let mut iter = SourceIterator::new(source).unwrap();
        assert!(iter.next().is_some());
        assert!(iter.next().is_none());
    }

    #[test]
    fn source_image_list_empty() {
        let source = Source::ImageList(vec![]);
        let mut iter = SourceIterator::new(source).unwrap();
        assert!(iter.next().is_none());
    }

    #[test]
    fn is_image_file_extensions() {
        assert!(SourceIterator::is_image_file(Path::new("cat.jpg")));
        assert!(SourceIterator::is_image_file(Path::new("cat.JPEG")));
        assert!(SourceIterator::is_image_file(Path::new("cat.png")));
        assert!(!SourceIterator::is_image_file(Path::new("cat.txt")));
        assert!(!SourceIterator::is_image_file(Path::new("cat.mp4")));
    }
}
