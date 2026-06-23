#[cfg(feature = "video")]
mod video_impl {
    use crate::SourceMeta;
    use image::{DynamicImage, RgbImage};
    use mana_core::ManaError;
    use std::path::Path;

    fn vid_err(msg: impl Into<String>) -> ManaError {
        ManaError::Video(msg.into())
    }

    fn img_err(msg: impl Into<String>) -> ManaError {
        ManaError::Image(image::ImageError::IoError(std::io::Error::new(
            std::io::ErrorKind::Other,
            msg.into(),
        )))
    }

    pub struct VideoDecoder {
        input_ctx: video_rs::ffmpeg::format::context::Input,
        decoder: video_rs::ffmpeg::decoder::Video,
        scaler: Option<video_rs::ffmpeg::software::scaling::context::Context>,
        stream_index: usize,
        total_frames: Option<usize>,
        fps: f32,
    }

    impl VideoDecoder {
        pub fn open(path: &Path) -> Result<Self, ManaError> {
            video_rs::ffmpeg::init().map_err(|e| vid_err(format!("FFmpeg init: {e}")))?;

            let input_ctx = video_rs::ffmpeg::format::input(path)
                .map_err(|e| vid_err(format!("Cannot open {}: {e}", path.display())))?;

            let stream = input_ctx
                .streams()
                .best(video_rs::ffmpeg::media::Type::Video)
                .ok_or_else(|| vid_err("No video stream found"))?;

            let stream_index = stream.index();

            let fps = f64::from(stream.avg_frame_rate()) as f32;
            let duration_secs =
                input_ctx.duration() as f64 / f64::from(video_rs::ffmpeg::ffi::AV_TIME_BASE);
            let total_frames = if duration_secs > 0.0 && fps > 0.0 {
                Some((duration_secs * f64::from(fps)) as usize)
            } else {
                None
            };

            let context_decoder =
                video_rs::ffmpeg::codec::context::Context::from_parameters(stream.parameters())
                    .map_err(|e| vid_err(format!("Codec context: {e}")))?;
            let decoder = context_decoder
                .decoder()
                .video()
                .map_err(|e| vid_err(format!("Video decoder: {e}")))?;

            Ok(Self {
                input_ctx,
                decoder,
                scaler: None,
                stream_index,
                total_frames,
                fps,
            })
        }

        pub fn total_frames(&self) -> Option<usize> {
            self.total_frames
        }

        pub fn next_frame(&mut self) -> Option<Result<(DynamicImage, SourceMeta), ManaError>> {
            let mut decoded = video_rs::ffmpeg::util::frame::video::Video::empty();

            loop {
                if self.decoder.receive_frame(&mut decoded).is_ok() {
                    return Some(self.frame_to_image(&decoded));
                }

                let mut found_packet = false;
                for (stream, packet) in self.input_ctx.packets() {
                    if stream.index() == self.stream_index {
                        if self.decoder.send_packet(&packet).is_err() {
                            continue;
                        }
                        found_packet = true;
                        break;
                    }
                }

                if !found_packet {
                    let _ = self.decoder.send_eof();
                    return if self.decoder.receive_frame(&mut decoded).is_ok() {
                        Some(self.frame_to_image(&decoded))
                    } else {
                        None
                    };
                }

                if self.decoder.receive_frame(&mut decoded).is_ok() {
                    return Some(self.frame_to_image(&decoded));
                }
            }
        }

        fn frame_to_image(
            &mut self,
            decoded: &video_rs::ffmpeg::util::frame::video::Video,
        ) -> Result<(DynamicImage, SourceMeta), ManaError> {
            if self.scaler.is_none() {
                self.scaler = Some(
                    video_rs::ffmpeg::software::scaling::context::Context::get(
                        decoded.format(),
                        decoded.width(),
                        decoded.height(),
                        video_rs::ffmpeg::format::Pixel::RGB24,
                        decoded.width(),
                        decoded.height(),
                        video_rs::ffmpeg::software::scaling::flag::Flags::BILINEAR,
                    )
                    .map_err(|e| vid_err(format!("Scaler init: {e}")))?,
                );
            }

            let mut rgb_frame = video_rs::ffmpeg::util::frame::video::Video::empty();
            self.scaler
                .as_mut()
                .expect("scaler not initialized — guard above sets it")
                .run(decoded, &mut rgb_frame)
                .map_err(|e| vid_err(format!("Scale: {e}")))?;

            let width = rgb_frame.width();
            let height = rgb_frame.height();
            let data = rgb_frame.data(0);
            let stride = rgb_frame.stride(0);

            let mut rgb_data = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for y in 0..height as usize {
                let row = &data[y * stride..y * stride + (width as usize) * 3];
                rgb_data.extend_from_slice(row);
            }

            let img_buffer = RgbImage::from_raw(width, height, rgb_data)
                .ok_or_else(|| img_err("Failed to create image from video frame"))?;
            let meta = SourceMeta {
                path: String::from("video"),
                index: 0,
                total_frames: self.total_frames,
                fps: Some(self.fps),
                source_id: None,
            };
            Ok((DynamicImage::ImageRgb8(img_buffer), meta))
        }
    }

    impl crate::LazySource for VideoDecoder {
        type Config = std::path::PathBuf;

        fn open(config: &std::path::PathBuf) -> Result<Self, ManaError> {
            VideoDecoder::open(config)
        }

        fn next_frame(
            &mut self,
        ) -> Option<Result<(std::sync::Arc<DynamicImage>, SourceMeta), ManaError>> {
            match VideoDecoder::next_frame(self) {
                Some(Ok((img, meta))) => Some(Ok((std::sync::Arc::new(img), meta))),
                Some(Err(e)) => Some(Err(e)),
                None => None,
            }
        }

        fn total_frames(&self) -> Option<usize> {
            VideoDecoder::total_frames(self)
        }
    }
}

#[cfg(feature = "video")]
pub use video_impl::VideoDecoder;
