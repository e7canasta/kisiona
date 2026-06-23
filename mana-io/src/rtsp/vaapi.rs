use super::convert::{publish_frame, scale_to_rgb_inner};
use super::{rtsp_err, H264Decode, SharedState};
use ffmpeg_next as ffmpeg;
use mana_core::ManaError;
use std::sync::Arc;

/// Owns an `AVBufferRef` allocated by `av_hwdevice_ctx_create`.
/// Dropping this calls `av_buffer_unref`, so panics during init
/// won't leak the hardware device.
struct VaapiDevice {
    ptr: *mut ffmpeg::ffi::AVBufferRef,
}

unsafe impl Send for VaapiDevice {}

impl VaapiDevice {
    fn create() -> Result<Self, ManaError> {
        let mut ptr: *mut ffmpeg::ffi::AVBufferRef = std::ptr::null_mut();
        let ret = unsafe {
            ffmpeg::ffi::av_hwdevice_ctx_create(
                &mut ptr as *mut *mut ffmpeg::ffi::AVBufferRef,
                ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            )
        };
        if ret < 0 {
            return Err(rtsp_err(format!(
                "failed to create VA-API hw device (error {ret}); \
                 is libva + intel-media-driver installed?"
            )));
        }
        Ok(Self { ptr })
    }

    fn as_ptr(&self) -> *mut ffmpeg::ffi::AVBufferRef {
        self.ptr
    }
}

impl Drop for VaapiDevice {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffmpeg::ffi::av_buffer_unref(&mut self.ptr);
            }
        }
    }
}

/// H.264 decoder using Intel VA-API hardware acceleration.
///
/// Creates a VA-API hardware device context (RAII via [`VaapiDevice`]),
/// wires it into the codec context so ffmpeg auto-selects `h264_vaapi`,
/// and transfers decoded frames from GPU to CPU before scaling to RGB.
pub(super) struct H264VaapiDecoder {
    decoder: ffmpeg::codec::decoder::Video,
    scaler: Option<ffmpeg::software::scaling::Context>,
    hw_pixfmt: ffmpeg::format::Pixel,
    _hw_device: VaapiDevice,
}

impl H264VaapiDecoder {
    fn new() -> Result<Self, ManaError> {
        let codec = ffmpeg::codec::decoder::find(ffmpeg::codec::Id::H264)
            .ok_or_else(|| rtsp_err("H.264 codec not available"))?;

        let hw_pixfmt = find_vaapi_pixfmt(&codec)
            .ok_or_else(|| rtsp_err("VA-API not available for H.264 codec on this system"))?;

        let hw_device = VaapiDevice::create()?;

        let mut ctx = ffmpeg::codec::Context::new();
        unsafe {
            // av_buffer_ref: codec ctx takes its own reference so both the
            // decoder drop and VaapiDevice::drop can safely av_buffer_unref.
            let hw_ctx_ref = ffmpeg::ffi::av_buffer_ref(hw_device.as_ptr());
            if hw_ctx_ref.is_null() {
                return Err(rtsp_err("failed to ref VA-API hw device buffer"));
            }
            (*ctx.as_mut_ptr()).hw_device_ctx = hw_ctx_ref;
            (*ctx.as_mut_ptr()).opaque = ffmpeg::ffi::AVPixelFormat::from(hw_pixfmt) as i32 as usize
                as *mut std::ffi::c_void;
            (*ctx.as_mut_ptr()).get_format = Some(vaapi_get_format);
        }

        let decoder = ffmpeg::codec::decoder::Decoder(ctx)
            .open_as(codec)
            .map_err(|e| rtsp_err(format!("open H.264 VA-API decoder: {e}")))?
            .video()
            .map_err(|_| rtsp_err("not a video decoder"))?;

        Ok(Self {
            decoder,
            scaler: None,
            hw_pixfmt,
            _hw_device: hw_device,
        })
    }

    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError> {
        let pkt = ffmpeg::codec::packet::Packet::copy(data);
        self.decoder
            .send_packet(&pkt)
            .map_err(|e| rtsp_err(format!("send_packet: {e}")))?;

        let mut decoded = ffmpeg::util::frame::video::Video::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {}
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::util::error::EAGAIN => {
                    break
                }
                Err(e) => return Err(rtsp_err(format!("decode: {e}"))),
            }

            if decoded.format() == self.hw_pixfmt {
                let mut cpu_frame = ffmpeg::util::frame::video::Video::empty();
                let ret = unsafe {
                    ffmpeg::ffi::av_hwframe_transfer_data(
                        cpu_frame.as_mut_ptr(),
                        decoded.as_ptr(),
                        0,
                    )
                };
                if ret < 0 {
                    return Err(rtsp_err(format!("hwframe_transfer failed: {ret}")));
                }
                decoded = cpu_frame;
            }

            let img = scale_to_rgb_inner(&mut self.scaler, &decoded)?;
            publish_frame(Arc::new(img), url, state, frame_count);
            decoded = ffmpeg::util::frame::video::Video::empty();
        }
        Ok(())
    }
}

fn find_vaapi_pixfmt(codec: &ffmpeg::codec::codec::Codec) -> Option<ffmpeg::format::Pixel> {
    let mut i = 0;
    loop {
        unsafe {
            let hw_config = ffmpeg::ffi::avcodec_get_hw_config(codec.as_ptr(), i);
            if !hw_config.is_null() {
                let methods = (*hw_config).methods as i32;
                let is_hw_device_ctx =
                    (methods & ffmpeg::ffi::AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX as i32) != 0;
                if is_hw_device_ctx
                    && (*hw_config).device_type
                        == ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI
                {
                    return Some((*hw_config).pix_fmt.into());
                }
            } else {
                return None;
            }
        }
        i += 1;
    }
}

unsafe extern "C" fn vaapi_get_format(
    ctx: *mut ffmpeg::ffi::AVCodecContext,
    pix_fmts: *const ffmpeg::ffi::AVPixelFormat,
) -> ffmpeg::ffi::AVPixelFormat {
    let wanted = unsafe { (*ctx).opaque as i32 };
    let mut p = pix_fmts;
    while unsafe { *p } != ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE {
        if unsafe { *p } as i32 == wanted {
            return unsafe { *p };
        }
        p = unsafe { p.add(1) };
    }
    ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE
}

impl H264Decode for H264VaapiDecoder {
    fn new() -> Result<Self, ManaError> {
        H264VaapiDecoder::new()
    }

    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError> {
        H264VaapiDecoder::decode_and_publish(self, data, state, url, frame_count)
    }
}
