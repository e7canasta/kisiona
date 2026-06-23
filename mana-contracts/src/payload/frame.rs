//! Raw decoded frame payload — fixed-size buffer for `mana/frames/<node>`.
//!
//! HEAVY: each [`FrameMsg`] occupies [`FRAME_MAX_BYTES`] in shared memory
//! regardless of the actual frame resolution.  The publisher pre-allocates
//! several slots so total SHM is `FRAME_MAX_BYTES × ring_depth × publishers`.
//! Activate the `frames` feature only when the consumer needs raw pixel data.

/// Maximum supported frame width in pixels.  Sized for FullHD IP cameras.
pub const FRAME_MAX_W: u32 = 1920;

/// Maximum supported frame height in pixels.
pub const FRAME_MAX_H: u32 = 1080;

/// Bytes reserved per frame slot: `W × H × 3` (RGB8).
pub const FRAME_MAX_BYTES: usize = (FRAME_MAX_W as usize) * (FRAME_MAX_H as usize) * 3;

/// Pixel layout of the bytes inside [`FrameMsg::buf`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PixelFormat {
    /// 8-bit interleaved R,G,B.
    #[default]
    Rgb8 = 0,
    /// 8-bit interleaved B,G,R.
    Bgr8 = 1,
    /// 8-bit single-channel luminance.
    Gray8 = 2,
}

/// A single decoded frame published on `mana/frames/<node_id>`.
///
/// Only `buf[..bytes_used]` carries valid pixel data.  Subscribers should
/// check [`Self::schema_version`] before interpreting any fields.
// NOTE: no `bytemuck::Pod` derive here.  The struct has 4 bytes of
// trailing padding (struct alignment is 8 because of `timestamp_ns: u64`,
// but the explicit fields total 6_220_844 bytes — 4 short of a multiple
// of 8).  Fixing the layout would change the wire size; current
// consumers (`mana_engine::bus_publisher::publish_frame_job`) write the
// SHM slot via `loan_uninit` + raw pointers, so they're agnostic to
// trailing padding bytes.  When `mana-bus-zenoh` learns to route frames
// (roadmap), revisit with an explicit `_pad_tail` field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FrameMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since unix epoch when this frame was assembled.
    pub timestamp_ns: u64,
    /// Actual frame width (≤ [`FRAME_MAX_W`]).
    pub w: u32,
    /// Actual frame height (≤ [`FRAME_MAX_H`]).
    pub h: u32,
    /// Bytes per row (`w * channels` for the chosen [`PixelFormat`]).
    pub stride: u32,
    /// Valid bytes inside [`Self::buf`] (`stride * h`).
    pub bytes_used: u32,
    /// Pixel layout — stored as `u8` so the struct stays `repr(C)`-clean.
    pub pixel_format: u8,
    /// Padding so `buf` lands on an 8-byte boundary.
    pub _pad: [u8; 7],
    /// Raw pixel data.  Only the first `bytes_used` bytes are meaningful.
    pub buf: [u8; FRAME_MAX_BYTES],
}

impl FrameMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Valid pixel slice (`&self.buf[..self.bytes_used]`).
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.bytes_used as usize]
    }
}

impl Default for FrameMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            w: 0,
            h: 0,
            stride: 0,
            bytes_used: 0,
            pixel_format: PixelFormat::Rgb8 as u8,
            _pad: [0; 7],
            buf: [0; FRAME_MAX_BYTES],
        }
    }
}

impl core::fmt::Debug for FrameMsg {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FrameMsg")
            .field("schema_version", &self.schema_version)
            .field("frame_index", &self.frame_index)
            .field("timestamp_ns", &self.timestamp_ns)
            .field("w", &self.w)
            .field("h", &self.h)
            .field("stride", &self.stride)
            .field("bytes_used", &self.bytes_used)
            .field("pixel_format", &self.pixel_format)
            .field("buf", &"<…>")
            .finish()
    }
}
