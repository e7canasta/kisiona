//! Per-detection crop batch — published on `mana/crops/<node>`.
//!
//! One [`CropBatchMsg`] per frame, carrying up to [`MAX_CROPS`] crops of
//! the canonical [`CROP_W`] × [`CROP_H`] RGB8 size.  Downstream classifiers
//! (ResNet/EfficientNet/ViT) accept that shape directly with no resize.

/// Canonical crop width (matches common classifier input sizes).
pub const CROP_W: u32 = 224;

/// Canonical crop height.
pub const CROP_H: u32 = 224;

/// Bytes per crop: `W × H × 3` (RGB8).
pub const CROP_BYTES: usize = (CROP_W as usize) * (CROP_H as usize) * 3;

/// Maximum crops carried per frame.  Above this, the rest are dropped and
/// a warning event is emitted.
pub const MAX_CROPS: usize = 32;

/// Metadata for one crop — class, confidence, source bbox.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CropMeta {
    /// Detection index within the parent frame's `DetectionMsg`.
    pub det_index: u16,
    /// Class id.
    pub class_id: u16,
    /// Confidence in `[0, 1]`.
    pub confidence: f32,
    /// xyxy bbox in the original frame's coordinate space.
    pub src_bbox: [f32; 4],
}

// NOTE: no `bytemuck::Pod` derive here.  Same reason as `FrameMsg`:
// trailing padding from struct alignment 8 vs explicit field total not
// a multiple of 8.  See the note on `FrameMsg`.
/// All crops produced by one frame.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CropBatchMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since unix epoch when the parent frame was assembled.
    pub timestamp_ns: u64,
    /// Width of the source frame (in pixels).
    pub frame_w: u32,
    /// Height of the source frame (in pixels).
    pub frame_h: u32,
    /// Number of valid crops in [`Self::metas`] / [`Self::data`].
    pub count: u32,
    /// Crop width (always [`CROP_W`] in v1, kept here for forward-compat).
    pub crop_w: u32,
    /// Crop height (always [`CROP_H`] in v1).
    pub crop_h: u32,
    /// Pixel layout — currently always RGB8 (`0`).
    pub pixel_format: u8,
    /// Padding so `metas` lands on an 8-byte boundary.
    pub _pad: [u8; 7],
    /// Per-crop metadata, first [`Self::count`] entries are valid.
    pub metas: [CropMeta; MAX_CROPS],
    /// Concatenated crop bytes — crop `i` lives at `data[i*CROP_BYTES..]`.
    pub data: [u8; MAX_CROPS * CROP_BYTES],
}

impl CropBatchMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Slice into the bytes of crop `i`.
    pub fn crop_bytes(&self, i: usize) -> &[u8] {
        let start = i * CROP_BYTES;
        &self.data[start..start + CROP_BYTES]
    }

    /// Mutable slice into the bytes of crop `i` (for the publisher side).
    pub fn crop_bytes_mut(&mut self, i: usize) -> &mut [u8] {
        let start = i * CROP_BYTES;
        &mut self.data[start..start + CROP_BYTES]
    }

    /// Valid metadata slice.
    pub fn metas(&self) -> &[CropMeta] {
        &self.metas[..self.count as usize]
    }
}

impl Default for CropBatchMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            crop_w: CROP_W,
            crop_h: CROP_H,
            pixel_format: 0,
            _pad: [0; 7],
            metas: [CropMeta::default(); MAX_CROPS],
            data: [0; MAX_CROPS * CROP_BYTES],
        }
    }
}

impl core::fmt::Debug for CropBatchMsg {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CropBatchMsg")
            .field("schema_version", &self.schema_version)
            .field("frame_index", &self.frame_index)
            .field("timestamp_ns", &self.timestamp_ns)
            .field("frame_w", &self.frame_w)
            .field("frame_h", &self.frame_h)
            .field("count", &self.count)
            .field("crop_w", &self.crop_w)
            .field("crop_h", &self.crop_h)
            .field("metas", &&self.metas[..self.count as usize])
            .field("data", &"<…>")
            .finish()
    }
}
