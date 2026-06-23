//! Prototype mask tensor and coefficient → logit combination.

use ndarray::{ArrayView1, ArrayView2};

/// Reshaped proto tensor ready for mask decoding.
///
/// Wraps the `[nm, mh*mw]` prototype channels view together with
/// spatial dimensions so callers pass a single handle instead of
/// (matrix, width, height) tuples.
///
/// Construct via [`ProtoTensor::new`]; the constructor validates that
/// spatial dimensions match the underlying data.
#[derive(Clone, Copy)]
pub struct ProtoTensor<'a> {
    matrix: ArrayView2<'a, f32>,
    width: u32,
    height: u32,
}

impl<'a> ProtoTensor<'a> {
    /// Build a [`ProtoTensor`] from raw data and a `[1, nm, mh, mw]` shape.
    pub fn new(data: &'a [f32], shape: &[usize]) -> Option<Self> {
        if shape.len() != 4 || shape[0] != 1 {
            return None;
        }
        let channels = shape[1];
        let height = shape[2] as u32;
        let width = shape[3] as u32;
        if channels == 0 || width == 0 || height == 0 {
            return None;
        }
        let matrix = ArrayView2::from_shape((channels, (width * height) as usize), data).ok()?;
        Some(Self {
            matrix,
            width,
            height,
        })
    }

    /// Number of prototype channels (e.g. 32 for YOLO segment models).
    pub fn channels(&self) -> usize {
        self.matrix.nrows()
    }

    /// Proto spatial width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Proto spatial height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }
}

/// Owned proto tensor stored in [`PostprocessInput`](super::super::PostprocessInput)
/// and carried through the postprocessor pipeline.
///
/// Replaces the error-prone `(Option<Vec<f32>>, Option<Vec<usize>>)` pair
/// that allowed `(None, Some)` and `(Some, None)` invalid states.
/// A `None` on the outer `Option` means "no proto tensor" (e.g. detect-only
/// model); a `Some` is always a valid `[1, nm, mh, mw]` tensor.
#[derive(Clone, Debug)]
pub struct ProtoTensorOwned {
    data: Vec<f32>,
    channels: usize,
    width: u32,
    height: u32,
}

impl ProtoTensorOwned {
    /// Build a [`ProtoTensorOwned`] from owned data and a `[1, nm, mh, mw]` shape.
    ///
    /// Returns `None` if the shape is unexpected, any dimension is zero, or
    /// the data length does not match the shape product.
    pub fn new(data: Vec<f32>, shape: &[usize]) -> Option<Self> {
        if shape.len() != 4 || shape[0] != 1 {
            return None;
        }
        let channels = shape[1];
        let height = shape[2] as u32;
        let width = shape[3] as u32;
        if channels == 0 || width == 0 || height == 0 {
            return None;
        }
        let expected = channels * (width as usize) * (height as usize);
        if data.len() != expected {
            return None;
        }
        Some(Self {
            data,
            channels,
            width,
            height,
        })
    }

    /// Number of prototype channels (e.g. 32 for YOLO segment models).
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Proto spatial width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Proto spatial height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Borrowed view for use with functions that accept [`ProtoTensor`].
    #[inline]
    pub fn as_ref(&self) -> ProtoTensor<'_> {
        ProtoTensor::new(
            &self.data,
            &[1, self.channels, self.height as usize, self.width as usize],
        )
        .expect("ProtoTensorOwned invariant: construction validated shape and data length")
    }

    /// Raw data slice for passing to functions that need `&[f32]`.
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}

/// Combine mask coefficients with prototype channels via dot product.
///
/// Returns the raw logits (before sigmoid).  Use
/// [`decode_inference_mask`](super::decode_inference_mask) or
/// [`decode_original_mask`](super::decode_original_mask) to produce a
/// binary mask image.
#[must_use]
pub fn combine_proto_logits(coefficients: &[f32], proto: &ProtoTensor<'_>) -> Vec<f32> {
    ArrayView1::from(coefficients)
        .dot(&proto.matrix)
        .into_raw_vec_and_offset()
        .0
}
