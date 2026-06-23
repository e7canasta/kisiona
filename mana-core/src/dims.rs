//! Value object for 2D image dimensions `(height, width)`.
//!
//! Replaces bare `(u32, u32)` tuples throughout the codebase, ensuring
//! that height and width are never confused and providing a clear vocabulary
//! for the domain (imgsz, orig_shape, inference_shape).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Two-dimensional pixel dimensions with height first (row-major convention).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dims {
    /// Height in pixels (rows).
    pub h: u32,
    /// Width in pixels (columns).
    pub w: u32,
}

impl Dims {
    /// Create from `(height, width)`.
    #[inline]
    #[must_use]
    pub const fn new(h: u32, w: u32) -> Self {
        Self { h, w }
    }

    /// Area in pixels (`h × w`).
    #[inline]
    #[must_use]
    pub fn area(self) -> u64 {
        self.h as u64 * self.w as u64
    }

    /// Larger of the two dimensions.
    #[inline]
    #[must_use]
    pub fn max_dim(self) -> u32 {
        self.h.max(self.w)
    }
}

impl From<(u32, u32)> for Dims {
    #[inline]
    fn from((h, w): (u32, u32)) -> Self {
        Self { h, w }
    }
}

impl From<Dims> for (u32, u32) {
    #[inline]
    fn from(d: Dims) -> Self {
        (d.h, d.w)
    }
}

impl Serialize for Dims {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        [self.h, self.w].serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Dims {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let [h, w] = <[u32; 2]>::deserialize(deserializer)?;
        Ok(Self { h, w })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_tuple_roundtrips() {
        let d = Dims::from((480, 640));
        assert_eq!(d.h, 480);
        assert_eq!(d.w, 640);
        let (h, w): (u32, u32) = d.into();
        assert_eq!((h, w), (480, 640));
    }

    #[test]
    fn area() {
        assert_eq!(Dims::new(480, 640).area(), 307200);
    }

    #[test]
    fn max_dim() {
        assert_eq!(Dims::new(480, 640).max_dim(), 640);
    }

    #[test]
    fn serde_roundtrip() {
        let d = Dims::new(1080, 1920);
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(json, "[1080,1920]");
        let d2: Dims = serde_json::from_str(&json).unwrap();
        assert_eq!(d, d2);
    }
}
