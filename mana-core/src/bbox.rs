//! Axis-aligned bounding box in image coordinates.
//!
//! Every `[x1, y1, x2, y2]` array in the codebase that carries bbox semantics
//! should eventually migrate to this type.

/// An axis-aligned bounding box.
///
/// Invariants enforced at construction / validation:
/// - All four coordinates must be finite (`is_finite()`).
/// - `x2 > x1` and `y2 > y1` (non-degenerate).
///
/// These invariants are *not* enforced by the `Default` or `From<[f32;4]>`
/// conversions — those are trusted constructors for the hot path.  Call
/// [`Self::is_valid`] at domain boundaries.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bbox {
    /// Left edge (minimum x).
    pub x1: f32,
    /// Top edge (minimum y).
    pub y1: f32,
    /// Right edge (maximum x).
    pub x2: f32,
    /// Bottom edge (maximum y).
    pub y2: f32,
}

impl Bbox {
    /// Create from individual coordinates.  No validation — use
    /// [`Self::validate`] at boundaries.
    #[must_use]
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Bbox width (`x2 - x1`).  May be negative if degenerate.
    #[must_use]
    pub fn width(&self) -> f32 {
        self.x2 - self.x1
    }

    /// Bbox height (`y2 - y1`).  May be negative if degenerate.
    #[must_use]
    pub fn height(&self) -> f32 {
        self.y2 - self.y1
    }

    /// Bbox area (`width * height`).  Non-negative only for valid boxes.
    #[must_use]
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    /// `true` when all four coordinates are finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.x1.is_finite()
            && self.y1.is_finite()
            && self.x2.is_finite()
            && self.y2.is_finite()
    }

    /// `true` when `x2 <= x1` or `y2 <= y1`.
    #[must_use]
    pub fn is_degenerate(&self) -> bool {
        self.x2 <= self.x1 || self.y2 <= self.y1
    }

    /// `true` when the bbox is finite and non-degenerate.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        is_valid_bbox(&self.as_array())
    }

    /// Clamp the bbox to lie within an image of dimensions `(w, h)`.
    /// Degenerate boxes (x2 <= x1 or y2 <= y1 after clamping) are
    /// collapsed to a single point.
    #[must_use]
    pub fn clip_to(&self, w: u32, h: u32) -> Self {
        let wf = w as f32;
        let hf = h as f32;
        Self {
            x1: self.x1.clamp(0.0, wf),
            y1: self.y1.clamp(0.0, hf),
            x2: self.x2.clamp(0.0, wf),
            y2: self.y2.clamp(0.0, hf),
        }
    }

    /// Return as a `[x1, y1, x2, y2]` array — the legacy wire format.
    #[must_use]
    pub fn as_array(&self) -> [f32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }
}

impl From<[f32; 4]> for Bbox {
    fn from(a: [f32; 4]) -> Self {
        Self {
            x1: a[0],
            y1: a[1],
            x2: a[2],
            y2: a[3],
        }
    }
}

impl From<Bbox> for [f32; 4] {
    fn from(b: Bbox) -> Self {
        [b.x1, b.y1, b.x2, b.y2]
    }
}

impl From<crate::results::BboxJson> for Bbox {
    fn from(j: crate::results::BboxJson) -> Self {
        Self {
            x1: j.x1,
            y1: j.y1,
            x2: j.x2,
            y2: j.y2,
        }
    }
}

impl From<Bbox> for crate::results::BboxJson {
    fn from(b: Bbox) -> Self {
        Self {
            x1: b.x1,
            y1: b.y1,
            x2: b.x2,
            y2: b.y2,
        }
    }
}

impl From<&Bbox> for crate::results::BboxJson {
    fn from(b: &Bbox) -> Self {
        Self {
            x1: b.x1,
            y1: b.y1,
            x2: b.x2,
            y2: b.y2,
        }
    }
}

/// Validate a raw `[x1, y1, x2, y2]` array using the same rules as
/// [`Bbox::is_valid`].  Useful for wire-format validation in crates
/// that cannot depend on `mana_core`.
#[must_use]
pub fn is_valid_bbox(coords: &[f32; 4]) -> bool {
    coords[0].is_finite()
        && coords[1].is_finite()
        && coords[2].is_finite()
        && coords[3].is_finite()
        && coords[2] > coords[0]
        && coords[3] > coords[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_bbox() {
        let b = Bbox::new(10.0, 20.0, 100.0, 200.0);
        assert!(b.is_finite());
        assert!(!b.is_degenerate());
        assert!(b.is_valid());
        assert!((b.width() - 90.0).abs() < 0.001);
        assert!((b.height() - 180.0).abs() < 0.001);
        assert!((b.area() - 16200.0).abs() < 0.1);
    }

    #[test]
    fn degenerate_x2_le_x1() {
        let b = Bbox::new(10.0, 20.0, 10.0, 200.0);
        assert!(b.is_degenerate());
        assert!(!b.is_valid());
    }

    #[test]
    fn degenerate_x2_lt_x1() {
        let b = Bbox::new(100.0, 20.0, 10.0, 200.0);
        assert!(b.is_degenerate());
        assert!(!b.is_valid());
    }

    #[test]
    fn degenerate_y2_le_y1() {
        let b = Bbox::new(10.0, 200.0, 100.0, 200.0);
        assert!(b.is_degenerate());
        assert!(!b.is_valid());
    }

    #[test]
    fn nan_makes_invalid() {
        let b = Bbox::new(f32::NAN, 20.0, 100.0, 200.0);
        assert!(!b.is_finite());
        assert!(!b.is_valid());
    }

    #[test]
    fn clip_to_confines_box() {
        let b = Bbox::new(-10.0, -5.0, 1920.0, 1100.0);
        let clipped = b.clip_to(1920, 1080);
        assert_eq!(clipped, Bbox::new(0.0, 0.0, 1920.0, 1080.0));
    }

    #[test]
    fn roundtrip_array() {
        let a: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let b = Bbox::from(a);
        assert_eq!(b.as_array(), a);
        let back: [f32; 4] = b.into();
        assert_eq!(back, a);
    }

    #[test]
    fn default_is_all_zeros() {
        let b = Bbox::default();
        assert_eq!(b.as_array(), [0.0; 4]);
        // (0,0)-(0,0) is degenerate
        assert!(b.is_degenerate());
    }

    #[test]
    fn is_valid_bbox_free_fn() {
        assert!(is_valid_bbox(&[1.0, 2.0, 3.0, 4.0]));
        assert!(!is_valid_bbox(&[3.0, 4.0, 1.0, 2.0])); // x2 <= x1
        assert!(!is_valid_bbox(&[0.0, 0.0, 0.0, 0.0])); // degenerate
        assert!(!is_valid_bbox(&[f32::NAN, 0.0, 1.0, 1.0])); // NaN
    }
}
