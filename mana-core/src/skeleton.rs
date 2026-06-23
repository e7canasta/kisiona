//! COCO-Pose skeleton topology and palette indices.
//!
//! These constants encode domain knowledge about the COCO keypoint
//! skeletal model. They are kept in `mana-core` (the Shared Kernel)
//! so that evaluation metrics, pose decoders, and visualizers all
//! share a single source of truth.

/// COCO-Pose skeleton: pairs of keypoint indices forming bone connections.
pub const COCO_SKELETON: [[usize; 2]; 19] = [
    [15, 13],
    [13, 11],
    [16, 14],
    [14, 12],
    [11, 12],
    [5, 11],
    [6, 12],
    [5, 6],
    [5, 7],
    [6, 8],
    [7, 9],
    [8, 10],
    [1, 2],
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
];

/// Limb color indices into the Ultralytics pose palette.
pub const COCO_LIMB_COLORS: [usize; 19] = [
    0, 0, 0, 0, 7, 7, 7, 9, 9, 9, 9, 9, 16, 16, 16, 16, 16, 16, 16,
];

/// Keypoint color indices into the Ultralytics pose palette.
pub const COCO_KPT_COLORS: [usize; 17] = [16, 16, 16, 16, 16, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0, 0];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeleton_indices_in_bounds() {
        for &[a, b] in &COCO_SKELETON {
            assert!(a < 17, "skeleton index {a} out of range (>= 17)");
            assert!(b < 17, "skeleton index {b} out of range (>= 17)");
        }
        for &c in &COCO_LIMB_COLORS {
            assert!(c < 20, "limb color index {c} out of range");
        }
        for &c in &COCO_KPT_COLORS {
            assert!(c < 20, "kpt color index {c} out of range");
        }
    }
}
