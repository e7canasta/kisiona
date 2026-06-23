//! Unified output tensor shape parser.
//!
//! Shared by detect, pose, and segment postprocessors.  Auto-detects
//! the layout (transposed or not) and returns the number of predictions
//! and whether the data is in row-major `[preds, features]` order.

/// Result of parsing a YOLO model output shape.
///
/// `num_preds` is the number of grid predictions (e.g. 8400).
/// `is_transposed` is `true` when the data layout is `[preds, features]`
/// (row-major) rather than `[features, preds]` (column-major).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedShape {
    pub num_preds: usize,
    pub is_transposed: bool,
}

/// Parse a 2D or 3D model output shape, auto-detecting layout.
///
/// # Heuristic
///
/// When one dimension is `< 5` it must be the prediction count
/// (features are at least `4 + 1`).  Otherwise the smaller dimension
/// is features and the larger is predictions.
pub(crate) fn parse_shape(shape: &[usize]) -> ParsedShape {
    match shape.len() {
        2 => {
            let (a, b) = (shape[0], shape[1]);
            if a < 5 && b < 5 {
                return ParsedShape {
                    num_preds: 0,
                    is_transposed: false,
                };
            }
            if a < b {
                ParsedShape {
                    num_preds: b,
                    is_transposed: false,
                }
            } else {
                ParsedShape {
                    num_preds: a,
                    is_transposed: true,
                }
            }
        }
        3 => {
            let (a, b) = (shape[1], shape[2]);
            if a < 5 && b < 5 {
                return ParsedShape {
                    num_preds: 0,
                    is_transposed: false,
                };
            }
            // If one dim < 5 it's predictions; the other (>= 5) is features.
            // Otherwise the larger dim is the feature axis, so the layout is
            // transposed iff `a >= b`.
            let is_transposed = if a < 5 && b >= 5 {
                true
            } else if b < 5 && a >= 5 {
                false
            } else {
                a >= b
            };
            let num_preds = if is_transposed { a } else { b };
            ParsedShape {
                num_preds,
                is_transposed,
            }
        }
        _ => ParsedShape {
            num_preds: 0,
            is_transposed: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_features_preds() {
        let s = parse_shape(&[1, 84, 8400]);
        assert_eq!(s.num_preds, 8400);
        assert!(!s.is_transposed);
    }

    #[test]
    fn transposed_preds_features() {
        let s = parse_shape(&[1, 8400, 84]);
        assert_eq!(s.num_preds, 8400);
        assert!(s.is_transposed);
    }

    #[test]
    fn small_test_shape() {
        let s = parse_shape(&[1, 5, 3]);
        assert_eq!(s.num_preds, 3);
        assert!(!s.is_transposed);
    }

    #[test]
    fn small_test_shape_transposed() {
        let s = parse_shape(&[1, 2, 5]);
        assert_eq!(s.num_preds, 2);
        assert!(s.is_transposed);
    }
}
