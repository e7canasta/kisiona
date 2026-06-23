//! Polygon simplification and measurement.
//!
//! Implements the Ramer-Douglas-Peucker algorithm for approximating a
//! contour with fewer vertices, and arc length calculation.

/// Distance from point `p` to the line segment `a→b`.
fn point_line_distance(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        let adx = px - ax;
        let ady = py - ay;
        return adx.hypot(ady);
    }
    let t = ((px - ax) * dx + (py - ay) * dy) / len_sq;
    let proj_x = ax + t * dx;
    let proj_y = ay + t * dy;
    (px - proj_x).hypot(py - proj_y)
}

/// Euclidean distance between two points.
fn distance(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    (ax - bx).hypot(ay - by)
}

/// Compute the length of a contour arc.
///
/// If `closed` is `true`, the distance from the last point back to the
/// first is included.
#[must_use]
pub fn arc_length(points: &[(u32, u32)], closed: bool) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut len = 0.0;
    for w in points.windows(2) {
        len += distance(w[0].0 as f64, w[0].1 as f64, w[1].0 as f64, w[1].1 as f64);
    }
    if closed && points.len() > 2 {
        let f = points[0];
        let l = points[points.len() - 1];
        len += distance(f.0 as f64, f.1 as f64, l.0 as f64, l.1 as f64);
    }
    len
}

/// Simplify a contour using the Ramer-Douglas-Peucker algorithm.
///
/// Returns a subset of the input points that approximates the original
/// contour within `epsilon` pixels.  Smaller `epsilon` preserves more
/// detail; larger values produce a coarser polygon.
///
/// If `closed` is `true`, the contour is treated as a closed polygon
/// (the start and end points are connected).
///
/// # Panics
///
/// Panics if `epsilon <= 0.0`.
#[must_use]
pub fn approximate_polygon_dp(
    points: &[(u32, u32)],
    epsilon: f64,
    closed: bool,
) -> Vec<(u32, u32)> {
    assert!(epsilon > 0.0, "epsilon must be positive");
    if points.len() <= 2 {
        return points.to_vec();
    }

    let end = points.len() - 1;
    let lx = points[0].0 as f64;
    let ly = points[0].1 as f64;
    let rx = points[end].0 as f64;
    let ry = points[end].1 as f64;

    let mut dmax = 0.0;
    let mut index = 0;
    for (i, p) in points
        .iter()
        .enumerate()
        .skip(1)
        .take(end.saturating_sub(1))
    {
        let d = point_line_distance(p.0 as f64, p.1 as f64, lx, ly, rx, ry);
        if d > dmax {
            index = i;
            dmax = d;
        }
    }

    let mut result = if dmax > epsilon {
        let mut left = approximate_polygon_dp(&points[0..=index], epsilon, false);
        let right = approximate_polygon_dp(&points[index..=end], epsilon, false);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![points[0], points[end]]
    };

    if closed {
        result.pop();
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_length_simple() {
        let pts = [(0u32, 0u32), (3, 0), (3, 4)];
        let len = arc_length(&pts, false);
        assert!((len - 7.0).abs() < 0.001);
    }

    #[test]
    fn arc_length_closed_adds_closing_segment() {
        let pts = [(0u32, 0u32), (3, 0), (3, 4)];
        let open = arc_length(&pts, false);
        let closed = arc_length(&pts, true);
        assert!(closed > open);
    }

    #[test]
    fn dp_straight_line_collapses() {
        let pts = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)];
        let approx = approximate_polygon_dp(&pts, 0.5, false);
        assert_eq!(approx.len(), 2);
        assert_eq!(approx[0], (0, 0));
        assert_eq!(approx[1], (4, 0));
    }

    #[test]
    fn dp_epsilon_zero_panics() {
        let result =
            std::panic::catch_unwind(|| approximate_polygon_dp(&[(0, 0), (1, 1)], 0.0, false));
        assert!(result.is_err());
    }

    #[test]
    fn dp_closed_removes_duplicate_endpoint() {
        let pts = [(0, 0), (1, 1), (2, 0), (0, 0)];
        let approx = approximate_polygon_dp(&pts, 2.0, true);
        assert!(approx.len() <= 3);
    }
}
