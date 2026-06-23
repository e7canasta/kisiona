//! Contour extraction from binary images.
//!
//! Uses Moore-Neighbor boundary tracing to find the outer perimeter of
//! each 4-connected foreground region.  Only non-zero pixels are considered
//! foreground.  Holes are not traced (simpler, sufficient for YOLO mask blobs).

use image::GrayImage;

/// A single contour — an ordered sequence of boundary pixel coordinates.
#[derive(Debug, Clone)]
pub struct Contour {
    /// Boundary pixels in clockwise order.
    pub points: Vec<(u32, u32)>,
}

/// Extract outer contours from a binary (0/255) grayscale image.
///
/// Allocates internal scratch buffers.  For repeated calls on same-size
/// images, use [`find_contours_buffered`] to reuse allocations.
#[must_use]
pub fn find_contours(image: &GrayImage) -> Vec<Contour> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let mut visited = vec![false; w * h];
    find_contours_raw(image.as_raw(), w, h, &mut visited)
}

/// Extract outer contours with a reusable `visited` buffer.
///
/// The buffer is resized (but not shrunk), so it amortises to zero
/// allocations after the first frame.  `image.width() * image.height()`
/// must not change between calls.
#[must_use]
pub fn find_contours_buffered(image: &GrayImage, visited: &mut Vec<bool>) -> Vec<Contour> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let len = w * h;
    if visited.len() < len {
        visited.resize(len, false);
    } else {
        visited[..len].fill(false);
    }
    find_contours_raw(image.as_raw(), w, h, visited)
}

fn find_contours_raw(raw: &[u8], w: usize, h: usize, visited: &mut [bool]) -> Vec<Contour> {
    let mut contours = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let i = x + y * w;
            if raw[i] == 0 || visited[i] {
                continue;
            }
            let contour = trace_boundary(raw, w, h, x, y, i, visited);
            flood_fill(raw, w, h, x, y, visited);
            if !contour.points.is_empty() {
                contours.push(contour);
            }
        }
    }

    contours
}

fn flood_fill(
    raw: &[u8],
    w: usize,
    h: usize,
    start_x: usize,
    start_y: usize,
    visited: &mut [bool],
) {
    let adj = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];

    let interior_start = adj.iter().find_map(|(dx, dy)| {
        let nx = start_x as i32 + dx;
        let ny = start_y as i32 + dy;
        if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
            return None;
        }
        let i = nx as usize + ny as usize * w;
        if raw[i] > 0 && !visited[i] {
            Some((nx as usize, ny as usize))
        } else {
            None
        }
    });

    let start = match interior_start {
        Some(p) => p,
        None => return,
    };

    let mut stack = vec![start];
    while let Some((x, y)) = stack.pop() {
        let i = x + y * w;
        if visited[i] || raw[i] == 0 {
            continue;
        }
        visited[i] = true;
        let ix = x as i32;
        let iy = y as i32;
        for (dx, dy) in &adj {
            let nx = ix + dx;
            let ny = iy + dy;
            if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                stack.push((nx as usize, ny as usize));
            }
        }
    }
}

fn trace_boundary(
    raw: &[u8],
    w: usize,
    h: usize,
    start_x: usize,
    start_y: usize,
    start_i: usize,
    visited: &mut [bool],
) -> Contour {
    visited[start_i] = true;

    let mut points = Vec::new();
    points.push((start_x as u32, start_y as u32));

    let dirs: [(i32, i32); 8] = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];

    let mut cx = start_x as i32;
    let mut cy = start_y as i32;
    let mut dir = 7;

    let max_iters = w * h * 4;

    for _iter in 0..max_iters {
        let mut found = false;
        for k in 0..8 {
            let nd = (dir + k) % 8;
            let (dx, dy) = dirs[nd];
            let nx = cx + dx;
            let ny = cy + dy;

            if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                continue;
            }
            let ni = nx as usize + ny as usize * w;
            if raw[ni] > 0 {
                visited[ni] = true;
                points.push((nx as u32, ny as u32));
                cx = nx;
                cy = ny;
                dir = (nd + 5) % 8;
                found = true;
                break;
            }
        }

        if !found {
            break;
        }
        if cx == start_x as i32 && cy == start_y as i32 {
            break;
        }
    }

    Contour { points }
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Luma};

    fn make_mask(w: u32, h: u32, fg: &[(u32, u32)]) -> GrayImage {
        let mut img = GrayImage::from_pixel(w, h, Luma([0]));
        for &(x, y) in fg {
            img.put_pixel(x, y, Luma([255]));
        }
        img
    }

    #[test]
    fn empty_image() {
        let img = GrayImage::from_pixel(10, 10, Luma([0]));
        assert!(super::find_contours(&img).is_empty());
    }

    #[test]
    fn single_pixel() {
        let img = make_mask(10, 10, &[(5, 5)]);
        let contours = super::find_contours(&img);
        assert_eq!(contours.len(), 1);
        assert_eq!(contours[0].points.len(), 1);
    }

    #[test]
    fn small_square() {
        let fg: Vec<_> = (3..7).flat_map(|x| (3..7).map(move |y| (x, y))).collect();
        let img = make_mask(10, 10, &fg);
        let contours = super::find_contours(&img);
        assert_eq!(contours.len(), 1);
        assert!(contours[0].points.len() >= 8, "square border >= 8 points");
    }

    #[test]
    fn two_separate_blobs() {
        let mut fg = Vec::new();
        fg.extend((2..4).flat_map(|x| (2..4).map(move |y| (x, y))));
        fg.extend((6..8).flat_map(|x| (6..8).map(move |y| (x, y))));
        let img = make_mask(10, 10, &fg);
        let contours = super::find_contours(&img);
        assert_eq!(contours.len(), 2);
    }

    #[test]
    fn buffered_reuse() {
        let mut fg = Vec::new();
        fg.extend((2..4).flat_map(|x| (2..4).map(move |y| (x, y))));
        let img = make_mask(10, 10, &fg);
        let mut visited = Vec::new();
        let c1 = super::find_contours_buffered(&img, &mut visited);
        assert_eq!(c1.len(), 1);
        let c2 = super::find_contours_buffered(&img, &mut visited);
        assert_eq!(c2.len(), 1);
        assert_eq!(c1[0].points.len(), c2[0].points.len());
    }
}
