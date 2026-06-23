#![warn(missing_docs)]

//! Visualization and annotation rendering for mana-vision.
//!
//! Draws bounding boxes, segmentation polygons, and pose keypoints/skeletons
//! onto [`image::DynamicImage`] frames. Uses the Ultralytics color palette.

use ab_glyph::ScaleFont;
use image::{DynamicImage, Rgb, RgbImage};
use imageproc::drawing::{
    draw_filled_rect_mut, draw_hollow_rect_mut, draw_polygon_mut, draw_text_mut,
};
use imageproc::point::Point;
use imageproc::rect::Rect;
use mana_core::Results;

mod color;
mod skeleton;

use color::{COLORS, POSE_COLORS};
use skeleton::{KPT_COLOR_INDICES, LIMB_COLOR_INDICES, SKELETON};

const KPT_CONF_THRES: f32 = 0.25;

/// Get the RGB color assigned to a class ID (cycles through the palette).
#[must_use]
pub fn get_class_color(class_id: usize) -> Rgb<u8> {
    let c = COLORS[class_id % COLORS.len()];
    Rgb(c)
}

/// Dynamic render scale derived from image size (reference 640x640).
fn render_scale(width: u32, height: u32) -> (f32, i32) {
    let max_dim = width.max(height) as f32;
    let scale_factor = (max_dim / 640.0).max(1.0);
    let thickness = (scale_factor).round().max(1.0) as i32;
    (scale_factor, thickness)
}

/// Choose black or white text for best contrast against a background color.
fn get_text_color(bg: Rgb<u8>) -> Rgb<u8> {
    let r = f32::from(bg.0[0]);
    let g = f32::from(bg.0[1]);
    let b = f32::from(bg.0[2]);
    let luminance = r * 0.299 + g * 0.587 + b * 0.114;
    if luminance > 150.0 {
        Rgb([0, 0, 0])
    } else {
        Rgb([255, 255, 255])
    }
}

/// Annotator holds collision state for label layout across multiple drawings.
pub struct Annotator {
    labels_rects: Vec<Rect>,
    draw_polygons: bool,
}

impl Default for Annotator {
    fn default() -> Self {
        Self {
            labels_rects: Vec::new(),
            draw_polygons: true,
        }
    }
}

impl Annotator {
    /// Create a new annotator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable polygon outline drawing.
    pub fn set_draw_polygons(&mut self, enabled: bool) {
        self.draw_polygons = enabled;
    }

    /// Draw all result annotations onto an image. Font is optional; labels
    /// are skipped when `None`.
    pub fn draw_results(
        &mut self,
        image: &mut DynamicImage,
        results: &Results,
        font: Option<&ab_glyph::FontRef>,
    ) {
        let rgb = image.as_mut_rgb8().expect("Expected RGB8 image");
        self.draw_crop_rect(rgb, results);
        self.draw_layers(rgb, results, font);
        for branch in &results.branches {
            self.draw_layers(rgb, &branch.results, font);
        }
    }

    fn draw_layers(
        &mut self,
        rgb: &mut RgbImage,
        results: &Results,
        font: Option<&ab_glyph::FontRef>,
    ) {
        self.draw_boxes(rgb, results, font);
        self.draw_polygons(rgb, results);
        self.draw_keypoints(rgb, results);
    }

    fn draw_crop_rect(&mut self, img: &mut RgbImage, results: &Results) {
        let Some(ref crop) = results.crop_rect else {
            return;
        };
        let (width, height) = img.dimensions();
        let (_, thickness) = render_scale(width, height);
        let crop_color = Rgb([255, 191, 0]); // amber

        let x = (crop.x as i32).max(0).min(width as i32 - 1);
        let y = (crop.y as i32).max(0).min(height as i32 - 1);
        let x2 = ((crop.x + crop.w) as i32).max(0).min(width as i32 - 1);
        let y2 = ((crop.y + crop.h) as i32).max(0).min(height as i32 - 1);

        if x2 <= x || y2 <= y {
            return;
        }

        for t in 0..thickness.max(2) {
            let tx1 = (x + t).min(x2);
            let ty1 = (y + t).min(y2);
            let tx2 = (x2 - t).max(tx1);
            let ty2 = (y2 - t).max(ty1);
            if tx2 > tx1 && ty2 > ty1 {
                let r = Rect::at(tx1, ty1).of_size((tx2 - tx1) as u32, (ty2 - ty1) as u32);
                draw_hollow_rect_mut(img, r, crop_color);
            }
        }
    }

    fn draw_boxes(
        &mut self,
        img: &mut RgbImage,
        results: &Results,
        font: Option<&ab_glyph::FontRef>,
    ) {
        let Some(ref boxes) = results.boxes else {
            return;
        };
        if boxes.is_empty() {
            return;
        }

        let (width, height) = img.dimensions();
        let (scale_factor, thickness) = render_scale(width, height);
        let font_scale = (11.0 * scale_factor).max(10.0);
        self.labels_rects.clear();

        let xyxy = boxes.xyxy();
        let conf = boxes.conf();
        let cls = boxes.cls();

        for i in 0..boxes.len() {
            let class_id = cls[i] as usize;
            let confidence = conf[i];
            let mut x1 = xyxy[[i, 0]].round() as i32;
            let mut y1 = xyxy[[i, 1]].round() as i32;
            let mut x2 = xyxy[[i, 2]].round() as i32;
            let mut y2 = xyxy[[i, 3]].round() as i32;

            if x1 > x2 {
                std::mem::swap(&mut x1, &mut x2);
            }
            if y1 > y2 {
                std::mem::swap(&mut y1, &mut y2);
            }
            x1 = x1.max(0).min(width as i32 - 1);
            y1 = y1.max(0).min(height as i32 - 1);
            x2 = x2.max(0).min(width as i32 - 1);
            y2 = y2.max(0).min(height as i32 - 1);

            if x2 <= x1 || y2 <= y1 {
                continue;
            }

            let color = get_class_color(class_id);

            for t in 0..thickness {
                let tx1 = (x1 + t).min(x2);
                let ty1 = (y1 + t).min(y2);
                let tx2 = (x2 - t).max(tx1);
                let ty2 = (y2 - t).max(ty1);
                if tx2 > tx1 && ty2 > ty1 {
                    let rect = Rect::at(tx1, ty1).of_size((tx2 - tx1) as u32, (ty2 - ty1) as u32);
                    draw_hollow_rect_mut(img, rect, color);
                }
            }

            let class_name = results.names.get(class_id).map_or("object", String::as_str);
            let label = format!(" {class_name} {confidence:.2} ");
            if let Some(f) = font {
                self.draw_label(img, f, &label, color, font_scale, x1, y1);
            }
        }
    }

    fn draw_polygons(&mut self, img: &mut RgbImage, results: &Results) {
        if !self.draw_polygons {
            return;
        }
        let Some(ref polygons) = results.polygons else {
            return;
        };
        let (width, height) = img.dimensions();
        let (scale_factor, thickness) = render_scale(width, height);
        let radius = (4.0 * scale_factor).round() as i32;

        for poly in &polygons.items {
            if poly.confidence < 0.5 {
                continue;
            }
            let pts = &poly.points;
            if pts.len() < 3 {
                continue;
            }

            let color = get_class_color(poly.class);
            let contour: Vec<Point<i32>> = pts
                .iter()
                .map(|&(x, y)| {
                    Point::new(
                        (x.round() as i32).max(0).min(width as i32 - 1),
                        (y.round() as i32).max(0).min(height as i32 - 1),
                    )
                })
                .collect();

            for t in 0..thickness {
                let offset: Vec<Point<i32>> = contour
                    .iter()
                    .map(|p| Point::new(p.x + t, p.y + t))
                    .collect();
                draw_polygon_mut(img, &offset, color);
            }

            for p in &contour {
                draw_filled_circle(img, p.x, p.y, radius, color);
            }
        }
    }

    fn draw_keypoints(&mut self, img: &mut RgbImage, results: &Results) {
        let Some(ref keypoints) = results.keypoints else {
            return;
        };

        let (width, height) = img.dimensions();
        let (scale_factor, thickness) = render_scale(width, height);
        let radius = (3.0 * scale_factor).round() as i32;

        let kpt_data = &keypoints.data;
        let n_persons = kpt_data.shape()[0];
        let n_kpts = keypoints.num_keypoints;
        let d = keypoints.dim_per_kpt;

        for person_idx in 0..n_persons {
            for (limb_idx, &[kpt_a, kpt_b]) in SKELETON.iter().enumerate() {
                if kpt_a >= n_kpts || kpt_b >= n_kpts {
                    continue;
                }

                let x1 = kpt_data[[person_idx, kpt_a * d]];
                let y1 = kpt_data[[person_idx, kpt_a * d + 1]];
                let c1 = kpt_data[[person_idx, kpt_a * d + 2]];
                let x2 = kpt_data[[person_idx, kpt_b * d]];
                let y2 = kpt_data[[person_idx, kpt_b * d + 1]];
                let c2 = kpt_data[[person_idx, kpt_b * d + 2]];

                if c1 >= KPT_CONF_THRES && c2 >= KPT_CONF_THRES {
                    let color_idx = LIMB_COLOR_INDICES[limb_idx % LIMB_COLOR_INDICES.len()];
                    let color = Rgb(POSE_COLORS[color_idx]);
                    draw_line_segment(img, x1, y1, x2, y2, color, thickness);
                }
            }

            for kpt_idx in 0..n_kpts {
                let x = kpt_data[[person_idx, kpt_idx * d]];
                let y = kpt_data[[person_idx, kpt_idx * d + 1]];
                let conf = kpt_data[[person_idx, kpt_idx * d + 2]];

                if conf >= KPT_CONF_THRES
                    && x >= 0.0
                    && y >= 0.0
                    && x < width as f32
                    && y < height as f32
                {
                    let color_idx = KPT_COLOR_INDICES[kpt_idx % KPT_COLOR_INDICES.len()];
                    let color = Rgb(POSE_COLORS[color_idx]);
                    draw_filled_circle(img, x as i32, y as i32, radius, color);
                }
            }
        }
    }

    // Text rendering naturally takes target / font / content / colour / scale
    // / anchor — all primitive and cohesive; a params struct adds no clarity.
    #[allow(clippy::too_many_arguments)]
    fn draw_label(
        &mut self,
        img: &mut RgbImage,
        font: &ab_glyph::FontRef<'_>,
        label: &str,
        color: Rgb<u8>,
        font_scale: f32,
        anchor_x: i32,
        anchor_y: i32,
    ) {
        let text_color = get_text_color(color);
        let scale = ab_glyph::PxScale::from(font_scale);
        let mut caret = ab_glyph::point(anchor_x as f32 + 2.0, anchor_y as f32 - 2.0);

        use ab_glyph::Font;
        let scaled = font.as_scaled(scale);

        // Estimate label width from character widths + padding
        let mut w = 4u32;
        for c in label.chars() {
            let id = scaled.glyph_id(c);
            w += (scaled.h_advance(id) as u32).max(1);
        }
        let h = (font_scale + 4.0) as u32;
        let y = (anchor_y - h as i32).max(0);
        let x = anchor_x.max(0);

        let mut label_rect = Rect::at(x, y).of_size(w, h);
        for _ in 0..10 {
            if !self
                .labels_rects
                .iter()
                .any(|r| rects_intersect(&label_rect, r))
            {
                break;
            }
            label_rect = Rect::at(label_rect.left(), label_rect.top() + (h as i32)).of_size(w, h);
        }
        draw_filled_rect_mut(img, label_rect, color);
        self.labels_rects.push(label_rect);

        caret.y = label_rect.top() as f32 + font_scale * 0.8;
        caret.x = label_rect.left() as f32 + 2.0;
        draw_text_mut(
            img,
            text_color,
            caret.x as i32,
            caret.y as i32,
            scale,
            &font,
            label,
        );
    }
}

fn rects_intersect(a: &Rect, b: &Rect) -> bool {
    a.left() < b.left() + b.width() as i32
        && a.left() + a.width() as i32 > b.left()
        && a.top() < b.top() + b.height() as i32
        && a.top() + a.height() as i32 > b.top()
}

fn draw_line_segment(
    img: &mut RgbImage,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: Rgb<u8>,
    thickness: i32,
) {
    let (width, height) = img.dimensions();
    let dx = (x2 - x1).abs();
    let dy = (y2 - y1).abs();
    let sx = if x1 < x2 { 1.0 } else { -1.0 };
    let sy = if y1 < y2 { 1.0 } else { -1.0 };
    let mut err = dx - dy;
    let mut x = x1;
    let mut y = y1;

    loop {
        let half_t = thickness / 2;
        for tx in -half_t..=half_t {
            for ty in -half_t..=half_t {
                let px = (x as i32 + tx).max(0).min(width as i32 - 1) as u32;
                let py = (y as i32 + ty).max(0).min(height as i32 - 1) as u32;
                img.put_pixel(px, py, color);
            }
        }
        if (x - x2).abs() < 1.0 && (y - y2).abs() < 1.0 {
            break;
        }
        let e2 = 2.0 * err;
        if e2 > -dy {
            err -= dy;
            x += sx;
        }
        if e2 < dx {
            err += dx;
            y += sy;
        }
    }
}

fn draw_filled_circle(img: &mut RgbImage, cx: i32, cy: i32, radius: i32, color: Rgb<u8>) {
    let (width, height) = img.dimensions();
    for y in (cy - radius)..=(cy + radius) {
        for x in (cx - radius)..=(cx + radius) {
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy <= radius * radius
                && x >= 0
                && y >= 0
                && x < width as i32
                && y < height as i32
            {
                img.put_pixel(x as u32, y as u32, color);
            }
        }
    }
}

#[allow(dead_code)]
fn fill_polygon(img: &mut RgbImage, xs: &[i32], ys: &[i32], color: Rgb<u8>) {
    if xs.len() < 3 {
        return;
    }
    let (width, height) = img.dimensions();

    let mut min_y = i32::MAX;
    let mut max_y = i32::MIN;
    for &y in ys {
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    min_y = min_y.max(0);
    max_y = max_y.min(height as i32 - 1);

    let n = xs.len();
    for py in min_y..=max_y {
        let mut intersections: Vec<i32> = Vec::new();
        let mut j = n - 1;
        for i in 0..n {
            let yi = ys[i];
            let yj = ys[j];
            if (yi <= py && yj > py) || (yj <= py && yi > py) {
                let xi = xs[i];
                let xj = xs[j];
                let x = xi + (py - yi) * (xj - xi) / (yj - yi);
                intersections.push(x);
            }
            j = i;
        }
        intersections.sort_unstable();
        for k in (0..intersections.len()).step_by(2) {
            if k + 1 >= intersections.len() {
                break;
            }
            let x_start = intersections[k].max(0).min(width as i32 - 1);
            let x_end = intersections[k + 1].max(0).min(width as i32 - 1);
            for px in x_start..=x_end {
                img.put_pixel(px as u32, py as u32, color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_class_color_cycles() {
        let c0 = get_class_color(0);
        let c20 = get_class_color(COLORS.len());
        assert_eq!(c0, c20);
    }

    #[test]
    fn get_text_color_light_bg() {
        assert_eq!(get_text_color(Rgb([200, 200, 200])), Rgb([0, 0, 0]));
    }

    #[test]
    fn get_text_color_dark_bg() {
        assert_eq!(get_text_color(Rgb([50, 50, 50])), Rgb([255, 255, 255]));
    }

    #[test]
    fn rects_intersect_overlap() {
        let a = Rect::at(0, 0).of_size(10, 10);
        let b = Rect::at(5, 5).of_size(10, 10);
        assert!(rects_intersect(&a, &b));
    }

    #[test]
    fn rects_intersect_no_overlap() {
        let a = Rect::at(0, 0).of_size(10, 10);
        let b = Rect::at(20, 20).of_size(10, 10);
        assert!(!rects_intersect(&a, &b));
    }

    #[test]
    fn fill_polygon_empty() {
        let mut img = RgbImage::new(10, 10);
        fill_polygon(&mut img, &[], &[], Rgb([255, 0, 0]));
    }

    #[test]
    fn fill_polygon_small() {
        let mut img = RgbImage::new(10, 10);
        fill_polygon(&mut img, &[2, 7, 7], &[2, 2, 7], Rgb([255, 0, 0]));
        assert_eq!(img.get_pixel(5, 4), &Rgb([255, 0, 0]));
        assert_eq!(img.get_pixel(0, 0), &Rgb([0, 0, 0]));
    }
}
