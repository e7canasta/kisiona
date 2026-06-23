//! End-to-end integration: square_crop with offset → crop_rect + coordinate mapping.
//!
//! Verifies that when `square_crop_offset` shifts the crop rectangle, the
//! resulting `crop_rect` reflects the offset and all detected bounding-box
//! coordinates fall within the expected shifted region (not the centred one).
//!
//! Skipped if `MANA_MODELS_DIR` is unset and `../../../models/public` is
//! absent, or if the 101.jpg fixture is missing.

use mana_core::{Device, InferenceConfig, NmsParams};
use mana_engine::backends::SessionBackend;
use mana_engine::postprocessors::DefaultPostprocessor;
use mana_engine::Pipeline;
use mana_models::{ManaSession, ModelRegistry};
use std::path::{Path, PathBuf};

// ── helpers ────────────────────────────────────────────────────────

fn fixture_paths() -> Option<(PathBuf, PathBuf)> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let models = manifest
        .join("../../../models/public")
        .canonicalize()
        .ok()
        .filter(|p| p.exists())
        .or_else(|| {
            manifest
                .join("../../models/public")
                .canonicalize()
                .ok()
                .filter(|p| p.exists())
        });
    let image = manifest
        .join("../../101.jpg")
        .canonicalize()
        .ok()
        .filter(|p| p.exists())
        .or_else(|| {
            manifest.join("../../../101.jpg").canonicalize().ok().filter(|p| p.exists())
        });
    match (models, image) {
        (Some(m), Some(i)) => Some((m, i)),
        _ => None,
    }
}

fn check_bbox_in_original_space(
    bbox: &[f32; 4],
    orig_w: f32,
    orig_h: f32,
    crop_x: f32,
    crop_w: f32,
    crop_y: f32,
    crop_h: f32,
) {
    let (x1, y1, x2, y2) = (bbox[0], bbox[1], bbox[2], bbox[3]);
    assert!(
        x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite(),
        "non-finite bbox: {bbox:?}"
    );
    assert!(
        x1 >= 0.0 && y1 >= 0.0 && x2 <= orig_w && y2 <= orig_h,
        "bbox [{x1}, {y1}, {x2}, {y2}] outside original image {orig_w:.0}x{orig_h:.0}"
    );
    assert!(x1 <= x2 && y1 <= y2, "invalid bbox [{x1}, {y1}, {x2}, {y2}]");
    let overlap_x = x1 < crop_x + crop_w && x2 > crop_x;
    let overlap_y = y1 < crop_y + crop_h && y2 > crop_y;
    assert!(
        overlap_x && overlap_y,
        "bbox [{x1}, {y1}, {x2}, {y2}] does not intersect crop [{crop_x}, {crop_y}, {crop_w}, {crop_h}]"
    );
}

/// Run predict and assert crop_rect offset, then verify bbox coordinates.
fn run_and_check(
    pipeline: &mut Pipeline<SessionBackend, DefaultPostprocessor>,
    image: &image::DynamicImage,
    path: &str,
    expected_x: u32,
    orig_w: u32,
    orig_h: u32,
) {
    let results = pipeline
        .predict_frame(image, path, None)
        .expect("predict_frame");

    let cr = results.crop_rect.as_ref().expect("no crop_rect");
    let crop_h = orig_h; // square crop takes full height on wide images
    assert_eq!(
        cr.x, expected_x,
        "crop_rect.x mismatch: expected {expected_x}, got {}",
        cr.x
    );
    assert_eq!(
        cr.y, 0,
        "crop_rect.y mismatch: expected 0, got {}",
        cr.y
    );
    assert_eq!(
        cr.w, crop_h,
        "crop_rect.w mismatch: expected {crop_h}, got {}",
        cr.w
    );
    assert_eq!(
        cr.h, crop_h,
        "crop_rect.h mismatch: expected {crop_h}, got {}",
        cr.h
    );

    if let Some(ref boxes) = results.boxes {
        assert!(!boxes.data.is_empty(), "expected at least one detection");
        let n = boxes.len();
        for i in 0..n {
            let bbox = [
                boxes.data[[i, 0]],
                boxes.data[[i, 1]],
                boxes.data[[i, 2]],
                boxes.data[[i, 3]],
            ];
            check_bbox_in_original_space(
                &bbox,
                orig_w as f32,
                orig_h as f32,
                cr.x as f32,
                cr.w as f32,
                cr.y as f32,
                cr.h as f32,
            );
        }
    }
}

// ── tests ──────────────────────────────────────────────────────────

#[test]
fn square_crop_offset_end_to_end() {
    let Some((models_dir, image_path)) = fixture_paths() else {
        eprintln!("skipping: models or 101.jpg unavailable");
        return;
    };
    let registry = ModelRegistry::discover(&models_dir).expect("discover models");
    let model_name = registry.get("yolo11s-pose@fp16")
        .or_else(|| registry.get("yolo11x-pose-320@fp16"))
        .map(|e| (e, "yolo11s-pose@fp16"));
    let model_name = if let Some(model_name) = model_name {
        model_name
    } else {
        eprintln!("skipping: no pose model available");
        return;
    };
    let (entry, display_name) = model_name;
    let session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        Device::Cpu,
        entry.metadata.clone(),
        0,
    )
    .unwrap_or_else(|e| panic!("load {display_name}: {e}"));

    let image = image::open(&image_path).expect("open 101.jpg");
    let orig_w = image.width();
    let orig_h = image.height();
    let path = image_path.to_string_lossy().to_string();
    let expected_centred_x = (orig_w - orig_h) / 2; // centred square crop x

    let config = InferenceConfig::new()
        .with_confidence(0.25)
        .with_iou(0.45)
        .with_max_det(300);
    let mut pipeline = Pipeline::from_session(session, NmsParams::from(&config));

    // ── centred (offset=0) ──────────────────────────────────────
    pipeline.set_square_crop(true, (0, 0));
    run_and_check(&mut pipeline, &image, &path, expected_centred_x, orig_w, orig_h);

    // ── offset right 200 px ─────────────────────────────────────
    pipeline.set_square_crop(true, (200, 0));
    run_and_check(
        &mut pipeline,
        &image,
        &path,
        expected_centred_x + 200,
        orig_w,
        orig_h,
    );

    // ── offset clamped (far right) ──────────────────────────────
    let max_x = orig_w - orig_h;
    pipeline.set_square_crop(true, (9999, 0));
    run_and_check(&mut pipeline, &image, &path, max_x, orig_w, orig_h);

    // ── negative offset (clamped to 0) ──────────────────────────
    pipeline.set_square_crop(true, (-500, 0));
    run_and_check(&mut pipeline, &image, &path, 0, orig_w, orig_h);
}
