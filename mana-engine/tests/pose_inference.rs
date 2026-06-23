//! Real-model pose integration for classic YOLO11 and end-to-end YOLO26.

use mana_core::{Device, InferenceConfig, NmsParams};
use mana_engine::Pipeline;
use mana_models::{ManaSession, ModelRegistry};
use std::path::{Path, PathBuf};

fn fixture_paths() -> Option<(PathBuf, PathBuf)> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let models = manifest.join("../../../models/public");
    let image = manifest.join("../../101.jpg");
    (models.exists() && image.exists()).then_some((models, image))
}

#[test]
fn yolo11_and_yolo26_pose_on_101() {
    let Some((models_dir, image_path)) = fixture_paths() else {
        eprintln!("skipping pose integration: models or 101.jpg unavailable");
        return;
    };
    let registry = ModelRegistry::discover(&models_dir).expect("discover models");
    let image = image::open(&image_path).expect("open 101.jpg");

    for model in ["yolo11s-pose@fp16", "yolo26s-pose@fp16"] {
        let Some(entry) = registry.get(model) else {
            eprintln!("skipping {model}: model unavailable");
            continue;
        };
        let session = ManaSession::load(
            &entry.xml_path,
            &entry.bin_path,
            Device::Cpu,
            entry.metadata.clone(),
            0,
        )
        .unwrap_or_else(|error| panic!("load {model}: {error}"));
        let config = InferenceConfig::new()
            .with_confidence(0.25)
            .with_iou(0.45)
            .with_max_det(300);
        let mut pipeline = Pipeline::from_session(session, NmsParams::from(&config));
        let results = pipeline
            .predict_frame(&image, &image_path.to_string_lossy(), None)
            .unwrap_or_else(|error| panic!("predict {model}: {error}"));

        let boxes = results
            .boxes
            .as_ref()
            .unwrap_or_else(|| panic!("{model}: no boxes"));
        let keypoints = results
            .keypoints
            .as_ref()
            .unwrap_or_else(|| panic!("{model}: no keypoints"));
        assert!(!boxes.is_empty(), "{model}: expected at least one person");
        assert_eq!(
            boxes.len(),
            keypoints.len(),
            "{model}: boxes/keypoints mismatch"
        );
        assert_eq!(
            keypoints.num_keypoints, 17,
            "{model}: non-COCO keypoint count"
        );

        for i in 0..boxes.len() {
            let class = boxes.data[[i, 5]];
            let confidence = boxes.data[[i, 4]];
            assert!(class.is_finite() && class >= 0.0 && class.fract() == 0.0);
            assert!(
                (class as usize) < results.names.len(),
                "{model}: invalid class {class}"
            );
            assert!(
                (0.0..=1.0).contains(&confidence),
                "{model}: invalid confidence {confidence}"
            );
            for k in 0..17 {
                let off = k * 3;
                let x = keypoints.data[[i, off]];
                let y = keypoints.data[[i, off + 1]];
                let keypoint_confidence = keypoints.data[[i, off + 2]];
                assert!(
                    (0.0..=results.orig_shape.w as f32).contains(&x),
                    "{model}: x={x}"
                );
                assert!(
                    (0.0..=results.orig_shape.h as f32).contains(&y),
                    "{model}: y={y}"
                );
                assert!(
                    (0.0..=1.0).contains(&keypoint_confidence),
                    "{model}: keypoint confidence={keypoint_confidence}"
                );
            }
        }
    }
}
