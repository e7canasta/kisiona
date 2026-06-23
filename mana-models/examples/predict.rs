//! End-to-end inference example: image → preprocess → infer → postprocess → JSON.
//!
//! Loads an image, runs a YOLO pose model, and prints detection results
//! with keypoints.  The annotated output is written as JSON to stdout.

use mana_core::{Device, InferenceConfig, NmsParams};
use mana_models::{ManaSession, ModelRegistry};
use mana_postprocess::{postprocess, PostprocessInput};
use mana_preprocess::preprocess;
use std::path::Path;
use std::sync::Arc;

use image::GenericImageView;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().try_init().ok();

    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");
    let image_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../github/inference/assets/bus.jpg");

    if !models_dir.exists() {
        anyhow::bail!("models directory not found: {}", models_dir.display());
    }
    if !image_path.exists() {
        anyhow::bail!("image not found: {}", image_path.display());
    }

    let registry = ModelRegistry::discover(&models_dir)?;

    let entry = registry
        .get("yolo11s-pose@fp16")
        .ok_or_else(|| anyhow::anyhow!("yolo11s-pose@fp16 not in registry"))?;

    let mut session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        Device::Cpu,
        entry.metadata.clone(),
        0,
    )?;

    let img = image::open(&image_path)?;
    let (orig_w, orig_h) = img.dimensions();

    let pr = preprocess(&img, session.imgsz);

    let input_tensor = session.create_input_tensor(&pr.data, 1)?;
    let output_tensor = session.infer(&input_tensor)?;

    let output_f32 = session.get_output_data_f32(&output_tensor)?;
    let shape = output_tensor
        .get_shape()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let dims: Vec<usize> = shape.get_dimensions().iter().map(|&d| d as usize).collect();

    let nms = NmsParams::from(&InferenceConfig::new());
    let metadata = &entry.metadata;
    let kpt_shape = metadata.kpt_shape;
    let names: Arc<[String]> = Arc::from(metadata.names.clone());
    let path = image_path.to_string_lossy().to_string();

    let input = PostprocessInput {
        tensors: mana_postprocess::OutputTensors::Yolo {
            feature_map: output_f32,
            feature_shape: dims,
            proto: None,
        },
        task: metadata.task,
        end2end: metadata.end2end,
        kpt_shape,
        nm: 32,
        transform: pr.transform,
        inference_shape: pr.wh,
        nms,
        names: names.clone(),
        path: path.clone(),
        filter_isolated_fragments: false,
        debug_masks: false,
        debug_output_dir: None,
        min_component_area: 10,
        min_bbox_dim: 2.0,
    };
    let results = postprocess(input);

    println!("=== Results for {path} ===");
    println!("  orig  : {orig_w}x{orig_h}");
    println!("  tensor: {:?}", pr.wh);

    if let Some(ref boxes) = results.boxes {
        println!("  boxes : {}", boxes.len());
        for i in 0..boxes.len() {
            let x1 = boxes.data[[i, 0]];
            let y1 = boxes.data[[i, 1]];
            let x2 = boxes.data[[i, 2]];
            let y2 = boxes.data[[i, 3]];
            let conf = boxes.data[[i, 4]];
            let cls = boxes.data[[i, 5]] as usize;
            let cls_name = names.get(cls).map(|s| s.as_str()).unwrap_or("?");
            println!("    [{cls_name}] x1={x1:.0} y1={y1:.0} x2={x2:.0} y2={y2:.0} conf={conf:.3}");
        }
    }

    if let Some(ref kpts) = results.keypoints {
        let nk = kpts.num_keypoints;
        if nk > 0 && kpts.len() > 0 {
            println!("  keypoints: {nk} per detection (showing first detection)");
            for k in 0..nk.min(5) {
                let off = k * 3;
                let kx = kpts.data[[0, off]];
                let ky = kpts.data[[0, off + 1]];
                let kc = kpts.data[[0, off + 2]];
                println!("    kpt[{k}]: x={kx:.0} y={ky:.0} conf={kc:.3}");
            }
        }
    }

    println!("\n--- JSON ---");
    let annotation = mana_core::results::AnnotationFile {
        branch_id: None,
        image: mana_core::results::ImageInfo {
            path: path.clone(),
            width: orig_w,
            height: orig_h,
        },
        task: metadata.task.as_str().to_string(),
        model: Some(metadata.model_name.clone()),
        device: session.device.display_name(),
        precision: entry.precision.to_uppercase(),
        detections: results
            .boxes
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|i| {
                    let cls = b.data[[i, 5]] as usize;
                    mana_core::results::DetectionJson {
                        class: cls,
                        name: names.get(cls).cloned().unwrap_or_default(),
                        confidence: b.data[[i, 4]],
                        bbox: mana_core::results::BboxJson {
                            x1: b.data[[i, 0]],
                            y1: b.data[[i, 1]],
                            x2: b.data[[i, 2]],
                            y2: b.data[[i, 3]],
                        },
                        polygon: None,
                        keypoints: results.keypoints.as_ref().map(|kpts| {
                            let nk = kpts.num_keypoints;
                            (0..nk)
                                .map(|k| {
                                    let off = k * 3;
                                    mana_core::results::KeypointJson {
                                        x: kpts.data[[i, off]],
                                        y: kpts.data[[i, off + 1]],
                                        confidence: kpts.data[[i, off + 2]],
                                    }
                                })
                                .collect()
                        }),
                    }
                })
            })
            .collect(),
        speed: Default::default(),
        crop_rect: None,
        branches: Vec::new(),
    };

    println!("{}", serde_json::to_string_pretty(&annotation)?);

    Ok(())
}
