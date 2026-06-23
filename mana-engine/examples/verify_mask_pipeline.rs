//! Verify the mask pipeline: compare segmentation inference masks against
//! polygon-rasterized masks at both inference (640×640) and original
//! (1920×1080) resolutions.
//!
//! ```sh
//! cargo run --example verify_mask_pipeline -- \
//!   --model yolo11x-seg --images ../101.jpg ../105.jpg --device cpu
//! ```

use clap::Parser;
use image::GrayImage;
use std::path::PathBuf;

use mana_core::{Device, Dims, InferenceConfig, NmsParams, Task};
use mana_image::rasterize_polygon;
use mana_models::{ManaSession, ModelRegistry};
use mana_postprocess::{
    combine_proto_logits, decode_inference_mask, decode_original_mask, postprocess,
    PostprocessInput, ProtoTensorOwned, SpatialContext,
};

#[derive(Parser, Debug)]
#[command(
    name = "verify_mask_pipeline",
    about = "Compare segmentation masks vs polygon-rasterized masks"
)]
struct Args {
    #[arg(short, long, default_value = "yolo11x-seg")]
    model: String,

    #[arg(long, default_value = "models/public")]
    models_dir: PathBuf,

    #[arg(long, default_value = "../101.jpg ../105.jpg", num_args = 1.., value_delimiter = ' ')]
    images: Vec<PathBuf>,

    #[arg(long, default_value = "outputs/verify")]
    output_dir: PathBuf,

    #[arg(long, default_value = "cpu")]
    device: String,

    #[arg(long, default_value = "0.25")]
    confidence: f32,

    #[arg(long, default_value = "0.45")]
    iou: f32,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init()
        .ok();

    let args = Args::parse();
    let device: Device = args
        .device
        .parse()
        .map_err(|e: String| anyhow::anyhow!(e))?;

    if !args.models_dir.exists() {
        anyhow::bail!("models directory not found: {}", args.models_dir.display());
    }

    eprintln!("discovering models in {} ...", args.models_dir.display());
    let registry = ModelRegistry::discover(&args.models_dir)?;

    let entry = registry
        .get(&args.model)
        .ok_or_else(|| anyhow::anyhow!("model '{}' not in registry", args.model))?;

    eprintln!(
        "loading {} ({:?}, {} classes, imgsz={:?}) on {:?}",
        entry.name,
        entry.metadata.task,
        entry.metadata.names.len(),
        entry.metadata.imgsz,
        device,
    );

    let mut session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        device,
        entry.metadata.clone(),
            0,
    )?;

    let imgsz = session.imgsz;
    let nms = NmsParams::from(
        &InferenceConfig::new()
            .with_confidence(args.confidence)
            .with_iou(args.iou),
    );
    let names: std::sync::Arc<[String]> = entry.metadata.names.clone().into();

    std::fs::create_dir_all(&args.output_dir)?;

    for image_path in &args.images {
        if !image_path.exists() {
            eprintln!("WARN: image not found: {}, skipping", image_path.display());
            continue;
        }

        let stem = image_path.file_stem().unwrap().to_string_lossy();
        eprintln!("\n=== Processing {stem} ===");

        let img = image::open(image_path)?;
        let orig_w = img.width();
        let orig_h = img.height();

        // 1. Preprocess
        let pr = mana_preprocess::preprocess(&img, imgsz);
        let transform = pr.transform;

        // 2. Inference
        let tensor = session.create_input_tensor(&pr.data, 1)?;
        let all = session.infer_all(&tensor)?;

        if all.is_empty() {
            anyhow::bail!("no output tensors from inference");
        }

        let mut tensors: Vec<Vec<f32>> = Vec::new();
        let mut shapes: Vec<Vec<usize>> = Vec::new();
        for t in &all {
            let data = session.get_output_data_f32(t)?;
            let shape = t.get_shape().map_err(|e| anyhow::anyhow!("{e}"))?;
            let dims: Vec<usize> = shape.get_dimensions().iter().map(|&d| d as usize).collect();
            shapes.push(dims.clone());
            tensors.push(data);
        }

        let output = tensors[0].clone();
        let output_shape = shapes[0].clone();

        let proto = if tensors.len() > 1 && shapes.len() > 1 {
            ProtoTensorOwned::new(tensors[1].clone(), &shapes[1])
        } else {
            None
        };

        // 3. Postprocess normally
        let post_input = PostprocessInput {
            tensors: mana_postprocess::OutputTensors::Yolo {
                feature_map: output.clone(),
                feature_shape: output_shape.clone(),
                proto: proto.clone(),
            },
            task: Task::Segment,
            end2end: false,
            kpt_shape: None,
            nm: 32,
            transform,
            inference_shape: Dims::new(imgsz.h, imgsz.w),
            nms: nms.clone(),
            names: names.clone(),
            path: image_path.to_string_lossy().to_string(),
            filter_isolated_fragments: false,
            debug_masks: false,
            debug_output_dir: None,
            min_component_area: 10,
            min_bbox_dim: 2.0,
        };

        let results = postprocess(post_input.clone());

        // 4. Save detections JSON
        let json_path = args.output_dir.join(format!("{stem}_detections.json"));
        let json_str =
            mana_core::build_annotation_json(&results, "segment", &entry.name, "openvino", "fp16");
        std::fs::write(&json_path, &json_str)?;
        eprintln!("  saved {}", json_path.display());

        // 5. Build inference masks per detection
        let Some(ref proto_owned) = proto else {
            anyhow::bail!("proto should be available for segment model");
        };
        let proto_ref = proto_owned.as_ref();

        let num_classes = entry.metadata.names.len();
        let proto_nm = proto_owned.channels();
        let num_preds = output_shape[output_shape.len() - 1];
        let coeff_base = 4 + num_classes;

        let polygons = results.polygons.as_ref();

        if let Some(polygons) = polygons {
            let mut comparison_rows: Vec<String> = Vec::new();
            comparison_rows.push("det_idx,class,confidence,iou_640,iou_1080,fg_infer_640,fg_poly_640,fg_infer_1080,fg_poly_1080".to_string());

            for (det_idx, poly) in polygons.items.iter().enumerate() {
                // Find the matching candidate in the output tensor by IoU
                let Some((coeffs, inference_bbox, original_bbox)) = find_candidate_for_bbox(
                    &output,
                    num_preds,
                    num_classes,
                    proto_nm,
                    coeff_base,
                    &poly.bbox,
                    &transform,
                    args.confidence,
                ) else {
                    let class_name = results
                        .names
                        .get(poly.class)
                        .map(|s| s.as_str())
                        .unwrap_or("?");
                    eprintln!("  det {det_idx} class=\"{class_name}\" conf={:.3} SKIP: no matching candidate found in output tensor", poly.confidence);
                    continue;
                };

                // Compute logits from coefficients + proto
                let logits = combine_proto_logits(&coeffs, &proto_ref);

                let spatial = SpatialContext {
                    transform,
                    inference_shape: Dims::new(imgsz.h, imgsz.w),
                };

                // Build inference mask (letterboxed, e.g. 640×640)
                let mask_infer = decode_inference_mask(&logits, &proto_ref, &spatial, &inference_bbox);

                // Build original-resolution mask directly from logits
                let mask_orig_from_infer =
                    decode_original_mask(&logits, &proto_ref, &spatial, &original_bbox);

                // Rasterize polygon in inference space
                let poly_infer_pts = transform.inverse_map_contour(&poly.points, imgsz.w, imgsz.h);
                let poly_pts_f32: Vec<(f32, f32)> = poly_infer_pts
                    .iter()
                    .map(|&(x, y)| (x as f32, y as f32))
                    .collect();
                let mask_poly_infer = rasterize_polygon(imgsz.w, imgsz.h, &poly_pts_f32);

                // Rasterize polygon in original space
                let mask_poly_orig = rasterize_polygon(orig_w, orig_h, &poly.points);

                // Compute IoU for both resolutions
                let iou_infer = compute_iou_binary(&mask_infer, &mask_poly_infer);
                let iou_orig = compute_iou_binary(&mask_orig_from_infer, &mask_poly_orig);

                let fg_infer_mask: u32 = foreground_count(&mask_infer);
                let fg_poly_infer: u32 = foreground_count(&mask_poly_infer);
                let fg_orig_mask: u32 = foreground_count(&mask_orig_from_infer);
                let fg_poly_orig: u32 = foreground_count(&mask_poly_orig);

                let class_name = results
                    .names
                    .get(poly.class)
                    .map(|s| s.as_str())
                    .unwrap_or("?");
                eprintln!(
                    "  det {det_idx} class=\"{class_name}\" conf={:.3} IoU_infer={:.4} IoU_orig={:.4} | fg_infer=({fg_infer_mask},{fg_poly_infer}) fg_orig=({fg_orig_mask},{fg_poly_orig})",
                    poly.confidence, iou_infer, iou_orig,
                );

                comparison_rows.push(format!(
                    "{},{},{},{:.4},{:.4},{},{},{},{}",
                    det_idx,
                    class_name,
                    poly.confidence,
                    iou_infer,
                    iou_orig,
                    fg_infer_mask,
                    fg_poly_infer,
                    fg_orig_mask,
                    fg_poly_orig,
                ));

                // Save masks as PNG
                let prefix = args.output_dir.join(format!("{stem}"));
                mask_infer.save(format!("{}_mask_infer_{det_idx}.png", prefix.display()))?;
                mask_poly_infer.save(format!(
                    "{}_mask_poly_infer_{det_idx}.png",
                    prefix.display()
                ))?;
                mask_orig_from_infer
                    .save(format!("{}_mask_orig_{det_idx}.png", prefix.display()))?;
                mask_poly_orig
                    .save(format!("{}_mask_poly_orig_{det_idx}.png", prefix.display()))?;
            }

            // Save comparison CSV
            let csv_path = args.output_dir.join(format!("{stem}_comparison.csv"));
            std::fs::write(&csv_path, comparison_rows.join("\n"))?;
            eprintln!("  saved {}", csv_path.display());
        } else {
            eprintln!("  no polygons detected");
        }

        // 6. Save annotated image
        let mut annotated = img.clone();
        let mut annotator = mana_viz::Annotator::new();
        annotator.draw_results(&mut annotated, &results, None);
        let annotated_path = args.output_dir.join(format!("{stem}_annotated.jpg"));
        annotated.save(&annotated_path)?;
        eprintln!("  saved {}", annotated_path.display());
    }

    eprintln!("\nDone. Outputs in {}", args.output_dir.display());
    Ok(())
}

/// Find the matching candidate for a given polygon's bbox in the raw output
/// tensor.  Returns `(coeffs, inference_bbox, original_bbox)` or `None`
/// if no candidate matches the target bbox with sufficient confidence.
fn find_candidate_for_bbox(
    output: &[f32],
    num_preds: usize,
    num_classes: usize,
    nm: usize,
    coeff_base: usize,
    target_bbox: &mana_core::results::BboxJson,
    transform: &mana_geometry::Transform,
    confidence: f32,
) -> Option<(Vec<f32>, [f32; 4], [f32; 4])> {
    let mut best_iou = 0.0f32;
    let mut best_coeffs = vec![0.0f32; nm];
    let mut best_infer_bbox = [0.0f32; 4];
    let mut best_orig_bbox = [0.0f32; 4];

    for idx in 0..num_preds {
        let cx = output[idx];
        let cy = output[num_preds + idx];
        let w = output[2 * num_preds + idx];
        let h = output[3 * num_preds + idx];

        let inference_bbox = mana_geometry::xywh_to_xyxy(cx, cy, w, h);
        let scaled_bbox = transform.scale_coords(&inference_bbox);

        // Find best class score
        let class_start = 4 * num_preds + idx;
        let mut best_cls_score = 0.0f32;
        for c in 0..num_classes {
            let score = output[class_start + c * num_preds];
            if score > best_cls_score {
                best_cls_score = score;
            }
        }

        if best_cls_score <= confidence {
            continue;
        }

        let target = [
            target_bbox.x1,
            target_bbox.y1,
            target_bbox.x2,
            target_bbox.y2,
        ];
        let iou = mana_geometry::calculate_iou(&scaled_bbox, &target);

        if iou > best_iou {
            best_iou = iou;
            best_infer_bbox = inference_bbox;
            best_orig_bbox = scaled_bbox;
            for m in 0..nm {
                let off = coeff_base * num_preds + m * num_preds + idx;
                best_coeffs[m] = output.get(off).copied().unwrap_or(0.0);
            }
        }
    }

    if best_iou > 0.0 {
        Some((best_coeffs, best_infer_bbox, best_orig_bbox))
    } else {
        None
    }
}

fn foreground_count(mask: &GrayImage) -> u32 {
    mask.pixels().filter(|p| p.0[0] > 128).count() as u32
}

/// Compute Intersection over Union between two binary GrayImages.
fn compute_iou_binary(a: &GrayImage, b: &GrayImage) -> f64 {
    assert_eq!(a.width(), b.width());
    assert_eq!(a.height(), b.height());
    let mut intersection: u64 = 0;
    let mut union: u64 = 0;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        let va = (pa.0[0] > 128) as u64;
        let vb = (pb.0[0] > 128) as u64;
        intersection += va & vb;
        union += va | vb;
    }
    if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    }
}
