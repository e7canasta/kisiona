//! Single-image segmentation example: bboxes + contour polygons.
//!
//! ```sh
//! cargo run --example segment_single -- \
//!   --model yolo11x-seg --image media/frames/frame_00000.jpg --device gpu
//! ```

use clap::Parser;
use std::path::PathBuf;

use mana_core::{Device, InferenceConfig, NmsParams};
use mana_engine::Pipeline;
use mana_models::{ManaSession, ModelRegistry};
use mana_viz::Annotator;

#[derive(Parser, Debug)]
#[command(
    name = "segment_single",
    about = "Segment one image — bboxes + contour polygons"
)]
struct Args {
    /// Model name (e.g. "yolo11x-seg" or "yolo26x-seg@fp16")
    #[arg(short, long, default_value = "yolo11x-seg")]
    model: String,

    /// Path to the input image
    #[arg(short, long)]
    image: PathBuf,

    /// Models directory
    #[arg(long, default_value = "models/public")]
    models_dir: PathBuf,

    /// Annotated output image path
    #[arg(short, long, default_value = "outputs/segmented.jpg")]
    output: PathBuf,

    /// OpenVINO device: cpu, gpu, auto
    #[arg(long, default_value = "cpu")]
    device: String,

    /// Confidence threshold (0.0–1.0)
    #[arg(long, default_value = "0.25")]
    confidence: f32,

    /// IoU threshold (0.0–1.0)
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
    if !args.image.exists() {
        anyhow::bail!("image not found: {}", args.image.display());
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

    let session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        device,
        entry.metadata.clone(),
            0,
    )?;

    let config = InferenceConfig::new()
        .with_confidence(args.confidence)
        .with_iou(args.iou);

    let nms = NmsParams::from(&config);
    let mut pipeline = Pipeline::from_session(session, nms);

    let img = image::open(&args.image)?;
    let path = args.image.to_string_lossy().to_string();

    eprintln!("inferring ...");
    let results = pipeline.predict_frame(&img, &path, None)?;

    let desc = mana_core::format_detections(&results);
    let n_poly = results.polygons.as_ref().map_or(0, |p| p.items.len());
    let elapsed = results
        .speed
        .total_ms()
        .map(|t| format!("{t:.1}ms"))
        .unwrap_or_default();
    eprintln!("  {desc} | poly={n_poly} | {elapsed}");

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut annotated = img.clone();
    let mut annotator = Annotator::new();
    annotator.draw_results(&mut annotated, &results, None);
    annotated.save(&args.output)?;

    eprintln!("saved annotated image to {}", args.output.display());

    Ok(())
}
