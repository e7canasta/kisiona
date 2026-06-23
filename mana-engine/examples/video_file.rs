//! Process an MP4 video file frame-by-frame with segmentation.
//!
//! Uses `Source::Video` (requires `video` feature).
//! Saves annotated frames and JSON in separate subdirectories.
//!
//! ```sh
//! cargo run --example video_file --features video -- \
//!   --model yolo11x-seg --video ../media/videos/d2/main/2_gop6.mp4 \
//!   --max-frames 10 --save --device gpu
//! ```

use clap::Parser;
use std::path::PathBuf;

use mana_core::{Device, InferenceConfig, NmsParams};
use mana_engine::Pipeline;
use mana_io::{Source, SourceIterator};
use mana_models::{ManaSession, ModelRegistry};
use mana_viz::Annotator;

#[derive(Parser, Debug)]
#[command(name = "video_file", about = "Segment frames of an MP4 video")]
struct Args {
    /// Model name
    #[arg(short, long, default_value = "yolo11x-seg")]
    model: String,

    /// Path to the video file
    #[arg(short, long)]
    video: PathBuf,

    /// Models directory
    #[arg(long, default_value = "models/public")]
    models_dir: PathBuf,

    /// Maximum number of frames to process (0 = all)
    #[arg(long, default_value = "0")]
    max_frames: usize,

    /// Maximum wall-clock seconds to run (0 = unlimited)
    #[arg(long, default_value = "0")]
    max_seconds: u64,

    /// Save annotated frames + JSON
    #[arg(long)]
    save: bool,

    /// Output base directory (creates annotated/ and json/ subdirs)
    #[arg(long, default_value = "outputs/video_frames")]
    output_dir: PathBuf,

    /// OpenVINO device: cpu, gpu, auto
    #[arg(long, default_value = "cpu")]
    device: String,

    /// Confidence threshold
    #[arg(long, default_value = "0.25")]
    confidence: f32,

    /// IoU threshold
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
    let max_frames = if args.max_frames > 0 {
        args.max_frames
    } else {
        usize::MAX
    };
    let deadline = if args.max_seconds > 0 {
        Some(std::time::Instant::now() + std::time::Duration::from_secs(args.max_seconds))
    } else {
        None
    };
    let device: Device = args
        .device
        .parse()
        .map_err(|e: String| anyhow::anyhow!(e))?;

    if !args.models_dir.exists() {
        anyhow::bail!("models directory not found: {}", args.models_dir.display());
    }
    if !args.video.exists() {
        anyhow::bail!("video not found: {}", args.video.display());
    }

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
    if max_frames != usize::MAX {
        eprintln!("limit: {max_frames} frames");
    }
    if args.save {
        let img_dir = args.output_dir.join("annotated");
        let json_dir = args.output_dir.join("json");
        std::fs::create_dir_all(&img_dir)?;
        std::fs::create_dir_all(&json_dir)?;
        eprintln!("saving to {}/{{annotated,json}}", args.output_dir.display(),);
    }

    let session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        device,
        entry.metadata.clone(),
            0,
    )?;

    let config = InferenceConfig::new()
        .with_confidence(args.confidence)
        .with_iou(args.iou)
        .with_save(args.save)
        .with_save_json(args.save);

    let nms = NmsParams::from(&config);
    let mut pipeline = Pipeline::from_session(session, nms);

    let iter = SourceIterator::new(Source::Video(args.video))?;
    let total_start = std::time::Instant::now();
    let mut done = 0usize;

    for item in iter {
        if done >= max_frames {
            eprintln!("reached frame limit");
            break;
        }
        if let Some(dl) = deadline {
            if std::time::Instant::now() >= dl {
                eprintln!("reached time limit");
                break;
            }
        }

        let (image, _meta) = item?;
        let result = pipeline.predict_frame(&image, "", None)?;
        done += 1;

        let desc = mana_core::format_detections(&result);
        let n_poly = result.polygons.as_ref().map_or(0, |p| p.items.len());
        let elapsed = result
            .speed
            .total_ms()
            .map(|t| format!("{t:.1}ms"))
            .unwrap_or_default();
        eprintln!("  [{done}] {desc} | poly={n_poly} | {elapsed}");

        if args.save {
            let img_dir = args.output_dir.join("annotated");
            let json_dir = args.output_dir.join("json");
            let base = format!("frame_{done:06}");

            let mut annotated = (*image).clone();
            let mut annotator = Annotator::new();
            annotator.draw_results(&mut annotated, &result, None);
            annotated.save(img_dir.join(format!("{base}.jpg")))?;

            let json = pipeline.build_json(&result);
            std::fs::write(json_dir.join(format!("{base}.json")), &json)?;
        }
    }

    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = total_ms / done.max(1) as f64;
    let avg_fps = done as f64 / (total_ms / 1000.0).max(0.001);
    eprintln!("done: {done} frames in {total_ms:.0}ms ({avg_ms:.1}ms avg, {avg_fps:.1}fps avg)",);

    if args.save && done > 0 {
        let annotated_dir = args.output_dir.join("annotated");
        let out_video = args.output_dir.with_extension("mp4");
        eprintln!(
            "\ncombine into video with:\n  ffmpeg -y -framerate 30 -i '{}/*.jpg' -c:v libx264 -pix_fmt yuv420p {}",
            annotated_dir.display(),
            out_video.display(),
        );
    }

    Ok(())
}
