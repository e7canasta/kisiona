//! mana-vision — OpenVINO YOLO Inference CLI.
//!
//! A modular Rust inference engine built on the OpenVINO runtime.
//! Supports YOLO detect, segment, and pose models in FP16 / FP32.

use clap::{Args, Parser, Subcommand};
use mana_core::{Device, InferenceConfig, NmsParams, Task};
use mana_engine::{InferBackend, Pipeline, Postprocessor};
use mana_models::{ManaSession, ModelRegistry};
use std::path::{Path, PathBuf};

mod serve;

#[cfg(feature = "bus")]
mod perceive;

const DEFAULT_MODELS_DIR: &str = "models/public";

#[derive(Parser, Debug)]
#[command(
    name = "mana-vision",
    version = env!("CARGO_PKG_VERSION"),
    about = "OpenVINO YOLO Inference Engine",
    after_help = r#"Examples:
    mana-vision predict --model yolo11s-pose --source bus.jpg
    mana-vision predict --task segment --source image.jpg --conf 0.5
    mana-vision predict --source video.mp4 --save --save-json
    mana-vision serve --config pipeline.toml
    mana-vision list-models
    mana-vision version"#
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Path to models directory.
    #[arg(long, global = true, default_value = DEFAULT_MODELS_DIR)]
    models_dir: PathBuf,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run inference on images or videos
    Predict(PredictArgs),
    /// Run pipeline as a headless service (bus-first output)
    Serve(ServeArgs),
    /// Run as the perception fabric: spec-driven, publishing to slots
    Perceive(PerceiveArgs),
    /// List available models discovered in the models directory
    ListModels,
    /// Print version information
    Version,
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// Path to pipeline TOML config file
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Node ID for bus topics (default: mana-serve-<PID>)
    #[arg(long)]
    node_id: Option<String>,

    /// Enable debug mode (annotated images + JSON output)
    #[arg(long, default_value_t = false)]
    debug: bool,

    /// Pulse heartbeat interval in milliseconds
    #[arg(long, default_value_t = 1000)]
    pulse_interval_ms: u64,

    /// Stop after N frames (0 = unlimited)
    #[arg(long, default_value_t = 0)]
    max_frames: usize,

    /// Stop after duration (e.g. "2h", "30m")
    #[arg(long)]
    deadline: Option<String>,
}

#[derive(Args, Debug)]
struct PerceiveArgs {
    /// Path to pipeline TOML config file
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Node ID for bus topics (default: mana-perceive-<PID>)
    #[arg(long)]
    node_id: Option<String>,

    /// Stream id the grabbed source publishes under
    #[arg(long, default_value = "main")]
    stream: String,

    /// Initial cadence: on-frame-change | once | periodic:<dur> | cron:<dur>
    #[arg(long, default_value = "on-frame-change")]
    cadence: String,

    /// Sleep this many ms when a tick produced nothing (idle pacing)
    #[arg(long, default_value_t = 5)]
    idle_ms: u64,
}

#[derive(Args, Debug)]
#[allow(clippy::struct_excessive_bools)]
struct PredictArgs {
    /// Model key (e.g. "yolo11s-pose", "yolo11x-seg@fp16")
    #[arg(short, long)]
    model: Option<String>,

    /// Task type: detect, segment, pose
    #[arg(long)]
    task: Option<Task>,

    /// Input source (image file, directory, video, or glob pattern)
    #[arg(short, long)]
    source: Option<String>,

    /// Confidence threshold [default: 0.25]
    #[arg(long, default_value_t = 0.25)]
    conf: f32,

    /// IoU threshold for NMS [default: 0.7]
    #[arg(long, default_value_t = 0.7)]
    iou: f32,

    /// Maximum number of detections [default: 300]
    #[arg(long, default_value_t = 300)]
    max_det: usize,

    /// Inference image size (overrides model metadata)
    #[arg(long)]
    imgsz: Option<u32>,

    /// Use FP16 half-precision inference
    #[arg(long, default_value_t = false)]
    half: bool,

    /// Save annotated images to runs/<task>/predict/
    #[arg(long, default_value_t = true)]
    save: bool,

    /// Save results as JSON annotation files
    #[arg(long, default_value_t = false)]
    save_json: bool,

    /// Device for inference
    #[arg(long, default_value = "cpu")]
    device: String,

    /// Show verbose output
    #[arg(long, default_value_t = true)]
    verbose: bool,

    /// Filter by class IDs (e.g. "0" or "0,1,2")
    #[arg(long)]
    classes: Option<String>,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init()
        .ok();

    let cli = Cli::parse();

    match cli.command {
        Commands::Predict(args) => run_predict(&cli.models_dir, args),
        Commands::Serve(args) => serve::run_serve(&cli.models_dir, args),
        Commands::Perceive(args) => {
            #[cfg(feature = "bus")]
            {
                perceive::run_perceive(&cli.models_dir, args)
            }
            #[cfg(not(feature = "bus"))]
            {
                let _ = args;
                anyhow::bail!("perceive requires building with the `bus` feature")
            }
        }
        Commands::ListModels => run_list_models(&cli.models_dir),
        Commands::Version => run_version(),
    }
}

fn run_predict(models_dir: &Path, args: PredictArgs) -> anyhow::Result<()> {
    let registry = ModelRegistry::discover(models_dir)?;

    let entry = if let Some(ref model_key) = args.model {
        registry
            .get(model_key)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Model '{model_key}' not found. Use `list-models` to see available models."
                )
            })?
            .clone()
    } else if let Some(task) = args.task {
        let list = registry.list();
        let matching: Vec<&mana_models::registry::ModelEntry> = list
            .iter()
            .filter(|e| e.metadata.task == task)
            .copied()
            .collect();
        if matching.is_empty() {
            anyhow::bail!(
                "No model found for task '{}'. Use `list-models` to see available models.",
                task.as_str()
            );
        }
        let fp16 = matching.iter().find(|e| e.precision == "FP16");
        (*fp16
            .or_else(|| matching.first())
            .expect("matching non-empty — guarded above"))
        .clone()
    } else {
        anyhow::bail!(
            "Specify --model <MODEL_KEY> or --task <detect|segment|pose>. \
             Use `list-models` to see available models."
        );
    };

    tracing::info!(
        "Selected model: {} ({})",
        entry.name,
        entry.metadata.task.as_str()
    );
    tracing::info!(
        "Model: {} | imgsz={:?} | precision={} | classes={}",
        entry.metadata.model_name,
        entry.metadata.imgsz,
        entry.precision,
        entry.metadata.names.len(),
    );

    let mut config = InferenceConfig::new()
        .with_confidence(args.conf)
        .with_iou(args.iou)
        .with_max_det(args.max_det)
        .with_half(args.half)
        .with_save(args.save)
        .with_save_json(args.save_json);

    if let Some(sz) = args.imgsz {
        config = config.with_imgsz(sz, sz);
    }

    let device: Device = args
        .device
        .parse()
        .map_err(|e: String| anyhow::anyhow!("Invalid device '{}': {e}", args.device))?;
    config = config.with_device(device.clone());

    let session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        device,
        entry.metadata.clone(),
        0,
    )?;

    let nms = NmsParams::from(&config);
    let mut pipeline = Pipeline::from_session(session, nms);

    let source = resolve_source(args.source.as_deref());
    tracing::info!("Source: {:?}", source);

    let results = run_source(&mut pipeline, source, args.save, args.save_json)?;

    if results.is_empty() {
        tracing::warn!("No results produced.");
    } else {
        let total_pre: f64 = results.iter().filter_map(|r| r.speed.preprocess_ms).sum();
        let total_inf: f64 = results.iter().filter_map(|r| r.speed.inference_ms).sum();
        let total_post: f64 = results.iter().filter_map(|r| r.speed.postprocess_ms).sum();
        let n = results.len() as f64;
        tracing::info!(
            "Done. {n:.0} images — avg {:.1}ms pre + {:.1}ms inf + {:.1}ms post",
            total_pre / n,
            total_inf / n,
            total_post / n,
        );
    }

    Ok(())
}

fn run_list_models(models_dir: &Path) -> anyhow::Result<()> {
    if !models_dir.exists() {
        anyhow::bail!(
            "Models directory '{}' not found. Specify --models-dir <PATH>.",
            models_dir.display()
        );
    }

    let registry = ModelRegistry::discover(models_dir)?;
    let models = registry.list();

    if models.is_empty() {
        println!("No models found in '{}'.", models_dir.display());
        return Ok(());
    }

    println!(
        "{:<4} {:<24} {:<10} {:<8} {:<6}",
        "#", "Model", "Task", "Precision", "Size"
    );
    println!("{}", "-".repeat(60));

    for (i, entry) in models.iter().enumerate() {
        println!(
            "{:<4} {:<24} {:<10} {:<8} {:>4}x{:<4}",
            i + 1,
            entry.name,
            entry.metadata.task.as_str(),
            entry.precision,
            entry.metadata.imgsz.h,
            entry.metadata.imgsz.w,
        );
    }

    println!("\n{} model(s) total.", models.len());
    Ok(())
}

fn run_version() -> anyhow::Result<()> {
    println!("mana-vision v{}", env!("CARGO_PKG_VERSION"));
    Ok(())
}

fn resolve_source(source_arg: Option<&str>) -> mana_io::Source {
    let Some(s) = source_arg else {
        return mana_io::Source::Image(PathBuf::from("assets/bus.jpg"));
    };

    let path = PathBuf::from(s);
    if path.is_dir() {
        return mana_io::Source::Directory(path);
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let ext = ext.to_lowercase();
        if matches!(ext.as_str(), "mp4" | "avi" | "mov" | "mkv" | "webm") {
            return mana_io::Source::Video(path);
        }
    }
    if s.contains('*') {
        return mana_io::Source::Glob(s.to_string());
    }
    mana_io::Source::Image(path)
}

fn run_source<B: InferBackend, P: Postprocessor>(
    pipeline: &mut Pipeline<B, P>,
    source: mana_io::Source,
    save: bool,
    save_json: bool,
) -> anyhow::Result<Vec<mana_core::Results>> {
    use mana_io::SourceIterator;
    let iter = SourceIterator::new(source)?;
    let mut results = Vec::new();
    let run_dir = {
        let task = pipeline.task().as_str().to_lowercase();
        format!("runs/{task}/predict")
    };

    if save || save_json {
        std::fs::create_dir_all(&run_dir)?;
    }

    for item in iter {
        let (image, meta) = item?;
        let result = pipeline.predict_frame(&image, &meta.path, meta.source_id.as_deref())?;

        let (pre, inf, post) = result.speed.unwrap_or_defaults();
        tracing::debug!(
            "{:>4} — {:>4}×{:<4} {:6.1}ms pre + {:6.1}ms inf + {:6.1}ms post | {}",
            meta.index,
            result.orig_shape.w,
            result.orig_shape.h,
            pre,
            inf,
            post,
            mana_core::format_detections(&result),
        );

        if save {
            let mut annotator = mana_viz::Annotator::new();
            let file_name = std::path::Path::new(&result.path)
                .file_name()
                .unwrap_or(std::ffi::OsStr::new("output"));
            let mut img = (*image).clone();
            annotator.draw_results(&mut img, &result, None);
            img.save(std::path::Path::new(&run_dir).join(file_name))?;
        }
        if save_json {
            let stem = std::path::Path::new(&result.path)
                .file_stem()
                .unwrap_or(std::ffi::OsStr::new("output"));
            let json = pipeline.build_json(&result);
            std::fs::write(
                std::path::Path::new(&run_dir)
                    .join(stem)
                    .with_extension("json"),
                &json,
            )?;
        }

        results.push(result);
    }

    Ok(results)
}
