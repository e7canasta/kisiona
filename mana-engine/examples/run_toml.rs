//! Run a pipeline from a TOML config file.
//!
//! ```sh
//! cargo run --example run_toml --features video -- \
//!   --config ../configs/i7_irisxe_seg.toml --max-frames 10
//! ```

use clap::Parser;
use std::path::PathBuf;

use mana_engine::{build_from_toml, Runner};

#[derive(Parser, Debug)]
#[command(name = "run_toml", about = "Run pipeline from TOML config")]
struct Args {
    #[arg(short, long)]
    config: PathBuf,

    #[arg(long, default_value = "0")]
    max_frames: usize,

    #[arg(long, default_value = "0")]
    max_seconds: u64,

    #[arg(long)]
    pipelined: bool,

    #[arg(long)]
    log_json: bool,

    #[arg(long)]
    node_id: Option<String>,

    #[arg(long)]
    pulse: bool,

    #[arg(long, default_value = "1000")]
    pulse_interval_ms: u64,

    #[arg(long)]
    bus_detections: bool,

    #[arg(long)]
    bus_poses: bool,

    #[arg(long)]
    bus_segments: bool,

    #[arg(long)]
    bus_frames: bool,

    #[arg(long, default_value = "5")]
    bus_frames_every_n: u32,

    #[arg(long)]
    bus_crops: bool,

    #[arg(long, default_value = "0")]
    save_every_n: u32,

    #[arg(long)]
    save_on_state_change: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let env_filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());

    if args.log_json {
        tracing_subscriber::fmt()
            .json()
            .with_current_span(true)
            .with_span_list(false)
            .with_target(true)
            .with_writer(std::io::stdout)
            .with_env_filter(env_filter)
            .try_init()
            .ok();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .try_init()
            .ok();
    }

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

    if !args.config.exists() {
        anyhow::bail!("config not found: {}", args.config.display());
    }

    let (pipeline, cfg) = build_from_toml(&args.config).map_err(|e| anyhow::anyhow!("{e}"))?;

    // Resolve the node id once
    #[cfg(any(
        feature = "pulse",
        feature = "bus-detections",
        feature = "bus-poses",
        feature = "bus-segments",
        feature = "bus-frames",
        feature = "bus-crops"
    ))]
    let node_id = args
        .node_id
        .clone()
        .or_else(|| std::env::var("MANA_NODE_ID").ok())
        .unwrap_or_else(|| {
            let host = std::env::var("HOSTNAME").unwrap_or_else(|_| "host".into());
            let pid = std::process::id();
            format!("{host}-{pid}")
        });

    // --- Configure runner ---
    let mut out_cfg = cfg.output.clone();
    if args.save_every_n > 0 {
        out_cfg.save_every_n = Some(args.save_every_n);
        out_cfg.save = true;
        out_cfg.save_json = true;
        eprintln!("debug: save every {} frames", args.save_every_n);
    }
    if args.save_on_state_change {
        out_cfg.save_on_state_change = true;
        out_cfg.save = true;
        out_cfg.save_json = true;
        eprintln!("debug: save on diag_flags state change");
    }
    let mut runner = Runner::new(pipeline, max_frames, deadline).with_output(
        out_cfg,
        &cfg.model.name,
        &cfg.model.precision,
        &cfg.inference.device,
    );

    // --- Enable optional features ---

    #[cfg(feature = "pulse")]
    if args.pulse {
        runner
            .pipeline_mut()
            .enable_pulse(&node_id, args.pulse_interval_ms)
            .map_err(|e| anyhow::anyhow!("enable_pulse: {e}"))?;
        eprintln!(
            "pulse: mana/pulse/{node_id} every {}ms",
            args.pulse_interval_ms
        );
    }
    #[cfg(not(feature = "pulse"))]
    if args.pulse {
        anyhow::bail!("--pulse passed but built without `pulse` feature");
    }

    #[cfg(feature = "bus-detections")]
    if args.bus_detections {
        runner
            .pipeline_mut()
            .enable_bus_detections(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_detections: {e}"))?;
        eprintln!("bus: mana/detections/{node_id}");
    }
    #[cfg(not(feature = "bus-detections"))]
    if args.bus_detections {
        anyhow::bail!("--bus-detections passed but built without `bus-detections` feature");
    }

    #[cfg(feature = "bus-poses")]
    if args.bus_poses {
        runner
            .pipeline_mut()
            .enable_bus_poses(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_poses: {e}"))?;
        eprintln!("bus: mana/poses/{node_id}");
    }
    #[cfg(not(feature = "bus-poses"))]
    if args.bus_poses {
        anyhow::bail!("--bus-poses passed but built without `bus-poses` feature");
    }

    #[cfg(feature = "bus-segments")]
    if args.bus_segments {
        runner
            .pipeline_mut()
            .enable_bus_segments(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_segments: {e}"))?;
        eprintln!("bus: mana/segments/{node_id}");
    }
    #[cfg(not(feature = "bus-segments"))]
    if args.bus_segments {
        anyhow::bail!("--bus-segments passed but built without `bus-segments` feature");
    }

    #[cfg(feature = "bus-frames")]
    if args.bus_frames {
        runner
            .pipeline_mut()
            .enable_bus_frames(&node_id, args.bus_frames_every_n)
            .map_err(|e| anyhow::anyhow!("enable_bus_frames: {e}"))?;
        eprintln!(
            "bus: mana/frames/{node_id} every {} frame(s)",
            args.bus_frames_every_n
        );
    }
    #[cfg(not(feature = "bus-frames"))]
    if args.bus_frames {
        anyhow::bail!("--bus-frames passed but built without `bus-frames` feature");
    }

    #[cfg(feature = "bus-crops")]
    if args.bus_crops {
        runner
            .pipeline_mut()
            .enable_bus_crops(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_crops: {e}"))?;
        eprintln!("bus: mana/crops/{node_id}");
    }
    #[cfg(not(feature = "bus-crops"))]
    if args.bus_crops {
        anyhow::bail!("--bus-crops passed but built without `bus-crops` feature");
    }

    // --- Print config summary ---
    eprintln!(
        "config: source={}::{}  model={}  infer={}::{}  conf={} iou={}",
        cfg.sources
            .first()
            .map(|s| s.source_type.as_str())
            .unwrap_or("none"),
        cfg.sources
            .first()
            .and_then(|s| s.path.as_deref())
            .or_else(|| cfg.sources.first().and_then(|s| s.id.as_deref()))
            .unwrap_or("(rtsp)"),
        cfg.model.name,
        cfg.inference.backend,
        cfg.inference.device,
        cfg.postprocess.confidence,
        cfg.postprocess.iou,
    );

    let task = runner.pipeline_mut().task();
    let imgsz = runner.pipeline_mut().input_size();
    let nclasses = runner.pipeline_mut().num_classes();
    eprintln!("loaded: task={task:?} imgsz={imgsz:?} classes={nclasses}");
    for branch in &cfg.branches {
        eprintln!(
            "loaded branch: id={} model={} backend={} device={}",
            branch.id, branch.model.name, branch.inference.backend, branch.inference.device
        );
    }

    if cfg.output.save || cfg.output.save_json {
        eprintln!("saving to {}", cfg.output.dir);
    }

    let mode = if args.pipelined {
        "pipelined"
    } else {
        "streaming"
    };
    eprintln!("running: mode={mode} max_frames={max_frames}");

    // --- Run ---
    let done = if args.pipelined {
        runner
            .run_pipelined()
            .map_err(|e| anyhow::anyhow!("pipeline: {e}"))?
    } else {
        runner
            .run_streaming()
            .map_err(|e| anyhow::anyhow!("pipeline: {e}"))?
    };

    let total_ms = runner.elapsed_ms();
    let avg_ms = total_ms / done.max(1) as f64;
    let avg_fps = done as f64 / (total_ms / 1000.0).max(0.001);
    eprintln!("done: {done} frames in {total_ms:.0}ms ({avg_ms:.1}ms avg, {avg_fps:.1}fps avg)",);

    Ok(())
}
