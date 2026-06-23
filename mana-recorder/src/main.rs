//! mana-recorder CLI — record / inspect / replay sessions.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use clap::{Parser, Subcommand};
use mana_recorder::{
    config::RecorderConfig,
    inspect::{inspect, print_report},
    recorder::{RecorderLoop, StopFlag},
    replay::{replay, ReplayOptions},
};

#[derive(Parser, Debug)]
#[command(
    name = "mana-recorder",
    version = env!("CARGO_PKG_VERSION"),
    about = "Record / inspect / replay mana-vision bus traffic (rosbag-style)",
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Record live bus traffic into a session directory.
    Record(RecordArgs),
    /// Walk an existing session and print a rosbag-info-style summary.
    Inspect {
        /// Path to a session directory (containing `manifest.toml`).
        #[arg(short, long)]
        dir: PathBuf,
    },
    /// Replay a session — re-publishes each record on
    /// `mana/<kind>/replay_<node>` (override the prefix with
    /// `--node-prefix`).
    Replay(ReplayArgs),
}

#[derive(Parser, Debug)]
struct RecordArgs {
    /// Optional TOML config.  See `configs/recorder.toml`.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Override `[recorder].output_dir`.
    #[arg(long)]
    output_dir: Option<PathBuf>,
    /// Human-readable label appended to the session name.
    #[arg(long)]
    label: Option<String>,
    /// Comma-separated whitelist of kinds (`events,detections,pulse`).
    /// Empty = all three.
    #[arg(long)]
    kinds: Option<String>,
    /// Stop after this many seconds (0 = run until Ctrl-C).
    #[arg(long, default_value = "0")]
    duration_s: u64,
    /// Discovery poll interval in ms.
    #[arg(long)]
    discovery_interval_ms: Option<u64>,
}

#[derive(Parser, Debug)]
struct ReplayArgs {
    /// Path to a session directory.
    #[arg(short, long)]
    dir: PathBuf,
    /// Playback speed multiplier (1.0 = real time, 2.0 = 2× faster).
    #[arg(long, default_value = "1.0")]
    rate: f64,
    /// Override the `replay_` prefix prepended to the recorded
    /// `node_id` before re-publishing.
    #[arg(long, default_value = "replay_")]
    node_prefix: String,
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
    match cli.cmd {
        Cmd::Record(args) => run_record(args),
        Cmd::Inspect { dir } => run_inspect(dir),
        Cmd::Replay(args) => run_replay(args),
    }
}

fn run_record(args: RecordArgs) -> anyhow::Result<()> {
    let mut cfg = if let Some(path) = &args.config {
        RecorderConfig::from_path(path)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?
    } else {
        RecorderConfig::default()
    };
    if let Some(dir) = args.output_dir {
        cfg.recorder.output_dir = dir;
    }
    if let Some(label) = args.label {
        cfg.recorder.label = Some(label);
    }
    if let Some(kinds_csv) = args.kinds {
        cfg.recorder.kinds = kinds_csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    if let Some(ms) = args.discovery_interval_ms {
        cfg.recorder.discovery_interval_ms = ms;
    }

    let stop: StopFlag = Arc::new(AtomicBool::new(false));
    install_ctrlc(stop.clone())?;

    let mut rec = RecorderLoop::new(cfg)?;
    eprintln!("record: session={}", rec.session_dir().display());

    if args.duration_s > 0 {
        let stop_for_timer = stop.clone();
        let dur = std::time::Duration::from_secs(args.duration_s);
        std::thread::spawn(move || {
            std::thread::sleep(dur);
            stop_for_timer.store(true, Ordering::SeqCst);
        });
    }

    rec.run_until(stop)
}

fn run_inspect(dir: PathBuf) -> anyhow::Result<()> {
    let report = inspect(&dir)?;
    print_report(&report);
    Ok(())
}

fn run_replay(args: ReplayArgs) -> anyhow::Result<()> {
    let opts = ReplayOptions {
        rate: args.rate,
        node_prefix: args.node_prefix,
    };
    let stop: StopFlag = Arc::new(AtomicBool::new(false));
    install_ctrlc(stop.clone())?;
    let stats = replay(&args.dir, &opts, Some(stop))?;
    eprintln!(
        "replay: events={} detections={} pulse={}",
        stats.events, stats.detections, stats.pulse
    );
    Ok(())
}

fn install_ctrlc(stop: StopFlag) -> anyhow::Result<()> {
    ctrlc::set_handler(move || {
        eprintln!("ctrl-c received, stopping…");
        stop.store(true, Ordering::SeqCst);
    })?;
    Ok(())
}
