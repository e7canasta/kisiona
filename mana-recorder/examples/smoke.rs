//! End-to-end smoke: record 5s into a temp dir, inspect, replay.
//!
//! Pairs naturally with `cargo run -p mana-bus --example echo -- pub cam_smoke`
//! to produce traffic on a side terminal.
//!
//! ```sh
//! cargo run -p mana-recorder --example smoke
//! ```

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use mana_recorder::config::RecorderConfig;
use mana_recorder::inspect::{inspect, print_report};
use mana_recorder::recorder::RecorderLoop;
use mana_recorder::replay::{replay, ReplayOptions};

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init()
        .ok();

    let mut cfg = RecorderConfig::default();
    cfg.recorder.output_dir = std::env::temp_dir().join("mana-recorder-smoke");
    cfg.recorder.label = Some("smoke".into());
    cfg.recorder.discovery_interval_ms = 500;
    cfg.recorder.drain_interval_ms = 50;

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(5));
            stop.store(true, Ordering::SeqCst);
        });
    }
    let mut rec = RecorderLoop::new(cfg)?;
    let dir = rec.session_dir().to_path_buf();
    eprintln!("recording 5s into {}", dir.display());
    rec.run_until(stop)?;

    eprintln!("--- inspect ---");
    let report = inspect(&dir)?;
    print_report(&report);

    if report.total_records > 0 {
        eprintln!("--- replay (rate=4.0) ---");
        let stats = replay(
            &dir,
            &ReplayOptions { rate: 4.0, ..Default::default() },
            None,
        )?;
        eprintln!(
            "replay: events={} detections={} pulse={}",
            stats.events, stats.detections, stats.pulse
        );
    } else {
        eprintln!("(no records — start a publisher on mana/events/* to see something)");
    }
    Ok(())
}
