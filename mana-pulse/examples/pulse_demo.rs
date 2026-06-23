//! Synthetic pulse producer — useful to test discovery + aggregator
//! without running mana-engine.
//!
//! ```sh
//! cargo run -p mana-pulse --example pulse_demo --features bus -- demo_node
//! # in another terminal
//! cargo run -p mana-bus --example discover
//! ```

use mana_pulse::{observe, Level};
use std::time::Duration;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init()
        .ok();

    let node_id = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "demo_node".to_string());

    mana_pulse::start(mana_pulse::Config {
        node_id: node_id.clone(),
        ..Default::default()
    });

    let ticker = mana_pulse::SnapshotTicker::start(Duration::from_secs(1))?;
    eprintln!("publishing mana/pulse/{node_id} every 1s. Ctrl-C to stop.");

    let mut i = 0u64;
    loop {
        observe::counter("frames").inc();
        observe::histogram("inference_ms").record((10.0 + (i % 7) as f32 * 1.5).into());
        if i % 25 == 0 {
            observe::event("decode", Level::Warn, &format!("synthetic warning #{i}"));
        }
        i += 1;
        std::thread::sleep(Duration::from_millis(40));
    }
}
