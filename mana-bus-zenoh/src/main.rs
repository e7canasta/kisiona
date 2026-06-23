//! `mana-bus-zenoh` daemon — one instance per box.
//!
//! ```sh
//! mana-bus-zenoh --listen tcp/0.0.0.0:7447 --kinds events,detections
//! mana-bus-zenoh --connect tcp/192.168.1.20:7447
//! mana-bus-zenoh --config /etc/mana/bridge.toml
//! ```

use std::path::PathBuf;

use clap::Parser;
use mana_bus_zenoh::{Bridge, Config};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "mana-bus-zenoh",
    version = env!("CARGO_PKG_VERSION"),
    about = "Cross-host bridge for mana-bus over Zenoh",
)]
struct Args {
    /// TOML config file.  CLI flags override individual fields.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Override: Zenoh peer endpoint(s) to listen on.  Repeatable.
    #[arg(long)]
    listen: Vec<String>,

    /// Override: Zenoh peer endpoint(s) to connect to.  Repeatable.
    #[arg(long)]
    connect: Vec<String>,

    /// Override: comma-separated kinds to bridge (e.g. `events,detections`).
    #[arg(long, value_delimiter = ',')]
    kinds: Vec<String>,

    /// Disable egress (SHM → Zenoh).
    #[arg(long)]
    no_egress: bool,

    /// Disable ingress (Zenoh → SHM).
    #[arg(long)]
    no_ingress: bool,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let args = Args::parse();
    let mut config = match args.config.as_deref() {
        Some(p) => Config::from_path(p)?,
        None => Config::default_local(),
    };

    if !args.listen.is_empty() {
        config.listen = args.listen;
    }
    if !args.connect.is_empty() {
        config.connect = args.connect;
    }
    if !args.kinds.is_empty() {
        config.kinds = args.kinds;
    }
    if args.no_egress {
        config.egress = false;
    }
    if args.no_ingress {
        config.ingress = false;
    }

    let bridge = Bridge::start(config)?;
    bridge.run()?;
    Ok(())
}
