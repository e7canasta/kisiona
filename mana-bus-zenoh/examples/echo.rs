//! Smoke pub/sub over Zenoh — useful for "does my LAN/multicast work" tests.
//!
//! ```sh
//! # Terminal A:
//! cargo run -p mana-bus-zenoh --example echo -- sub mana/events/*
//!
//! # Terminal B:
//! cargo run -p mana-bus-zenoh --example echo -- pub mana/events/test "hello"
//! ```
//!
//! This bypasses the bridge entirely — it's a raw Zenoh check.

use clap::Parser;
use tracing_subscriber::EnvFilter;
use zenoh::Wait;

#[derive(Parser, Debug)]
struct Args {
    /// `pub` or `sub`.
    mode: String,
    /// Key expression.
    keyexpr: String,
    /// Payload (only used for `pub`).
    #[arg(default_value = "")]
    payload: String,
    /// Optional Zenoh peer to connect to (for `sub`/`pub` in unicast LANs).
    #[arg(long)]
    connect: Vec<String>,
    /// Optional listen endpoint.
    #[arg(long)]
    listen: Vec<String>,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let args = Args::parse();

    let mut zcfg = zenoh::Config::default();
    for ep in &args.listen {
        zcfg.insert_json5("listen/endpoints", &format!("[\"{ep}\"]"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    for ep in &args.connect {
        zcfg.insert_json5("connect/endpoints", &format!("[\"{ep}\"]"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let session = zenoh::open(zcfg)
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    match args.mode.as_str() {
        "pub" => {
            session
                .put(&args.keyexpr, args.payload.into_bytes())
                .wait()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            eprintln!("published to {}", args.keyexpr);
            std::thread::sleep(std::time::Duration::from_millis(300));
        }
        "sub" => {
            let sub = session
                .declare_subscriber(&args.keyexpr)
                .wait()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            eprintln!("subscribed to {}", args.keyexpr);
            loop {
                match sub.recv() {
                    Ok(s) => {
                        let bytes = s.payload().to_bytes().to_vec();
                        let preview = String::from_utf8_lossy(&bytes);
                        eprintln!(
                            "{} ({} B): {:?}",
                            s.key_expr().as_str(),
                            bytes.len(),
                            preview
                        );
                    }
                    Err(e) => {
                        eprintln!("recv error: {e}");
                        break;
                    }
                }
            }
        }
        other => anyhow::bail!("unknown mode {other:?}; use pub|sub"),
    }
    Ok(())
}
