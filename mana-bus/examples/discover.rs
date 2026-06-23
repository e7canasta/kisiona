//! Discover and tail all `mana/**` services on this host.
//!
//! ```sh
//! cargo run -p mana-bus --example discover
//! ```

use mana_bus::discovery::list_mana_services;
use std::time::Duration;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init()
        .ok();

    eprintln!("watching mana/** services (poll every 1s, ctrl-c to stop)");
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    loop {
        let services = list_mana_services(&[])?;
        for s in &services {
            if seen.insert(s.name.clone()) {
                eprintln!("[+] {:<24} kind={:<11} node={}", s.name, s.kind, s.node_id);
            }
        }
        // Detect gone services too.
        let alive: std::collections::HashSet<String> =
            services.iter().map(|s| s.name.clone()).collect();
        let gone: Vec<String> = seen.difference(&alive).cloned().collect();
        for g in gone {
            eprintln!("[-] {g} (gone)");
            seen.remove(&g);
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}
