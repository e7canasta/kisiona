//! `perceive` subcommand — run mana-vision as the **perception fabric**:
//! control-plane-driven and reconfigurable, publishing detections to
//! per-`(stream, model)` slots that a brain reads.
//!
//! This is **one** composition of the building blocks (see `serve` for
//! another), not a monolith.  It assembles: a config-built `Pipeline` split
//! into a grab source (fed to a [`SlotFrameProvider`] on a grab thread) and an
//! inference engine (driven on demand via `predict_frame`), wired to a
//! [`PerceptionService`] whose `poll_once` reconciles the desired spec and runs
//! the due perceptions.
//!
//! The spec is seeded from CLI args so it runs standalone (the replay / shadow
//! path, before a brain exists); a brain can override it live on the control
//! topic (latest-wins by epoch).
//!
//! Compile-verified; running it needs a real config (model + source).

use crate::PerceiveArgs;
use mana_bus::payload::{Cadence, PerceptionNode, PerceptionSpecMsg};
use mana_bus::{Node, Topic};
use mana_engine::build_from_toml;
use mana_engine::perception_runner::{
    pump_source, PerceptionService, PipelineHandler, SlotFrameProvider,
};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

pub fn run_perceive(_models_dir: &Path, args: PerceiveArgs) -> anyhow::Result<()> {
    let config_path = args
        .config
        .clone()
        .ok_or_else(|| anyhow::anyhow!("perceive requires --config <PATH>"))?;
    if !config_path.exists() {
        anyhow::bail!("config file not found: {}", config_path.display());
    }

    let node_id = args
        .node_id
        .clone()
        .unwrap_or_else(|| format!("mana-perceive-{}", std::process::id()));
    let stream_id = args.stream.clone();
    let cadence = parse_cadence(&args.cadence)?;

    install_signal_handler()?;

    // Build the pipeline from config, then split it: the source feeds the grab,
    // the pipeline runs inference on demand via predict_frame.
    let (mut pipeline, config) = build_from_toml(&config_path)
        .map_err(|e| anyhow::anyhow!("failed to build pipeline from {}: {e}", config_path.display()))?;
    let model_id = config.model.name.clone();
    let source = pipeline.take_source();

    tracing::info!(
        node_id = %node_id, stream = %stream_id, model = %model_id, ?cadence,
        "mana-vision perceive starting"
    );

    // Shared slot: the grab thread fills it, the runner reads it.
    let provider = Arc::new(SlotFrameProvider::new());
    let stop = Arc::new(AtomicBool::new(false));

    // Grab thread: pump the source into the slot until shutdown.
    let grab = {
        let provider = provider.clone();
        let stop = stop.clone();
        let stream = stream_id.clone();
        let mut source = source;
        std::thread::spawn(move || {
            if let Err(e) = pump_source(source.as_mut(), &stream, &provider, || {
                stop.load(Ordering::Relaxed)
            }) {
                tracing::error!(error = %e, "grab loop ended with error");
            }
        })
    };

    // The service drives inference: the Pipeline (via predict_frame) is the
    // InferHandler.
    let mut service = PerceptionService::new(&node_id, provider.clone(), PipelineHandler(pipeline))
        .map_err(|e| anyhow::anyhow!("failed to start perception service: {e}"))?;

    // Seed the initial spec on our own control topic so it runs standalone; a
    // brain can override it later (latest-wins by epoch).  Published after the
    // service's subscriber exists so the sample is not lost.
    seed_initial_spec(&node_id, &stream_id, &model_id, cadence)?;

    // Driver loop — the pacing is policy and lives here, not in the service.
    let idle = Duration::from_millis(args.idle_ms.max(1));
    while !SHUTDOWN.load(Ordering::Acquire) {
        if service.poll_once(Instant::now()) == 0 {
            std::thread::sleep(idle);
        }
    }

    stop.store(true, Ordering::Relaxed);
    let _ = grab.join();
    tracing::info!("perceive loop finished");
    Ok(())
}

/// Publish a one-node spec to this node's control topic as the standalone
/// starting point (epoch 1).
fn seed_initial_spec(
    node_id: &str,
    stream_id: &str,
    model_id: &str,
    cadence: Cadence,
) -> anyhow::Result<()> {
    let bus_node = Node::current().map_err(|e| anyhow::anyhow!("bus node: {e}"))?;
    let publisher = bus_node
        .publisher(&Topic::<PerceptionSpecMsg>::perception_spec(node_id))
        .map_err(|e| anyhow::anyhow!("spec publisher: {e}"))?;
    let node = PerceptionNode::new(stream_id, model_id, None, 0, cadence);
    let spec = PerceptionSpecMsg::new(1, &[node]);
    publisher
        .send(spec)
        .map_err(|e| anyhow::anyhow!("seed spec: {e}"))?;
    tracing::info!(stream = %stream_id, model = %model_id, "seeded initial perception spec");
    Ok(())
}

fn install_signal_handler() -> anyhow::Result<()> {
    ctrlc::set_handler(|| {
        tracing::info!("shutdown signal received");
        SHUTDOWN.store(true, Ordering::Release);
    })
    .map_err(|e| anyhow::anyhow!("failed to install signal handler: {e}"))
}

/// Parse a cadence: `on-frame-change` | `once` | `periodic:<dur>` |
/// `cron:<dur>`, where `<dur>` is `<n>ms` or `<n>s`.
fn parse_cadence(s: &str) -> anyhow::Result<Cadence> {
    let s = s.trim();
    match s {
        "on-frame-change" | "onframechange" => Ok(Cadence::OnFrameChange),
        "once" => Ok(Cadence::Once),
        _ => {
            if let Some(rest) = s.strip_prefix("periodic:") {
                return Ok(Cadence::Periodic(parse_dur(rest)?));
            }
            if let Some(rest) = s.strip_prefix("cron:") {
                return Ok(Cadence::Cron(parse_dur(rest)?));
            }
            anyhow::bail!(
                "invalid cadence '{s}' (use on-frame-change | once | periodic:<dur> | cron:<dur>)"
            )
        }
    }
}

fn parse_dur(s: &str) -> anyhow::Result<Duration> {
    let s = s.trim();
    if let Some(n) = s.strip_suffix("ms") {
        return Ok(Duration::from_millis(
            n.trim().parse().map_err(|_| anyhow::anyhow!("invalid ms: {n}"))?,
        ));
    }
    if let Some(n) = s.strip_suffix('s') {
        return Ok(Duration::from_secs_f64(
            n.trim().parse().map_err(|_| anyhow::anyhow!("invalid s: {n}"))?,
        ));
    }
    anyhow::bail!("invalid duration '{s}' (use <n>ms or <n>s)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cadence_variants() {
        assert_eq!(parse_cadence("on-frame-change").unwrap(), Cadence::OnFrameChange);
        assert_eq!(parse_cadence("once").unwrap(), Cadence::Once);
        assert_eq!(
            parse_cadence("periodic:100ms").unwrap(),
            Cadence::Periodic(Duration::from_millis(100))
        );
        assert_eq!(
            parse_cadence("cron:2s").unwrap(),
            Cadence::Cron(Duration::from_secs(2))
        );
        assert!(parse_cadence("nonsense").is_err());
    }
}
