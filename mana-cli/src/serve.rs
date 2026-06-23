use crate::ServeArgs;
use mana_engine::build_from_toml;

#[cfg(feature = "bus")]
use mana_core::NmsParams;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(feature = "bus")]
use std::sync::{Arc, Mutex};

const ENV_SERVE_CONFIG: &str = "MANA_SERVE_CONFIG";
const ENV_NODE_ID: &str = "MANA_NODE_ID";

static SHUTDOWN: AtomicBool = AtomicBool::new(false);
static SIGNAL_HANDLER_INSTALLED: OnceLock<()> = OnceLock::new();

// ── Orchestrator ─────────────────────────────────────────────────

pub fn run_serve(_models_dir: &Path, args: ServeArgs) -> anyhow::Result<()> {
    let config_path = resolve_config_path(args.config.as_deref())?;
    install_signal_handlers()?;

    let limits = Limits::build(&args)?;
    tracing::info!(
        config = %config_path.display(),
        node_id = %limits.node_id,
        debug = args.debug,
        "mana-vision serve starting"
    );

    let mut ctx = PipelineContext::init(&config_path, &limits)?;
    publish_lifecycle_start(&ctx);

    let debug = DebugOutput::try_init(args.debug, &ctx)?;
    let stream_result = stream_with_context(&mut ctx, &limits, debug);

    publish_lifecycle_stop(&ctx, &stream_result);

    stream_result.map_err(|e| anyhow::anyhow!("{e}"))?;
    tracing::info!("serve loop finished");
    Ok(())
}

// ── Limits ───────────────────────────────────────────────────────

struct Limits {
    node_id: String,
    max_frames: usize,
    deadline: Option<Instant>,
    pulse_interval_ms: u64,
}

impl Limits {
    fn build(args: &ServeArgs) -> anyhow::Result<Self> {
        let node_id = args
            .node_id
            .clone()
            .or_else(|| std::env::var(ENV_NODE_ID).ok())
            .unwrap_or_else(|| format!("mana-serve-{}", std::process::id()));

        let max_frames = if args.max_frames == 0 {
            usize::MAX
        } else {
            args.max_frames
        };

        let deadline = args
            .deadline
            .as_deref()
            .map(parse_duration)
            .transpose()?
            .map(|d| Instant::now() + d);

        Ok(Self {
            node_id,
            max_frames,
            deadline,
            pulse_interval_ms: args.pulse_interval_ms,
        })
    }
}

// ── PipelineContext ──────────────────────────────────────────────

struct PipelineContext {
    pipeline: mana_engine::Pipeline<
        Box<dyn mana_engine::InferBackend>,
        Box<dyn mana_engine::Postprocessor>,
    >,
    config: mana_engine::PipelineConfig,
    node_id: String,

    #[cfg(feature = "bus")]
    events_pub: mana_bus::Publisher<mana_bus::payload::CriticalEventMsg>,
    #[cfg(feature = "bus")]
    control_sub: Option<mana_bus::Subscriber<mana_bus::payload::ConfigUpdateMsg>>,
    #[cfg(feature = "bus")]
    nms_handle: Option<Arc<Mutex<Option<NmsParams>>>>,
}

impl PipelineContext {
    fn init(config_path: &Path, limits: &Limits) -> anyhow::Result<Self> {
        std::env::set_var(ENV_NODE_ID, &limits.node_id);

        let (mut pipeline, config) = build_from_toml(config_path)
            .map_err(|e| anyhow::anyhow!("failed to build pipeline from {}: {e}", config_path.display()))?;

        enable_bus_features(
            &mut pipeline,
            &limits.node_id,
            limits.pulse_interval_ms,
            &config,
        )?;

        #[cfg(feature = "bus")]
        let (events_pub, control_sub, nms_handle) = {
            let bus_node = mana_bus::Node::current()
                .map_err(|e| anyhow::anyhow!("failed to create bus node: {e}"))?;
            let events_pub = bus_node
                .publisher(&mana_bus::Topic::events(&limits.node_id))
                .map_err(|e| anyhow::anyhow!("failed to create events publisher: {e}"))?;
            let nms_handle = pipeline.nms_handle();
            let control_topic = mana_bus::Topic::control(&limits.node_id);
            let (sub, handle) = match bus_node.subscriber(&control_topic) {
                Ok(sub) => {
                    tracing::info!(topic = %control_topic.name(), "subscribed to control channel");
                    (Some(sub), Some(nms_handle))
                }
                Err(e) => {
                    tracing::warn!(node_id = %limits.node_id, error = %e, "failed to subscribe to control channel, hot reconfig disabled");
                    (None, None)
                }
            };
            (events_pub, sub, handle)
        };

        Ok(Self {
            pipeline,
            config,
            node_id: limits.node_id.clone(),
            #[cfg(feature = "bus")]
            events_pub,
            #[cfg(feature = "bus")]
            control_sub,
            #[cfg(feature = "bus")]
            nms_handle,
        })
    }

    #[cfg(feature = "bus")]
    fn publish_event(
        &self,
        level: mana_bus::payload::EventLevel,
        source: &str,
        message: &str,
    ) {
        let msg = mana_bus::payload::CriticalEventMsg::new(level, source, message);
        match self.events_pub.send(msg) {
            Ok(()) => tracing::info!(node_id = %self.node_id, ?level, %source, %message, "event published"),
            Err(e) => tracing::warn!(node_id = %self.node_id, error = %e, "failed to publish event"),
        }
    }
}

// ── Lifecycle events ─────────────────────────────────────────────

#[cfg(feature = "bus")]
fn publish_lifecycle_start(ctx: &PipelineContext) {
    let task = ctx.pipeline.task();
    ctx.publish_event(
        mana_bus::payload::EventLevel::Info,
        "serve",
        &format!(
            "task={task} model={} precision={} device={}",
            ctx.config.model.name,
            ctx.config.model.precision,
            ctx.config.inference.device,
        ),
    );
}

#[cfg(not(feature = "bus"))]
fn publish_lifecycle_start(_ctx: &PipelineContext) {}

#[cfg(feature = "bus")]
fn publish_lifecycle_stop(ctx: &PipelineContext, result: &Result<(), mana_core::ManaError>) {
    let (level, msg) = match result {
        Ok(()) => (
            mana_bus::payload::EventLevel::Info,
            "service stopped".to_string(),
        ),
        Err(e) => (
            mana_bus::payload::EventLevel::Error,
            format!("service error: {e}"),
        ),
    };
    ctx.publish_event(level, "serve", &msg);
}

#[cfg(not(feature = "bus"))]
fn publish_lifecycle_stop(_ctx: &PipelineContext, _result: &Result<(), mana_core::ManaError>) {}

// ── Streaming loop ───────────────────────────────────────────────

#[cfg(feature = "bus")]
fn stream_with_context(
    ctx: &mut PipelineContext,
    limits: &Limits,
    debug: Option<DebugOutput>,
) -> Result<(), mana_core::ManaError> {
    let mut loop_state = ServeLoop::new(limits, debug);
    let mut sub = ctx.control_sub.take();
    let handle = ctx.nms_handle.take();
    ctx.pipeline.run_streaming(|results, frame, annotator| {
        drain_control_loop(&mut sub, &handle);
        loop_state.on_frame(results, frame, annotator)
    })
}

#[cfg(not(feature = "bus"))]
fn stream_with_context(
    ctx: &mut PipelineContext,
    limits: &Limits,
    debug: Option<DebugOutput>,
) -> Result<(), mana_core::ManaError> {
    let mut loop_state = ServeLoop::new(limits, debug);
    ctx.pipeline
        .run_streaming(|results, frame, annotator| loop_state.on_frame(results, frame, annotator))
}

// ── DebugOutput ──────────────────────────────────────────────────

struct DebugOutput {
    run_dir: String,
    save: bool,
    save_json: bool,
    save_every_n: Option<u32>,
    save_on_state_change: bool,
    model_name: String,
    model_device: String,
    model_precision: String,
    task: String,
}

impl DebugOutput {
    fn try_init(debug: bool, ctx: &PipelineContext) -> anyhow::Result<Option<Self>> {
        // Enable saving when the TOML says so, or --debug override.
        let save_wanted = ctx.config.output.save || ctx.config.output.save_json;
        if !debug && !save_wanted {
            return Ok(None);
        }
        let task = ctx.pipeline.task().to_string();
        let out_dir = ctx.config.output.dir.trim().to_string();
        let run_dir = if out_dir.is_empty() || out_dir == "outputs/run" {
            format!("runs/{task}/predict")
        } else {
            out_dir
        };
        std::fs::create_dir_all(&run_dir)?;
        Ok(Some(Self {
            run_dir,
            save: ctx.config.output.save || debug,
            save_json: ctx.config.output.save_json || debug,
            save_every_n: ctx.config.output.save_every_n,
            save_on_state_change: ctx.config.output.save_on_state_change,
            model_name: ctx.config.model.name.clone(),
            model_device: ctx.config.inference.device.clone(),
            model_precision: ctx.config.model.precision.clone(),
            task,
        }))
    }
}

// ── ServeLoop ────────────────────────────────────────────────────

struct ServeLoop {
    count: usize,
    max_frames: usize,
    deadline: Option<Instant>,
    debug_output: Option<DebugOutput>,
    last_diag: HashMap<String, u16>,
    shutdown_signaled: bool,
}

impl ServeLoop {
    fn new(limits: &Limits, debug: Option<DebugOutput>) -> Self {
        Self {
            count: 0,
            max_frames: limits.max_frames,
            deadline: limits.deadline,
            debug_output: debug,
            last_diag: HashMap::new(),
            shutdown_signaled: false,
        }
    }

    fn on_frame(
        &mut self,
        results: mana_core::Results,
        frame: &mana_engine::Frame,
        annotator: &mut dyn mana_engine::Annotator,
    ) -> std::ops::ControlFlow<()> {
        self.count += 1;

        if SHUTDOWN.load(Ordering::Acquire) {
            if !self.shutdown_signaled {
                self.shutdown_signaled = true;
                tracing::info!(count = self.count, "shutdown signal received, stopping pipeline");
            }
            return std::ops::ControlFlow::Break(());
        }

        if self.count >= self.max_frames {
            return std::ops::ControlFlow::Break(());
        }

        if let Some(dl) = self.deadline {
            if Instant::now() >= dl {
                return std::ops::ControlFlow::Break(());
            }
        }

        if let Some(ref debug) = self.debug_output {
            let cfg = mana_engine::OutputConfig {
                save: debug.save,
                save_json: debug.save_json,
                save_every_n: debug.save_every_n,
                save_on_state_change: debug.save_on_state_change,
                dir: debug.run_dir.clone(),
                ..Default::default()
            };
            mana_engine::try_save_debug_output(
                &cfg,
                &results,
                frame,
                annotator,
                self.count,
                &mut self.last_diag,
                &debug.task,
                &debug.model_name,
                &debug.model_device,
                &debug.model_precision,
            );
        }

        std::ops::ControlFlow::Continue(())
    }
}

// ── Bus feature helpers ──────────────────────────────────────────

fn enable_bus_features(
    pipeline: &mut mana_engine::Pipeline<
        Box<dyn mana_engine::InferBackend>,
        Box<dyn mana_engine::Postprocessor>,
    >,
    node_id: &str,
    pulse_interval_ms: u64,
    _config: &mana_engine::PipelineConfig,
) -> anyhow::Result<()> {
    #[cfg(any(feature = "bus-poses", feature = "bus-segments"))]
    let task = pipeline.task();

    #[cfg(feature = "pulse-bus")]
    {
        pipeline.enable_pulse(node_id, pulse_interval_ms)?;
        tracing::info!("pulse heartbeat enabled on mana/pulse/{node_id}");
    }

    #[cfg(feature = "bus-detections")]
    {
        pipeline.enable_bus_detections(node_id)?;
        tracing::info!("detections publishing on mana/detections/{node_id}");
    }

    #[cfg(feature = "bus-poses")]
    {
        let auto_enable = task == mana_core::Task::Pose
            || _config.branches.iter().any(|b| {
                b.model.name.to_lowercase().contains("pose")
            });
        if auto_enable {
            pipeline.enable_bus_poses(node_id)?;
            tracing::info!("poses publishing on mana/poses/{node_id}");
        }
    }

    #[cfg(feature = "bus-segments")]
    {
        let auto_enable = task == mana_core::Task::Segment
            || _config.branches.iter().any(|b| {
                b.model.name.to_lowercase().contains("seg")
            });
        if auto_enable {
            pipeline.enable_bus_segments(node_id)?;
            tracing::info!("segments publishing on mana/segments/{node_id}");
        }
    }

    #[cfg(feature = "bus-entities")]
    {
        pipeline.enable_bus_entities(node_id)?;
        tracing::info!("tracked entities publishing on mana/entities/{node_id}");
    }

    Ok(())
}

// ── Utility functions ────────────────────────────────────────────

fn resolve_config_path(arg: Option<&Path>) -> anyhow::Result<std::path::PathBuf> {
    if let Some(path) = arg {
        if !path.exists() {
            anyhow::bail!("config file not found: {}", path.display());
        }
        return Ok(path.to_path_buf());
    }
    if let Ok(env_path) = std::env::var(ENV_SERVE_CONFIG) {
        let path = std::path::PathBuf::from(&env_path);
        if !path.exists() {
            anyhow::bail!(
                "config file from {ENV_SERVE_CONFIG} not found: {}",
                path.display()
            );
        }
        return Ok(path);
    }
    anyhow::bail!("no config specified. Use --config <PATH> or set {ENV_SERVE_CONFIG}")
}

fn install_signal_handlers() -> anyhow::Result<()> {
    if SIGNAL_HANDLER_INSTALLED.get().is_some() {
        return Ok(());
    }
    ctrlc::set_handler(|| {
        tracing::info!("shutdown signal received, initiating graceful shutdown");
        SHUTDOWN.store(true, Ordering::Release);
    })
    .map_err(|e| anyhow::anyhow!("failed to install signal handler: {e}"))?;
    let _ = SIGNAL_HANDLER_INSTALLED.set(());
    Ok(())
}

#[cfg(feature = "bus")]
fn drain_control_loop(
    sub: &mut Option<mana_bus::Subscriber<mana_bus::payload::ConfigUpdateMsg>>,
    nms_handle: &Option<Arc<Mutex<Option<NmsParams>>>>,
) {
    let sub = match sub.as_ref() {
        Some(s) => s,
        None => return,
    };
    let handle = match nms_handle.as_ref() {
        Some(h) => h,
        None => return,
    };
    loop {
        match sub.try_receive() {
            Ok(Some(sample)) => {
                let msg: &mana_bus::payload::ConfigUpdateMsg = &sample;
                if !validate_config_update(msg) {
                    tracing::warn!(
                        schema = msg.schema_version,
                        conf = msg.confidence_threshold,
                        iou = msg.iou_threshold,
                        max_det = msg.max_det,
                        "rejected invalid config update"
                    );
                    continue;
                }
                let new_nms = NmsParams {
                    confidence_threshold: msg.confidence_threshold,
                    iou_threshold: msg.iou_threshold,
                    max_det: msg.max_det as usize,
                };
                let _prev = handle.lock().unwrap().replace(new_nms);
                tracing::info!(
                    conf = msg.confidence_threshold,
                    iou = msg.iou_threshold,
                    max_det = msg.max_det,
                    "config updated via control channel"
                );
            }
            Ok(None) => return,
            Err(e) => {
                tracing::warn!(error = %e, "control subscriber drain error");
                return;
            }
        }
    }
}

#[cfg(feature = "bus")]
fn validate_config_update(msg: &mana_bus::payload::ConfigUpdateMsg) -> bool {
    if msg.schema_version != mana_bus::payload::ConfigUpdateMsg::SCHEMA_VERSION {
        return false;
    }
    if msg.confidence_threshold != 0.0
        && (msg.confidence_threshold < 0.0 || msg.confidence_threshold > 1.0)
    {
        return false;
    }
    if msg.iou_threshold != 0.0 && (msg.iou_threshold < 0.0 || msg.iou_threshold > 1.0) {
        return false;
    }
    true
}

fn parse_duration(s: &str) -> anyhow::Result<std::time::Duration> {
    let s = s.trim();
    if let Some(s) = s.strip_suffix('h') {
        let hours: f64 = s.trim().parse().map_err(|_| anyhow::anyhow!("invalid hours: {s}"))?;
        return Ok(std::time::Duration::from_secs_f64(hours * 3600.0));
    }
    if let Some(s) = s.strip_suffix('m') {
        let minutes: f64 = s.trim().parse().map_err(|_| anyhow::anyhow!("invalid minutes: {s}"))?;
        return Ok(std::time::Duration::from_secs_f64(minutes * 60.0));
    }
    if let Some(s) = s.strip_suffix('s') {
        let secs: f64 = s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid seconds: {s}"))?;
        return Ok(std::time::Duration::from_secs_f64(secs));
    }
    let secs: f64 = s.parse().map_err(|_| anyhow::anyhow!("invalid duration: {s}"))?;
    Ok(std::time::Duration::from_secs_f64(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hours() {
        assert_eq!(
            parse_duration("2h").unwrap(),
            std::time::Duration::from_secs(7200)
        );
    }

    #[test]
    fn parse_minutes() {
        assert_eq!(
            parse_duration("30m").unwrap(),
            std::time::Duration::from_secs(1800)
        );
    }

    #[test]
    fn parse_seconds() {
        assert_eq!(
            parse_duration("90s").unwrap(),
            std::time::Duration::from_secs(90)
        );
    }

    #[test]
    fn parse_bare_seconds() {
        assert_eq!(
            parse_duration("60").unwrap(),
            std::time::Duration::from_secs(60)
        );
    }

    #[test]
    fn signal_handler_install_is_idempotent() {
        install_signal_handlers().unwrap();
        install_signal_handlers().unwrap();
    }

    #[cfg(feature = "bus")]
    #[test]
    fn config_update_rejects_bad_schema() {
        let mut msg = mana_bus::payload::ConfigUpdateMsg::new(0.5, 0.5, 10);
        msg.schema_version = 999;
        assert!(!validate_config_update(&msg));
    }

    #[cfg(feature = "bus")]
    #[test]
    fn config_update_rejects_bad_confidence() {
        let msg = mana_bus::payload::ConfigUpdateMsg::new(1.5, 0.5, 10);
        assert!(!validate_config_update(&msg));
    }

    #[cfg(feature = "bus")]
    #[test]
    fn config_update_rejects_bad_iou() {
        let msg = mana_bus::payload::ConfigUpdateMsg::new(0.5, -0.1, 10);
        assert!(!validate_config_update(&msg));
    }

    #[cfg(feature = "bus")]
    #[test]
    fn config_update_accepts_valid() {
        let msg = mana_bus::payload::ConfigUpdateMsg::new(0.7, 0.3, 50);
        assert!(validate_config_update(&msg));
    }

    #[cfg(feature = "bus")]
    #[test]
    fn config_update_accepts_zero_fields() {
        let msg = mana_bus::payload::ConfigUpdateMsg::new(0.0, 0.0, 0);
        assert!(validate_config_update(&msg));
    }
}
