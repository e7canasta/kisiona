//! Minimal pub/sub echo loops for each payload kind.
//!
//! ```sh
//! cargo run -p mana-bus --example echo                          # default: events pub
//! cargo run -p mana-bus --example echo -- sub                   # events sub
//! cargo run -p mana-bus --example echo -- \
//!     events-pub-level fatal cam_north "boom"                   # one-shot event
//! cargo run -p mana-bus --example echo --features frames -- \
//!     frames-sub cam_north                                      # raw frames
//! cargo run -p mana-bus --example echo --features crops -- \
//!     crops-sub cam_north                                       # ROI crops
//! ```

use mana_bus::payload::{CriticalEventMsg, EventLevel};
use mana_bus::{Node, Topic};
use std::time::Duration;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init()
        .ok();

    let mode = std::env::args().nth(1).unwrap_or_else(|| "pub".to_string());

    match mode.as_str() {
        "pub" => {
            let node_id = std::env::args()
                .nth(2)
                .unwrap_or_else(|| "echo".to_string());
            events_pub(&node_id)
        }
        "sub" => {
            let node_id = std::env::args()
                .nth(2)
                .unwrap_or_else(|| "echo".to_string());
            events_sub(&node_id)
        }
        "events-pub-level" => {
            // events-pub-level <level> <node_id> [message]
            let level_str = std::env::args()
                .nth(2)
                .unwrap_or_else(|| "info".to_string());
            let node_id = std::env::args()
                .nth(3)
                .unwrap_or_else(|| "echo".to_string());
            let message = std::env::args()
                .nth(4)
                .unwrap_or_else(|| "test".to_string());
            events_pub_level(&level_str, &node_id, &message)
        }
        #[cfg(feature = "frames")]
        "frames-sub" => {
            let node_id = std::env::args()
                .nth(2)
                .unwrap_or_else(|| "echo".to_string());
            frames_sub(&node_id)
        }
        #[cfg(feature = "crops")]
        "crops-sub" => {
            let node_id = std::env::args()
                .nth(2)
                .unwrap_or_else(|| "echo".to_string());
            crops_sub(&node_id)
        }
        other => anyhow::bail!(
            "usage: echo (pub|sub|events-pub-level|frames-sub|crops-sub) [...]; got {other:?}"
        ),
    }
}

fn events_pub_level(level_str: &str, node_id: &str, message: &str) -> anyhow::Result<()> {
    let level = match level_str.to_ascii_lowercase().as_str() {
        "info" => EventLevel::Info,
        "warn" | "warning" => EventLevel::Warn,
        "error" => EventLevel::Error,
        "fatal" => EventLevel::Fatal,
        other => anyhow::bail!("unknown level {other:?} (use info|warn|error|fatal)"),
    };
    let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
    let node = Node::current()?;
    let publisher = node.publisher(&topic)?;
    let msg = CriticalEventMsg::new(level, "echo", message);
    publisher.send(msg)?;
    eprintln!(
        "published {:?} event on mana/events/{} — message={:?}",
        level, node_id, message
    );
    // Give iceoryx2 a moment to deliver before the process exits and
    // its publisher goes away.
    std::thread::sleep(Duration::from_millis(500));
    Ok(())
}

fn events_pub(node_id: &str) -> anyhow::Result<()> {
    let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
    let node = Node::current()?;
    let publisher = node.publisher(&topic)?;
    for i in 0u64.. {
        let msg = CriticalEventMsg::info("echo", &format!("tick {i}"));
        publisher.send(msg)?;
        eprintln!("pub tick={i}");
        std::thread::sleep(Duration::from_secs(1));
    }
    Ok(())
}

fn events_sub(node_id: &str) -> anyhow::Result<()> {
    let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
    let node = Node::current()?;
    let subscriber = node.subscriber(&topic)?;
    loop {
        while let Some(sample) = subscriber.try_receive()? {
            eprintln!(
                "sub level={} source={:?} msg={:?}",
                sample.level,
                sample.source_str(),
                sample.message_str()
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(feature = "frames")]
fn frames_sub(node_id: &str) -> anyhow::Result<()> {
    use mana_bus::payload::FrameMsg;
    let topic: Topic<FrameMsg> = Topic::frames(node_id);
    let node = Node::current()?;
    let subscriber = node.subscriber(&topic)?;
    let mut received = 0u64;
    loop {
        while let Some(sample) = subscriber.try_receive()? {
            received += 1;
            eprintln!(
                "frame #{received} idx={} ts={} {}×{} stride={} bytes_used={} fmt={}",
                sample.frame_index,
                sample.timestamp_ns,
                sample.w,
                sample.h,
                sample.stride,
                sample.bytes_used,
                sample.pixel_format,
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(feature = "crops")]
fn crops_sub(node_id: &str) -> anyhow::Result<()> {
    use mana_bus::payload::CropBatchMsg;
    let topic: Topic<CropBatchMsg> = Topic::crops(node_id);
    let node = Node::current()?;
    let subscriber = node.subscriber(&topic)?;
    let mut received = 0u64;
    loop {
        while let Some(sample) = subscriber.try_receive()? {
            received += 1;
            eprintln!(
                "crops #{received} idx={} ts={} frame={}×{} count={} crop={}×{}",
                sample.frame_index,
                sample.timestamp_ns,
                sample.frame_w,
                sample.frame_h,
                sample.count,
                sample.crop_w,
                sample.crop_h,
            );
            for (i, meta) in sample.metas().iter().enumerate() {
                eprintln!(
                    "  [{i}] det={} cls={} conf={:.3} bbox={:?}",
                    meta.det_index, meta.class_id, meta.confidence, meta.src_bbox
                );
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}
