//! Minimal HTTP debug server.  `GET /state` returns the current
//! snapshot as JSON.
//!
//! Backed by `tiny_http` so the dep footprint stays tiny (~150 KB).
//! Not designed for high throughput — call sites should hit it from
//! `curl` or a dashboard, not from automated metric collectors.

use crate::observatory::current;
#[cfg(feature = "bus")]
use crate::snapshot::take_snapshot;
use serde::Serialize;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;
use tracing::warn;

/// Background HTTP server.  Drop joins the thread.
pub struct DebugServer {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl DebugServer {
    /// Bind on `addr` and serve until dropped.
    pub fn start(addr: SocketAddr) -> std::io::Result<Self> {
        let server = tiny_http::Server::http(addr)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::AddrInUse, e.to_string()))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let handle = std::thread::Builder::new()
            .name("mana-pulse-http".into())
            .spawn(move || loop {
                if stop_t.load(Ordering::Relaxed) {
                    break;
                }
                match server.recv_timeout(Duration::from_millis(200)) {
                    Ok(Some(req)) => handle_req(req),
                    Ok(None) => continue,
                    Err(e) => {
                        warn!(error = %e, "pulse http recv error");
                        break;
                    }
                }
            })?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }
}

impl Drop for DebugServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_req(req: tiny_http::Request) {
    let path = req.url().to_string();
    let (status, body, content_type) = match path.as_str() {
        "/health" => (200u32, "ok".to_string(), "text/plain"),
        "/state" => {
            let view = build_view();
            (
                200,
                serde_json::to_string_pretty(&view).unwrap_or_default(),
                "application/json",
            )
        }
        _ => (404, "not found\n".to_string(), "text/plain"),
    };
    let header = tiny_http::Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes())
        .expect("static header");
    let resp = tiny_http::Response::from_string(body)
        .with_status_code(status)
        .with_header(header);
    if let Err(e) = req.respond(resp) {
        warn!(error = %e, "pulse http respond");
    }
}

#[derive(Serialize)]
struct StateView {
    node_id: String,
    uptime_ms: u64,
    histograms: Vec<HistView>,
    counters: Vec<CounterView>,
    events: Vec<EventView>,
}

#[derive(Serialize)]
struct HistView {
    name: String,
    count: u64,
    mean: f32,
    min: f32,
    max: f32,
    p50: f32,
    p95: f32,
    p99: f32,
}

#[derive(Serialize)]
struct CounterView {
    name: String,
    total: u64,
    rate_per_sec: f32,
}

#[derive(Serialize)]
struct EventView {
    timestamp_ns: u64,
    level: u8,
    source: String,
    message: String,
}

fn build_view() -> StateView {
    let obs = current();
    let histograms = obs
        .histograms
        .read()
        .iter()
        .filter_map(|h| {
            h.stats().map(|s| HistView {
                name: h.name().to_string(),
                count: s.count,
                mean: s.mean,
                min: s.min,
                max: s.max,
                p50: s.p50,
                p95: s.p95,
                p99: s.p99,
            })
        })
        .collect();
    let counters = obs
        .counters
        .read()
        .iter()
        .map(|c| {
            let s = c.tick_rate();
            CounterView {
                name: c.name().to_string(),
                total: s.total,
                rate_per_sec: s.rate_per_sec,
            }
        })
        .collect();
    // Don't drain events here — drain is destructive and would steal
    // them from the snapshot ticker.  Instead we just clone via
    // snapshot of the assembled bus payload when feature is on.
    #[cfg(feature = "bus")]
    let events: Vec<EventView> = {
        let snap = take_snapshot(&obs);
        snap.events()
            .iter()
            .map(|e| EventView {
                timestamp_ns: e.timestamp_ns,
                level: e.level,
                source: e.source_str().to_string(),
                message: e.message_str().to_string(),
            })
            .collect()
    };
    #[cfg(not(feature = "bus"))]
    let events: Vec<EventView> = Vec::new();

    StateView {
        node_id: obs.node_id().to_string(),
        uptime_ms: obs.uptime_ms(),
        histograms,
        counters,
        events,
    }
}
