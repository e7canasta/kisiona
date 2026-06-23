//! Configuration for the bridge daemon.
//!
//! Loaded from TOML.  CLI flags override individual fields after parse.

use serde::Deserialize;
use std::path::Path;

use crate::wire::KindCode;

/// Bridge configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Mirror local SHM samples out to Zenoh.
    pub egress: bool,
    /// Mirror remote Zenoh samples in to local SHM.
    pub ingress: bool,
    /// Allowed kinds.  Empty = all defaults (events, detections, poses,
    /// segments, pulse — frames/crops are only included if their feature is on AND
    /// explicitly listed).
    pub kinds: Vec<String>,
    /// Zenoh peer endpoints to listen on, e.g. `"tcp/0.0.0.0:7447"`.
    pub listen: Vec<String>,
    /// Zenoh peer endpoints to actively connect to.
    pub connect: Vec<String>,
    /// Local discovery poll interval in milliseconds.
    pub poll_ms: u64,
    /// Egress SHM read-loop sleep in microseconds — the inner loop polls
    /// iceoryx2's `try_receive` and sleeps this long when the queue is
    /// empty.  Defaults to 5 ms (200 Hz).  Lower it for high-rate kinds
    /// (poses, detections at 30+ fps) where ~50 ms latency is too much.
    pub egress_idle_us: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            egress: true,
            ingress: true,
            kinds: vec![],
            listen: vec![],
            connect: vec![],
            poll_ms: 1000,
            egress_idle_us: 5_000,
        }
    }
}

impl Config {
    /// Default config with everything on and no explicit endpoints — Zenoh
    /// will use its built-in multicast discovery on the LAN.
    pub fn default_local() -> Self {
        Self::default()
    }

    /// Load a config from a TOML file.
    pub fn from_path(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&text)?)
    }

    /// Resolve the active kinds list.  Empty / unspecified means the five
    /// always-on defaults; explicit names map through [`KindCode::from_wire_str`].
    pub fn resolved_kinds(&self) -> Vec<KindCode> {
        if self.kinds.is_empty() {
            return vec![
                KindCode::Events,
                KindCode::Detections,
                KindCode::Poses,
                KindCode::Segments,
                KindCode::Pulse,
            ];
        }
        self.kinds
            .iter()
            .filter_map(|s| KindCode::from_wire_str(s))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_resolves_to_five_safe_kinds() {
        let cfg = Config::default_local();
        let kinds = cfg.resolved_kinds();
        assert_eq!(kinds.len(), 5);
        assert!(kinds.contains(&KindCode::Events));
        assert!(kinds.contains(&KindCode::Detections));
        assert!(kinds.contains(&KindCode::Poses));
        assert!(kinds.contains(&KindCode::Segments));
        assert!(kinds.contains(&KindCode::Pulse));
    }

    #[test]
    fn explicit_kinds_filter_to_known() {
        let cfg = Config {
            kinds: vec!["events".into(), "frames".into(), "bogus".into()],
            ..Config::default()
        };
        let kinds = cfg.resolved_kinds();
        assert_eq!(kinds, vec![KindCode::Events, KindCode::Frames]);
    }

    #[test]
    fn toml_round_trip() {
        let src = r#"
            egress = true
            ingress = false
            kinds = ["events", "detections"]
            listen = ["tcp/0.0.0.0:7447"]
            connect = ["tcp/192.168.1.20:7447"]
            poll_ms = 500
        "#;
        let cfg: Config = toml::from_str(src).unwrap();
        assert!(cfg.egress);
        assert!(!cfg.ingress);
        assert_eq!(cfg.kinds, vec!["events".to_string(), "detections".into()]);
        assert_eq!(cfg.listen, vec!["tcp/0.0.0.0:7447".to_string()]);
        assert_eq!(cfg.connect, vec!["tcp/192.168.1.20:7447".to_string()]);
        assert_eq!(cfg.poll_ms, 500);
    }
}
