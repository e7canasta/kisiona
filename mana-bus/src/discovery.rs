//! Service discovery — enumerate `mana/<kind>/<node_id>` services.
//!
//! Multi-source detections use `mana/detections/<node_id>/<source_id>`; the
//! discovered [`ServiceInfo::node_id`] is the full suffix (`node/source`) so
//! existing consumers can reconstruct the topic with `Topic::detections`.
//!
//! iceoryx2 0.5 exposes a `Service::list` API on the runtime config.  We
//! walk the published services and filter by the `mana/` prefix so the
//! caller can subscribe to any node that appears (or disappears) at
//! runtime without static configuration — the SCADA pattern.

use crate::error::ManaBusError;
use iceoryx2::prelude::*;
use iceoryx2::service::Service as ServiceTrait;

/// One discovered service entry.
#[derive(Debug, Clone)]
pub struct ServiceInfo {
    /// Full service name, e.g. `mana/pulse/cam_north`.
    pub name: String,
    /// Path segment after `mana/` (e.g. `pulse`, `events`, `detections`).
    pub kind: String,
    /// Topic suffix after the kind.
    ///
    /// For `mana/detections/node/cam_north`, this is `node/cam_north`.
    pub node_id: String,
}

/// List every active iceoryx2 service whose name starts with `mana/`.
///
/// `kind_filter` is an optional whitelist of kinds (e.g. `&["pulse",
/// "detections"]`).  Pass `&[]` to return everything under `mana/`.
pub fn list_mana_services(kind_filter: &[&str]) -> Result<Vec<ServiceInfo>, ManaBusError> {
    let cfg = iceoryx2::config::Config::global_config();
    let mut out = Vec::new();

    ipc::Service::list(cfg, |details| {
        let name = details.static_details.name().as_str();
        if let Some(info) = service_info_from_name(name, kind_filter) {
            out.push(info);
        }
        CallbackProgression::Continue
    })
    .map_err(|e| ManaBusError::Receive(format!("service list: {e}")))?;

    Ok(out)
}

fn service_info_from_name(name: &str, kind_filter: &[&str]) -> Option<ServiceInfo> {
    let parts: Vec<&str> = name.split('/').collect();
    if !(parts.len() == 3 || parts.len() == 4) || parts[0] != "mana" {
        return None;
    }
    if parts.iter().any(|part| part.is_empty()) {
        return None;
    }

    let kind = parts[1];
    if !kind_filter.is_empty() && !kind_filter.contains(&kind) {
        return None;
    }

    Some(ServiceInfo {
        name: name.to_string(),
        kind: kind.to_string(),
        node_id: parts[2..].join("/"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_three_segment_service() {
        let info = service_info_from_name("mana/pulse/node", &[]).unwrap();
        assert_eq!(info.name, "mana/pulse/node");
        assert_eq!(info.kind, "pulse");
        assert_eq!(info.node_id, "node");
    }

    #[test]
    fn parses_four_segment_service() {
        let info =
            service_info_from_name("mana/detections/node/cam_north", &["detections"]).unwrap();
        assert_eq!(info.name, "mana/detections/node/cam_north");
        assert_eq!(info.kind, "detections");
        assert_eq!(info.node_id, "node/cam_north");
    }

    #[test]
    fn rejects_non_matching_kind_and_deeper_topics() {
        assert!(service_info_from_name("mana/detections/node/cam_north", &["pulse"]).is_none());
        assert!(service_info_from_name("mana/detections/node/cam/north", &[]).is_none());
    }
}
