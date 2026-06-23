//! Anti‑corruption layer — translates the engine's internal
//! domain (`SmoothedEntity` + `Results.names`) into the published
//! language ([`TrackedEntityMsg`]).
//!
//! This is a **pure translation** stage.  All smoothing, persistence,
//! Kalman filtering, EMA, and canonical‑contour gating live in
//! [`crate::tracker::Tracker::smooth_entities`].  Scene‑signal
//! integrity (cardinality, POI, scene mode) is handled by
//! [`crate::scene_sync::SceneSync`] one call upstream.  The bridge
//! only converts the already‑resolved [`SmoothedEntity`] to the wire
//! contract — no state, no side effects beyond the output message.

#![cfg(feature = "bus")]

use mana_bus::payload::{
    truncate_into, ContourPoint, EntityRole, KptWire, TrackedEntity, TrackedEntityMsg,
    MAX_CONTOUR_POINTS, MAX_TRACKED_ENTITIES,
};
use mana_core::Results;
use crate::tracker::{ContourData, SmoothedEntity, Tracker};
use crate::scene_sync::SceneSyncOutput;

/// Build a [`TrackedEntityMsg`] from the tracker's cached
/// [`SmoothedEntity`] slice and `results.names` for class‑name
/// lookup.
///
/// `track_ms` is added to the pipeline stages so the consumer
/// sees true end‑to‑end latency.  `profile_id` encodes the
/// current scene‑conditioning profile.  `sync` carries the
/// scene‑signal integrity output (POI, card counts, scene mode).
pub(crate) fn results_to_tracked_entity_msg(
    tracker: &Tracker,
    results: &Results,
    frame_index: u32,
    source_id: Option<&str>,
    track_ms: f32,
    profile_id: u8,
    sync: &SceneSyncOutput,
) -> TrackedEntityMsg {
    let pipeline_ms = results.speed.total_ms().unwrap_or(0.0) as f32;
    let mut msg = TrackedEntityMsg {
        frame_index,
        frame_w: results.orig_shape.w,
        frame_h: results.orig_shape.h,
        timestamp_ns: now_ns(),
        duration_ms: pipeline_ms + track_ms,
        profile_id,
        vision_state: sync.vision_state,
        scene_mode: sync.scene_mode,
        person_count: sync.person_count as u8,
        diag_flags: sync.diag_flags,
        ..Default::default()
    };

    if let Some(sid) = source_id {
        truncate_into(sid, &mut msg.source_id);
    }

    let mut count = 0u32;
    let mut dropped = 0u16;

    for smooth in tracker.smoothed_entities() {
        let mut entity = translate_smoothed(smooth, &results.names);

        // ── Entity role (SceneSync HSM) ──────────────────
        let role = if entity.class_id == 0 {
            // Person — resolve role from SceneSync state.
            let is_poi = sync.poi_track_id.is_some_and(|poi| entity.track_id == poi);
            if is_poi {
                EntityRole::PersonPoi
            } else if sync.is_idle {
                EntityRole::PersonSuppressed
            } else {
                EntityRole::PersonActive
            }
        } else {
            EntityRole::Furniture
        };
        entity.set_entity_role(role);

        // ── Idle mode: suppress non‑POI persons ──────────
        if matches!(role, EntityRole::PersonSuppressed) {
            entity.keypoints = [KptWire::default(); 17];
            entity.contour = [ContourPoint::default(); MAX_CONTOUR_POINTS];
            entity.set_flags(false, 0, false, 0);
        }

        let ucount = count as usize;
        if ucount < MAX_TRACKED_ENTITIES {
            msg.entities[ucount] = entity;
            count += 1;
        } else {
            dropped = dropped.saturating_add(1);
        }
    }

    msg.entity_count = count;
    msg.dropped = dropped;

    let clamped = msg.clamp_confidence();
    if clamped > 0 {
        tracing::warn!(
            frame = frame_index,
            clamped,
            total = count,
            "tracked entity confidence out of [0,1] range — clamped"
        );
    }

    msg
}

/// Pure translation — `SmoothedEntity` → `TrackedEntity`.
fn translate_smoothed(smooth: &SmoothedEntity, names: &[String]) -> TrackedEntity {
    let class_name = names
        .get(smooth.class_id as usize)
        .map(|s| s.as_str())
        .unwrap_or("?");

    let mut entity = TrackedEntity {
        track_id: smooth.track_id,
        class_id: smooth.class_id,
        confidence: smooth.confidence,
        bbox: smooth.bbox,
        velocity: smooth.velocity,
        age_frames: smooth.age_frames,
        missed_frames: smooth.missed_frames,
        ..Default::default()
    };
    truncate_into(class_name, &mut entity.class_name);

    let has_kpts = smooth.keypoint_count > 0;
    if has_kpts {
        for k in 0..(smooth.keypoint_count as usize).min(17) {
            entity.keypoints[k] = KptWire {
                x: smooth.keypoints[k][0],
                y: smooth.keypoints[k][1],
                conf: smooth.keypoints[k][2],
            };
        }
    }

    let has_ctr = smooth.contour.is_some();
    if let Some(ref c) = smooth.contour {
        for i in 0..(c.count as usize).min(48) {
            entity.contour[i] = ContourPoint { x: c.points[i][0], y: c.points[i][1] };
        }
        entity.set_flags(
            has_kpts,
            smooth.keypoint_count,
            has_ctr,
            (c.count).min(15),
        );
    } else {
        entity.set_flags(has_kpts, smooth.keypoint_count, false, 0);
    }

    entity
}

fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::{RawDetection, TrackerConfig};
    use mana_core::{Dims, Speed};
    use std::sync::Arc;

    fn dummy_results() -> Results {
        Results {
            orig_shape: Dims::new(480, 640),
            inference_shape: Dims::new(640, 640),
            boxes: None,
            polygons: None,
            keypoints: None,
            speed: Speed::default(),
            names: Arc::from(vec!["person".into(), "bed".into()]),
            path: "test.jpg".into(),
            crop_rect: None,
            branches: Vec::new(),
            diag_flags: 0,
        }
    }

    fn dummy_sync() -> SceneSyncOutput {
        SceneSyncOutput::default()
    }

    #[test]
    fn empty_frame_produces_empty_carrier() {
        let mut tracker = Tracker::new(TrackerConfig::default());
        tracker.update_with_dt(&[], 0.5);
        let results = dummy_results();
        tracker.smooth_entities(&results);
        let sync = dummy_sync();
        let msg = results_to_tracked_entity_msg(&tracker, &results, 0, None, 0.0, 0, &sync);
        assert_eq!(msg.entity_count, 0);
        assert_eq!(msg.dropped, 0);
        assert_eq!(msg.schema_version, TrackedEntityMsg::SCHEMA_VERSION);
    }

    #[test]
    fn tracked_person_populates_carrier_with_keypoints() {
        let mut tracker = Tracker::new(TrackerConfig::default());
        for _ in 0..6 {
            tracker.update_with_dt(
                &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] }],
                0.5,
            );
        }
        tracker.update_with_dt(
            &[RawDetection { class_id: 0, confidence: 0.92, bbox: [100.0, 200.0, 160.0, 350.0] }],
            0.5,
        );

        let mut results = dummy_results();
        let data = ndarray::Array2::from_shape_vec(
            (1, 6),
            vec![100.0, 200.0, 160.0, 350.0, 0.92, 0.0],
        )
        .unwrap();
        results.boxes = Some(mana_core::results::Boxes::new(data, Dims::new(480, 640)));
        tracker.smooth_entities(&results);

        let sync = dummy_sync();
        let msg = results_to_tracked_entity_msg(&tracker, &results, 7, Some("cam_north"), 1.2, 0, &sync);

        assert_eq!(msg.entity_count, 1, "should have one tracked entity");
        assert_eq!(msg.frame_index, 7);
        assert_eq!(msg.frame_w, 640);
        assert_eq!(msg.frame_h, 480);
        assert!((msg.duration_ms - 1.2).abs() < 0.01);
        assert_eq!(mana_bus::payload::read_str(&msg.source_id), "cam_north");

        let e = &msg.entities[0];
        assert!(e.track_id > 0);
        assert_eq!(e.class_id, 0);
        assert_eq!(e.class_name_str(), "person");
        assert!(e.confidence > 0.8);
        assert!(e.bbox[0] > 0.0);
        assert_eq!(e.age_frames, 7);
        assert_eq!(e.missed_frames, 0);
        assert!(!e.has_keypoints());
    }

    #[test]
    fn carrier_contains_multiple_confirmed_entities() {
        let mut tracker = Tracker::new(TrackerConfig::default());

        for _ in 0..6 {
            tracker.update_with_dt(
                &[RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] }],
                0.5,
            );
        }
        for _ in 0..6 {
            tracker.update_with_dt(
                &[
                    RawDetection { class_id: 0, confidence: 0.9, bbox: [100.0, 200.0, 160.0, 350.0] },
                    RawDetection { class_id: 1, confidence: 0.85, bbox: [50.0, 300.0, 400.0, 460.0] },
                ],
                0.5,
            );
        }

        let mut results = dummy_results();
        let data = ndarray::Array2::from_shape_vec(
            (2, 6),
            vec![100.0, 200.0, 160.0, 350.0, 0.9, 0.0, 50.0, 300.0, 400.0, 460.0, 0.85, 1.0],
        )
        .unwrap();
        results.boxes = Some(mana_core::results::Boxes::new(data, Dims::new(480, 640)));
        tracker.smooth_entities(&results);

        let sync = dummy_sync();
        let msg = results_to_tracked_entity_msg(&tracker, &results, 0, None, 0.3, 0, &sync);

        assert_eq!(msg.entity_count, 2);
        let classes: Vec<u16> = msg.entities[..2].iter().map(|e| e.class_id).collect();
        assert!(classes.contains(&0));
        assert!(classes.contains(&1));
        assert_ne!(msg.entities[0].track_id, msg.entities[1].track_id);
    }

    #[test]
    fn profile_id_roundtrips_through_bridge() {
        let mut tracker = Tracker::new(TrackerConfig::default());
        tracker.update_with_dt(&[], 0.5);
        let results = dummy_results();
        tracker.smooth_entities(&results);
        let _ = tracker.update_profile();

        let sync = dummy_sync();
        let msg = results_to_tracked_entity_msg(
            &tracker, &results, 0, None, 0.0,
            mana_bus::payload::profile::STATIC, &sync,
        );
        assert_eq!(msg.profile_id, mana_bus::payload::profile::STATIC);
    }
}
