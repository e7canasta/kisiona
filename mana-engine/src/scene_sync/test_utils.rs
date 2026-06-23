//! Shared test helpers for the `scene_sync` module tree.
//! DRY'd from `bed_area.rs`, `poi_lock.rs`, and `mod.rs` test sections
//! per Linus's "don't repeat yourself" and Fowler's "three strikes, refactor".

use crate::tracker::SmoothedEntity;
use super::config::SceneSyncConfig;

pub(super) fn make_entity(class_id: u16, track_id: u64, bbox: [f32; 4]) -> SmoothedEntity {
    SmoothedEntity {
        track_id,
        class_id,
        bbox,
        velocity: [0.0; 2],
        age_frames: 100,
        missed_frames: 0,
        confidence: 0.9,
        keypoints: [[0.0; 3]; 17],
        keypoint_count: 0,
        contour: None,
    }
}

pub(super) fn test_config() -> SceneSyncConfig {
    SceneSyncConfig::default()
}
