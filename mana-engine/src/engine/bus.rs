use super::Pipeline;
use crate::traits::{Frame, InferBackend, Postprocessor};
use mana_core::Results;

#[cfg(any(
    feature = "pulse-bus",
    all(feature = "pulse", not(feature = "pulse-bus")),
    feature = "bus-detections",
    feature = "bus-poses",
    feature = "bus-segments",
    feature = "bus-frames",
    feature = "bus-crops",
    feature = "bus-entities"
))]
use mana_core::ManaError;

#[cfg(any(feature = "bus-poses", feature = "bus-segments"))]
use mana_core::Task;

#[cfg(feature = "bus-entities")]
use mana_bus::payload::profile;

impl<B: InferBackend, P: Postprocessor> Pipeline<B, P> {
    /// Enable the embedded `mana-pulse` observatory and start publishing
    /// snapshots to `mana/pulse/{node_id}` over the bus every
    /// `interval_ms` milliseconds.
    #[cfg(feature = "pulse-bus")]
    pub fn enable_pulse(
        &mut self,
        node_id: impl Into<String>,
        interval_ms: u64,
    ) -> Result<(), ManaError> {
        let cfg = mana_pulse::Config {
            node_id: node_id.into(),
            ..Default::default()
        };
        let _ = mana_pulse::start(cfg);
        let ticker = mana_pulse::SnapshotTicker::start(std::time::Duration::from_millis(
            interval_ms.max(50),
        ))
        .map_err(|e| ManaError::config(format!("pulse ticker: {e}")))?;
        self.bus._pulse_ticker = Some(ticker);
        Ok(())
    }

    /// Initialise the embedded observatory without bus publishing.  Use
    /// when only the HTTP debug endpoint or in-process queries are needed.
    #[cfg(all(feature = "pulse", not(feature = "pulse-bus")))]
    pub fn enable_pulse(
        &mut self,
        node_id: impl Into<String>,
        _interval_ms: u64,
    ) -> Result<(), ManaError> {
        let cfg = mana_pulse::Config {
            node_id: node_id.into(),
            ..Default::default()
        };
        let _ = mana_pulse::start(cfg);
        Ok(())
    }

    /// Publish post-NMS detections for every processed frame.
    ///
    /// Single-source frames use `mana/detections/{node_id}`. Frames carrying
    /// `FrameMeta::source_id` use `mana/detections/{node_id}/{source_id}`.
    /// Best-effort: messages are dropped if the publish queue is full, never
    /// block the pipeline.
    #[cfg(feature = "bus-detections")]
    pub fn enable_bus_detections(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::DetectionPublisher::start(node_id.into(), 8)
            .map_err(|e| ManaError::config(format!("detection publisher: {e}")))?;
        self.bus.detection = Some(pub_);
        Ok(())
    }

    #[cfg(feature = "bus-detections")]
    pub(super) fn emit_detections(
        &self,
        results: &Results,
        frame_index: u32,
        source_id: Option<&str>,
    ) {
        if let Some(pubsh) = self.bus.detection.as_ref() {
            let n_boxes = results.boxes.as_ref().map(|b| b.len()).unwrap_or(0);
            let n_branches = results.branches.len();
            tracing::info!(
                "emit_detections frame={} boxes={} branches={} has_polygons={} has_keypoints={}",
                frame_index, n_boxes, n_branches,
                results.polygons.is_some(), results.keypoints.is_some()
            );
            let msg = crate::bus_bridge::results_to_detection_msg(results, frame_index);
            record_truncation("bus.detections.dropped", msg.dropped);
            pubsh.try_send_for_source(source_id, msg);
        }
    }

    #[cfg(not(feature = "bus-detections"))]
    #[inline]
    pub(super) fn emit_detections(
        &self,
        _results: &Results,
        _frame_index: u32,
        _source_id: Option<&str>,
    ) {
    }

    /// Publish boxes and 17 COCO keypoints to `mana/poses/{node_id}` for
    /// every processed frame, including frames with zero poses.
    #[cfg(feature = "bus-poses")]
    pub fn enable_bus_poses(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let publisher = crate::bus_publisher::PosePublisher::start(node_id.into(), 8)
            .map_err(|error| ManaError::config(format!("pose publisher: {error}")))?;
        self.bus.pose = Some(publisher);
        Ok(())
    }

    #[cfg(feature = "bus-poses")]
    pub(super) fn emit_poses(&self, results: &Results, frame_index: u32) {
        if let Some(publisher) = self.bus.pose.as_ref() {
            let msg = pose_results_for_bus(results).map_or_else(
                || crate::bus_bridge::results_to_pose_msg(results, frame_index),
                |pose| crate::bus_bridge::results_to_pose_msg(pose, frame_index),
            );
            record_truncation("bus.poses.dropped", msg.dropped);
            publisher.try_send(msg);
        }
    }

    #[cfg(not(feature = "bus-poses"))]
    #[inline]
    pub(super) fn emit_poses(&self, _results: &Results, _frame_index: u32) {}

    /// Publish segmentation polygons to `mana/segments/{node_id}` for
    /// every processed frame, including frames with zero segments.
    #[cfg(feature = "bus-segments")]
    pub fn enable_bus_segments(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let publisher = crate::bus_publisher::SegmentPublisher::start(node_id.into(), 8)
            .map_err(|error| ManaError::config(format!("segment publisher: {error}")))?;
        self.bus.segment = Some(publisher);
        Ok(())
    }

    #[cfg(feature = "bus-segments")]
    pub(super) fn emit_segments(&self, results: &Results, frame_index: u32) {
        if let Some(publisher) = self.bus.segment.as_ref() {
            let msg = segment_results_for_bus(results).map_or_else(
                || crate::bus_bridge::results_to_segment_msg(results, frame_index),
                |segment| crate::bus_bridge::results_to_segment_msg(segment, frame_index),
            );
            record_truncation("bus.segments.dropped", msg.dropped);
            publisher.try_send(msg);
        }
    }

    #[cfg(not(feature = "bus-segments"))]
    #[inline]
    pub(super) fn emit_segments(&self, _results: &Results, _frame_index: u32) {}

    /// Publish raw RGB8 frames to `mana/frames/{node_id}`.  Each frame is
    /// roughly 6 MB so this is rate-limited by `every_n` — only frames
    /// whose `meta.index` is divisible by `every_n` are sent.  A value of
    /// `1` means publish every frame; `5` at 30 fps yields 6 fps over the
    /// wire (~37 MB/s) which a single iceoryx2 SHM segment can sustain.
    #[cfg(feature = "bus-frames")]
    pub fn enable_bus_frames(
        &mut self,
        node_id: impl Into<String>,
        every_n: u32,
    ) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::FramePublisher::start(node_id.into(), 2)
            .map_err(|e| ManaError::config(format!("frame publisher: {e}")))?;
        self.bus.frame = Some(pub_);
        self.bus.frames_every_n = every_n.max(1);
        Ok(())
    }

    #[cfg(feature = "bus-frames")]
    pub(super) fn emit_frame(&self, frame: &Frame) {
        let Some(pubsh) = self.bus.frame.as_ref() else {
            return;
        };
        if frame.meta.index % self.bus.frames_every_n != 0 {
            return;
        }
        let job = crate::bus_bridge::frame_to_frame_job(frame);
        pubsh.try_send(job);
    }

    #[cfg(not(feature = "bus-frames"))]
    #[inline]
    pub(super) fn emit_frame(&self, _frame: &Frame) {}

    /// Publish per-detection 224×224 RGB8 crops to `mana/crops/{node_id}`.
    /// Skipped on frames with no detections.  Up to [`MAX_CROPS`] crops
    /// per frame; excess detections are dropped with a warning.
    ///
    /// [`MAX_CROPS`]: mana_bus::payload::MAX_CROPS
    #[cfg(feature = "bus-crops")]
    pub fn enable_bus_crops(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::CropPublisher::start(node_id.into(), 2)
            .map_err(|e| ManaError::config(format!("crop publisher: {e}")))?;
        self.bus.crop = Some(pub_);
        Ok(())
    }

    #[cfg(feature = "bus-crops")]
    pub(super) fn emit_crops(&self, frame: &Frame, results: &Results) {
        let Some(pubsh) = self.bus.crop.as_ref() else {
            return;
        };
        let n = results.boxes.as_ref().map_or(0, |b| b.len());
        if n == 0 {
            return;
        }
        let job = crate::bus_bridge::results_to_crop_batch_job(frame, results);
        record_truncation("bus.crops.dropped", job.dropped);
        pubsh.try_send(job);
    }

    #[cfg(not(feature = "bus-crops"))]
    #[inline]
    pub(super) fn emit_crops(&self, _frame: &Frame, _results: &Results) {}

    /// Publish tracked entities (carrier signal) to `mana/entities/{node_id}`.
    #[cfg(feature = "bus-entities")]
    pub fn enable_bus_entities(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::EntitiesPublisher::start(node_id.into(), 8)
            .map_err(|e| ManaError::config(format!("entities publisher: {e}")))?;
        self.bus.entities = Some(pub_);
        Ok(())
    }

    #[cfg(feature = "bus-entities")]
    pub(super) fn emit_entities(&self, msg: mana_bus::payload::TrackedEntityMsg) {
        if let Some(pubsh) = self.bus.entities.as_ref() {
            let profile = match msg.profile_id {
                profile::STATIC => "STATIC",
                profile::NORMAL => "NORMAL",
                profile::DYNAMIC => "DYNAMIC",
                profile::CHAOTIC => "CHAOTIC",
                profile::UNKNOWN => "UNKNOWN",
                _ => "?",
            };
            tracing::info!(
                "emit_entities frame={} entities={} profile={} dur_ms={:.1}",
                msg.frame_index,
                msg.entities.len(),
                profile,
                msg.duration_ms,
            );
            pubsh.try_send(msg);
        }
    }

    #[cfg(all(feature = "bus", not(feature = "bus-entities")))]
    #[inline]
    pub(super) fn emit_entities(&self, _msg: mana_bus::payload::TrackedEntityMsg) {}
}

/// Contabilise wire-payload truncation reported by [`crate::bus_bridge`]:
/// bump a `bus.{kind}.dropped` pulse counter (when the `pulse` feature is on)
/// and emit a warn.  This turns silent data loss above the fixed wire caps
/// into a first-class, observable signal instead of something a consumer has
/// to infer from `count == MAX`.
#[cfg(any(
    feature = "bus-detections",
    feature = "bus-poses",
    feature = "bus-segments",
    feature = "bus-crops",
    feature = "bus-entities"
))]
fn record_truncation(metric: &'static str, dropped: u32) {
    if dropped == 0 {
        return;
    }
    tracing::warn!(
        metric,
        dropped,
        "bus payload truncated: items dropped to fit fixed wire cap"
    );
    #[cfg(feature = "pulse")]
    mana_pulse::observe::counter(metric).add(u64::from(dropped));
}

#[cfg(feature = "bus-poses")]
pub(super) fn pose_results_for_bus(results: &Results) -> Option<&Results> {
    if results.keypoints.is_some() {
        Some(results)
    } else {
        results
            .branches
            .iter()
            .find(|branch| branch.task == Task::Pose)
            .map(|branch| branch.results.as_ref())
    }
}

#[cfg(feature = "bus-segments")]
pub(super) fn segment_results_for_bus(results: &Results) -> Option<&Results> {
    if results.polygons.is_some() {
        Some(results)
    } else {
        results
            .branches
            .iter()
            .find(|branch| branch.task == Task::Segment)
            .map(|branch| branch.results.as_ref())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "bus-poses")]
    use super::pose_results_for_bus;
    #[cfg(feature = "bus-segments")]
    use super::segment_results_for_bus;
    #[cfg(any(feature = "bus-poses", feature = "bus-segments"))]
    use mana_core::{BranchResults, Results, Task};
    #[cfg(any(feature = "bus-poses", feature = "bus-segments"))]
    use std::sync::Arc;

    #[cfg(feature = "bus-poses")]
    #[test]
    fn pose_bus_uses_pose_branch_when_primary_has_no_keypoints() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        let mut pose = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        pose.keypoints = Some(mana_core::results::Keypoints::new(
            ndarray::Array2::zeros((1, 17 * 3)),
            shape,
            17,
        ));
        primary.branches.push(BranchResults {
            id: "pose".into(),
            task: Task::Pose,
            model_name: "yolo26s-pose".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(pose),
        });

        let selected = pose_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, primary.branches[0].results.as_ref()));
    }

    #[cfg(feature = "bus-poses")]
    #[test]
    fn pose_bus_prefers_primary_pose_results() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        primary.keypoints = Some(mana_core::results::Keypoints::new(
            ndarray::Array2::zeros((1, 17 * 3)),
            shape,
            17,
        ));
        primary.branches.push(BranchResults {
            id: "pose".into(),
            task: Task::Pose,
            model_name: "yolo26s-pose".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(Results::new(
                shape,
                "test.jpg".into(),
                Arc::from(vec!["person".into()]),
            )),
        });

        let selected = pose_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, &primary));
    }

    #[cfg(feature = "bus-segments")]
    #[test]
    fn segment_bus_uses_segment_branch_when_primary_has_no_polygons() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        let mut segment = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        segment.polygons = Some(mana_core::results::Polygons::new(Vec::new(), shape));
        primary.branches.push(BranchResults {
            id: "segment".into(),
            task: Task::Segment,
            model_name: "yolo26s-seg".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(segment),
        });

        let selected = segment_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, primary.branches[0].results.as_ref()));
    }

    #[cfg(feature = "bus-segments")]
    #[test]
    fn segment_bus_prefers_primary_segment_results() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        primary.polygons = Some(mana_core::results::Polygons::new(Vec::new(), shape));
        primary.branches.push(BranchResults {
            id: "segment".into(),
            task: Task::Segment,
            model_name: "yolo26s-seg".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(Results::new(
                shape,
                "test.jpg".into(),
                Arc::from(vec!["person".into()]),
            )),
        });

        let selected = segment_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, &primary));
    }
}
