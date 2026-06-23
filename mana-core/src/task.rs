//! YOLO model task types.
//!
//! Each variant corresponds to a different computer vision problem
//! that YOLO models solve. The task determines what output the model
//! produces and which post-processing path runs.

use serde::{Deserialize, Serialize};

/// YOLO model task classification.
///
/// Determines model output semantics and post-processing pipeline.
///
/// # Parsing
///
/// ```
/// use std::str::FromStr;
/// use mana_core::Task;
///
/// assert_eq!(Task::from_str("detect").unwrap(), Task::Detect);
/// assert_eq!(Task::from_str("segmentation").unwrap(), Task::Segment);
/// assert_eq!(Task::from_str("keypoints").unwrap(), Task::Pose);
/// assert!("xbox".parse::<Task>().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    /// Object detection.
    /// Predicts bounding boxes and class labels for objects in an image.
    #[default]
    Detect,
    /// Instance segmentation.
    /// Predicts bounding boxes, class labels, and contour polygons for objects.
    Segment,
    /// Pose estimation.
    /// Predicts bounding boxes and skeletal keypoints (e.g. COCO 17-point).
    Pose,
}

impl Task {
    /// String representation used in metadata and serialization.
    ///
    /// ```
    /// assert_eq!(mana_core::Task::Segment.as_str(), "segment");
    /// ```
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Pose => "pose",
        }
    }

    /// Returns `true` if the task produces bounding boxes (all tasks currently do).
    pub const fn has_boxes(&self) -> bool {
        matches!(self, Self::Detect | Self::Segment | Self::Pose)
    }

    /// Returns `true` for segmentation tasks that produce per-instance masks/polygons.
    pub const fn has_masks(&self) -> bool {
        matches!(self, Self::Segment)
    }

    /// Returns `true` for pose tasks that produce skeletal keypoints.
    pub const fn has_keypoints(&self) -> bool {
        matches!(self, Self::Pose)
    }
}

impl std::fmt::Display for Task {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Task {
    type Err = String;

    /// Parse from lowercase canonical names or common aliases.
    ///
    /// Accepted inputs:
    /// - `detect`, `detection`
    /// - `segment`, `segmentation`
    /// - `pose`, `keypoint`, `keypoints`
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "detect" | "detection" => Ok(Self::Detect),
            "segment" | "segmentation" => Ok(Self::Segment),
            "pose" | "keypoint" | "keypoints" => Ok(Self::Pose),
            _ => Err(format!("invalid task '{s}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_display() {
        assert_eq!(Task::Detect.to_string(), "detect");
        assert_eq!(Task::Segment.to_string(), "segment");
        assert_eq!(Task::Pose.to_string(), "pose");
    }

    #[test]
    fn test_task_from_str() {
        assert_eq!("detect".parse::<Task>().unwrap(), Task::Detect);
        assert_eq!("detection".parse::<Task>().unwrap(), Task::Detect);
        assert_eq!("segment".parse::<Task>().unwrap(), Task::Segment);
        assert_eq!("segmentation".parse::<Task>().unwrap(), Task::Segment);
        assert_eq!("pose".parse::<Task>().unwrap(), Task::Pose);
        assert_eq!("keypoints".parse::<Task>().unwrap(), Task::Pose);
        assert!("xbox".parse::<Task>().is_err());
    }

    #[test]
    fn test_task_capabilities() {
        assert!(Task::Detect.has_boxes());
        assert!(!Task::Detect.has_masks());
        assert!(!Task::Detect.has_keypoints());
        assert!(Task::Segment.has_boxes());
        assert!(Task::Segment.has_masks());
        assert!(!Task::Segment.has_keypoints());
        assert!(Task::Pose.has_boxes());
        assert!(!Task::Pose.has_masks());
        assert!(Task::Pose.has_keypoints());
    }

    #[test]
    fn test_task_serde_roundtrip() {
        let json = serde_json::to_string(&Task::Segment).unwrap();
        assert_eq!(json, r#""segment""#);
        let back: Task = serde_json::from_str(&json).unwrap();
        assert_eq!(back, Task::Segment);
    }
}
