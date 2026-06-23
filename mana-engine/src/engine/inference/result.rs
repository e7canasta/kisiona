use mana_core::{Dims, Task};
use mana_postprocess::{PostprocessInputBuilder, ProtoTensorOwned, OutputTensors, PostprocessInput};
use std::sync::Arc;

pub(in crate::engine) struct InferFrameResult {
    pub(in crate::engine) transform: mana_preprocess::Transform,
    pub(in crate::engine) inference_shape: Dims,
    pub(in crate::engine) pre_ms: f64,
    pub(in crate::engine) inf_ms: f64,
    pub(in crate::engine) crop_rect: Option<mana_core::CropRect>,
    pub(in crate::engine) branches: Vec<BranchInferFrameResult>,
    pub(in crate::engine) source_id: Option<String>,
    pub(in crate::engine) tensors: Vec<Vec<f32>>,
    pub(in crate::engine) shapes: Vec<Vec<usize>>,
}

pub(in crate::engine) struct BranchInferFrameResult {
    pub(in crate::engine) id: String,
    pub(in crate::engine) metadata: mana_core::ModelMetadata,
    pub(in crate::engine) names: Arc<[String]>,
    pub(in crate::engine) nms: mana_core::NmsParams,
    pub(in crate::engine) device: String,
    pub(in crate::engine) precision: String,
    pub(in crate::engine) tensors: Vec<Vec<f32>>,
    pub(in crate::engine) shapes: Vec<Vec<usize>>,
    pub(in crate::engine) inf_ms: f64,
}

impl InferFrameResult {
    /// Extract the inference output tensors into an [`OutputTensors`] variant.
    ///
    /// For YOLO models: `tensors[0]` = feature map, `tensors[1]` = protos.
    /// For DETR models (`format: detr`): `tensors[0]` = dets, `tensors[1]` = labels,
    /// `tensors[2]` (seg) = mask logits.
    pub(in crate::engine) fn take_outputs(&mut self, is_detr: bool, end2end: bool, task: Task) -> OutputTensors {
        if is_detr {
            let dets_data = self
                .tensors
                .get_mut(0)
                .map(std::mem::take)
                .unwrap_or_default();
            let dets_shape = self
                .shapes
                .get_mut(0)
                .map(std::mem::take)
                .unwrap_or_default();
            let labels = self
                .tensors
                .get_mut(1)
                .map(std::mem::take)
                .unwrap_or_default();
            let labels_shape = self
                .shapes
                .get_mut(1)
                .map(std::mem::take)
                .unwrap_or_default();
            let mut mask_logits_data = None;
            let mut mask_logits_shape = None;
            let mut keypoints_data = None;
            let mut keypoints_shape = None;
            match task {
                Task::Segment => {
                    mask_logits_data = self.tensors.get_mut(2).map(std::mem::take);
                    mask_logits_shape = self.shapes.get_mut(2).map(std::mem::take);
                }
                Task::Pose => {
                    keypoints_data = self.tensors.get_mut(2).map(std::mem::take);
                    keypoints_shape = self.shapes.get_mut(2).map(std::mem::take);
                }
                _ => {}
            }
            OutputTensors::Detr {
                labels,
                labels_shape,
                dets_data,
                dets_shape,
                mask_logits_data,
                mask_logits_shape,
                keypoints_data,
                keypoints_shape,
            }
        } else if end2end {
            let output = self
                .tensors
                .get_mut(0)
                .map(std::mem::take)
                .unwrap_or_default();
            let output_shape = self
                .shapes
                .get_mut(0)
                .map(std::mem::take)
                .unwrap_or_default();
            let proto = self
                .tensors
                .get_mut(1)
                .map(std::mem::take)
                .zip(self.shapes.get_mut(1).map(std::mem::take))
                .and_then(|(data, shape)| ProtoTensorOwned::new(data, &shape));
            OutputTensors::YoloEnd2End {
                output,
                output_shape,
                proto,
            }
        } else {
            let feature_map = self
                .tensors
                .get_mut(0)
                .map(std::mem::take)
                .unwrap_or_default();
            let feature_shape = self
                .shapes
                .get_mut(0)
                .map(std::mem::take)
                .unwrap_or_default();
            let proto = self
                .tensors
                .get_mut(1)
                .map(std::mem::take)
                .zip(self.shapes.get_mut(1).map(std::mem::take))
                .and_then(|(data, shape)| ProtoTensorOwned::new(data, &shape));
            OutputTensors::Yolo {
                feature_map,
                feature_shape,
                proto,
            }
        }
    }

    /// Build a [`PostprocessInput`] from this frame result and pipeline state.
    pub(in crate::engine) fn build_input(
        &mut self,
        metadata: &mana_core::ModelMetadata,
        path: String,
        builder: &PostprocessInputBuilder,
        nms: mana_core::NmsParams,
    ) -> PostprocessInput {
        let is_detr = metadata.format.as_deref() == Some("detr");
        let end2end = metadata.end2end;
        let task = metadata.task;
        tracing::debug!(
            "build_input: is_detr={} end2end={} task={:?} shapes={:?}",
            is_detr, end2end, task, self.shapes
        );
        let tensors = self.take_outputs(is_detr, end2end, task);
        builder.build(
            tensors,
            task,
            end2end,
            metadata.kpt_shape,
            metadata.nm,
            self.transform,
            self.inference_shape,
            path,
            nms,
        )
    }
}

impl BranchInferFrameResult {
    pub(in crate::engine) fn into_postprocess_job(
        mut self,
        transform: mana_preprocess::Transform,
        inference_shape: Dims,
        path: &str,
        pre_ms: f64,
    ) -> super::super::exec::BranchPostprocessJob {
        let output = self
            .tensors
            .get_mut(0)
            .map(std::mem::take)
            .unwrap_or_default();
        let output_shape = self
            .shapes
            .get_mut(0)
            .map(std::mem::take)
            .unwrap_or_default();
        let proto = self
            .tensors
            .get_mut(1)
            .map(std::mem::take)
            .zip(self.shapes.get_mut(1).map(std::mem::take))
            .and_then(|(data, shape)| ProtoTensorOwned::new(data, &shape));
        let task = self.metadata.task;
        let model_name = self.metadata.model_name.clone();
        let tensors = if self.metadata.end2end {
            OutputTensors::YoloEnd2End {
                output,
                output_shape,
                proto,
            }
        } else {
            OutputTensors::Yolo {
                feature_map: output,
                feature_shape: output_shape,
                proto,
            }
        };
        let post_input = PostprocessInputBuilder::default()
            .names(self.names.clone())
            .filter_isolated_fragments(true)
            .build(
                tensors,
                task,
                self.metadata.end2end,
                self.metadata.kpt_shape,
                self.metadata.nm,
                transform,
                inference_shape,
                path.to_owned(),
                self.nms,
            );
        super::super::exec::BranchPostprocessJob {
            id: self.id,
            task,
            model_name,
            device: self.device,
            precision: self.precision,
            input: post_input,
            pre_ms,
            inf_ms: self.inf_ms,
        }
    }
}
