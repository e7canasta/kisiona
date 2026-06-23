//! OpenVINO inference session.
//!
//! Wraps the lifecycle of an OpenVINO `Core`, `CompiledModel`, and cached
//! `InferRequest` for single-threaded synchronous inference.

use mana_core::config::Device;
use mana_core::metadata::ModelMetadata;
use mana_core::ManaError;
use openvino::{Core, DeviceType, ElementType, InferRequest, PartialShape, Shape, Tensor};
use std::path::Path;
use tracing::debug;

/// A compiled OpenVINO model ready for inference.
///
/// Manages the full lifecycle: loads an IR model from disk, compiles it
/// for a target device, and caches an [`InferRequest`] for repeated use.
///
/// The session is single-threaded by design — OpenVINO requests are
/// `Send` but not `Sync`. Multi-stream parallelism should be managed
/// at a higher level with multiple sessions.
///
/// # Example
///
/// ```no_run
/// use mana_models::ManaSession;
/// use mana_core::Device;
///
/// let mut session = ManaSession::load(
///     "model.xml".as_ref(),
///     "model.bin".as_ref(),
///     Device::Cpu,
///     mana_core::ModelMetadata::new(mana_core::Task::Detect, mana_core::Dims::new(640, 640)),
/// )?;
///
/// let input = vec![0.0f32; 3 * 640 * 640];
/// let tensor = session.create_input_tensor(&input, 1)?;
/// let output = session.infer(&tensor)?;
/// # Ok::<(), mana_core::ManaError>(())
/// ```
pub struct ManaSession {
    /// OpenVINO core — kept alive for the session lifetime.
    #[allow(dead_code)]
    core: Core,
    /// Compiled model for the target device.
    compiled: openvino::CompiledModel,
    /// Cached inference request — created lazily on first [`infer`](Self::infer) call.
    infer_request: Option<InferRequest>,
    /// Name of the model's input tensor, if named.
    input_name: Option<String>,
    /// Name of the model's output tensor, if named.
    output_name: Option<String>,
    /// Expected input dimensions `(height, width)`.
    pub imgsz: mana_core::Dims,
    /// Device this model was compiled for.
    pub device: Device,
    /// Model metadata (task, class names, etc.).
    pub metadata: ModelMetadata,
    /// Whether the compiled model supports batch > 1 (set during reshape).
    pub batch_flexible: bool,
    /// Batch size the model was compiled for (0 or 1 = single-frame).
    pub compiled_batch: usize,
}

impl ManaSession {
    /// Load an OpenVINO IR model from disk and compile it for `device`.
    ///
    /// Probes input/output tensor names. If names are unavailable
    /// (common in YOLO exports), falls back to index-based access.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::ModelLoad`] if the IR files can't be read,
    /// the model can't be compiled, or tensor introspection fails.
    pub fn load(
        xml_path: &Path,
        bin_path: &Path,
        device: Device,
        metadata: ModelMetadata,
        batch_size: usize,
    ) -> Result<Self, ManaError> {
        let mut core = Core::new().map_err(|e| ManaError::ModelLoad(e.to_string()))?;

        let mut model = core
            .read_model_from_file(&xml_path.to_string_lossy(), &bin_path.to_string_lossy())
            .map_err(|e| ManaError::ModelLoad(format!("failed to read model: {e}")))?;

        let input_name = model
            .get_input_by_index(0)
            .map_err(|e| ManaError::ModelLoad(e.to_string()))?
            .get_name()
            .ok();

        let output_name = model
            .get_output_by_index(0)
            .map_err(|e| ManaError::ModelLoad(e.to_string()))?
            .get_name()
            .ok();

        debug!(?input_name, ?output_name, batch_size, "model loaded");

        // Reshape to the requested batch size before compiling.
        // GPU devices need a concrete (non-dynamic) shape.
        let effective_batch = batch_size.max(1);
        let batch_flexible = if effective_batch > 1
            && metadata.imgsz.h > 0
            && metadata.imgsz.w > 0
        {
            let ps = PartialShape::new_static(
                4,
                &[
                    effective_batch as i64,
                    3,
                    metadata.imgsz.h as i64,
                    metadata.imgsz.w as i64,
                ],
            );
            match ps.and_then(|p| model.reshape_single_input(&p)) {
                Ok(()) => {
                    debug!(batch = effective_batch, "model reshaped");
                    true
                }
                Err(e) => {
                    debug!(batch = effective_batch, error = %e, "reshape failed");
                    false
                }
            }
        } else {
            false
        };

        let ov_device = match &device {
            Device::Cpu => DeviceType::CPU,
            Device::Gpu | Device::GpuId(_) => DeviceType::GPU,
            Device::Npu => DeviceType::NPU,
            Device::Hetero(s) | Device::Multi(s) => {
                DeviceType::Other(std::borrow::Cow::Owned(s.clone()))
            }
            Device::Auto => DeviceType::Other(std::borrow::Cow::Borrowed("AUTO")),
        };

        let compiled = core
            .compile_model(&model, ov_device)
            .map_err(|e| ManaError::ModelLoad(format!("failed to compile model: {e}")))?;

        // Read the compiled model's actual input batch dimension
        let compiled_batch = compiled
            .get_input_by_index(0)
            .ok()
            .and_then(|node| node.get_partial_shape().ok())
            .and_then(|ps| {
                let dims = ps.get_dimensions();
                if dims.is_empty() { None } else { Some(dims[0].get_min() as usize) }
            })
            .unwrap_or(1)
            .max(1);

        Ok(Self {
            core,
            compiled,
            infer_request: None,
            input_name,
            output_name,
            imgsz: metadata.imgsz,
            device,
            metadata,
            batch_flexible,
            compiled_batch,
        })
    }

    /// The model's input tensor name, or `None` if unnamed.
    #[must_use]
    pub fn input_name(&self) -> Option<&str> {
        self.input_name.as_deref()
    }

    /// The model's output tensor name, or `None` if unnamed.
    #[must_use]
    pub fn output_name(&self) -> Option<&str> {
        self.output_name.as_deref()
    }

    /// Discard the cached [`InferRequest`] so the next inference call
    /// creates a fresh one.  Useful after a failed batch attempt to
    /// ensure the request is not in a partial state.
    pub fn reset_request(&mut self) {
        self.infer_request = None;
    }

    /// Run synchronous inference on a pre-allocated input tensor.
    ///
    /// Returns the first output tensor only. For multi-output models
    /// (e.g. segmentation with proto masks), use [`infer_all`](Self::infer_all).
    ///
    /// The underlying [`InferRequest`] is created lazily on first call
    /// and reused for subsequent calls — this is the documented OpenVINO
    /// fast path for video/stream pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::Inference`] on tensor setting, inference
    /// execution, or output retrieval failure.
    pub fn infer(&mut self, tensor: &Tensor) -> Result<Tensor, ManaError> {
        let mut tensors = self.infer_all(tensor)?;
        if tensors.is_empty() {
            return Err(ManaError::Inference("no output tensors".into()));
        }
        Ok(tensors.remove(0))
    }

    /// Run inference and return all output tensors.
    ///
    /// Iterates output indices 0..N until `get_output_tensor_by_index`
    /// fails. The first tensor (index 0) is the detection head; for
    /// segmentation models, index 1 contains the mask protos.
    ///
    /// The [`InferRequest`] is created lazily on first call and reused.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::Inference`] on tensor setting, inference
    /// execution, or output retrieval failure.
    pub fn infer_all(&mut self, tensor: &Tensor) -> Result<Vec<Tensor>, ManaError> {
        let req = match &mut self.infer_request {
            Some(req) => req,
            None => {
                self.infer_request = Some(
                    self.compiled
                        .create_infer_request()
                        .map_err(|e| ManaError::Inference(e.to_string()))?,
                );
                self.infer_request
                    .as_mut()
                    .expect("infer_request just set to Some")
            }
        };

        if let Some(ref name) = self.input_name {
            req.set_tensor(name, tensor)
        } else {
            req.set_input_tensor_by_index(0, tensor)
        }
        .map_err(|e| ManaError::Inference(e.to_string()))?;

        req.infer()
            .map_err(|e| ManaError::Inference(e.to_string()))?;

        let mut tensors = Vec::new();
        for i in 0..10 {
            match req.get_output_tensor_by_index(i) {
                Ok(t) => tensors.push(t),
                Err(_) => break,
            }
        }
        Ok(tensors)
    }

    /// Allocate an input tensor and fill it with F32 pixel data.
    ///
    /// Input tensors are always created as F32, regardless of model
    /// weight precision. OpenVINO handles precision conversion
    /// internally between the API boundary and the actual compute.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::Inference`] if tensor allocation fails.
    pub fn create_input_tensor(&self, data: &[f32], batch_size: usize) -> Result<Tensor, ManaError> {
        let h = self.imgsz.h;
        let w = self.imgsz.w;
        let shape = Shape::new(&[batch_size as i64, 3, h as i64, w as i64])
            .map_err(|e| ManaError::Inference(e.to_string()))?;
        let mut tensor = Tensor::new(ElementType::F32, &shape)
            .map_err(|e| ManaError::Inference(e.to_string()))?;
        tensor
            .get_data_mut::<f32>()
            .map_err(|e| ManaError::Inference(e.to_string()))?
            .copy_from_slice(data);
        Ok(tensor)
    }

    /// Extract output tensor data as `Vec<f32>`.
    ///
    /// Handles both F32 and F16 output element types. F16 outputs
    /// are converted to F32 on read.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::Inference`] on element type query,
    /// casting, or data access failure.
    pub fn get_output_data_f32(&self, tensor: &Tensor) -> Result<Vec<f32>, ManaError> {
        let elem_type = tensor
            .get_element_type()
            .map_err(|e| ManaError::Inference(e.to_string()))?;

        match elem_type {
            openvino::ElementType::F32 => Ok(tensor
                .get_data::<f32>()
                .map_err(|e| ManaError::Inference(e.to_string()))?
                .to_vec()),
            openvino::ElementType::F16 => {
                let raw = tensor
                    .get_data::<half::f16>()
                    .map_err(|e| ManaError::Inference(e.to_string()))?;
                Ok(raw.iter().map(|&h| h.to_f32()).collect())
            }
            other => Err(ManaError::Inference(format!(
                "unsupported output element type: {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::ModelRegistry;
    use tracing::info;

    #[test]
    fn test_registry_discovers_models() {
        let _ = tracing_subscriber::fmt().try_init();

        let models_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");

        if !models_dir.exists() {
            eprintln!("skipping: models dir not found");
            return;
        }

        let registry = ModelRegistry::discover(&models_dir).expect("should discover models");
        let list = registry.list();
        assert!(!list.is_empty(), "should find at least one model");

        info!("Found {} model variants:", list.len());
        for entry in &list {
            info!(
                "  {} ({}) task={:?} imgsz={:?} classes={}",
                entry.name,
                entry.precision,
                entry.metadata.task,
                entry.metadata.imgsz,
                entry.metadata.names.len()
            );
        }

        let yolo26x_seg = registry.get("yolo26x-seg@fp16");
        assert!(yolo26x_seg.is_some(), "should find yolo26x-seg@fp16");
        assert_eq!(yolo26x_seg.unwrap().metadata.task, mana_core::Task::Segment);
    }

    #[test]
    fn test_load_model_session() {
        let _ = tracing_subscriber::fmt().try_init();

        let models_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");

        if !models_dir.exists() {
            return;
        }

        let registry = ModelRegistry::discover(&models_dir).unwrap();
        let entry = registry
            .get("yolo11s-pose@fp16")
            .expect("yolo11s-pose@fp16 not found");

        let session = ManaSession::load(
            &entry.xml_path,
            &entry.bin_path,
            Device::Cpu,
            entry.metadata.clone(),
            0,
        )
        .expect("should load model");

        info!(
            "Loaded: input={:?} output={:?} imgsz={:?}",
            session.input_name, session.output_name, session.imgsz
        );
    }

    #[test]
    fn test_model_inference() {
        let _ = tracing_subscriber::fmt().try_init();

        let models_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");

        if !models_dir.exists() {
            return;
        }

        let registry = ModelRegistry::discover(&models_dir).unwrap();
        let entry = registry.get("yolo11s-pose@fp16").expect("model not found");

        let mut session = ManaSession::load(
            &entry.xml_path,
            &entry.bin_path,
            Device::Cpu,
            entry.metadata.clone(),
            0,
        )
        .unwrap();

        let (h, w) = (session.imgsz.h, session.imgsz.w);
        let n = 3 * h as usize * w as usize;
        let input_data = vec![0.0f32; n];

        let tensor = session.create_input_tensor(&input_data, 1).unwrap();
        let output = session.infer(&tensor).unwrap();
        let output_size = output.get_size().unwrap();

        info!("output elements={}", output_size);
        assert!(output_size > 0);
    }
}
