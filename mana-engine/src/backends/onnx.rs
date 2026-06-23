//! ONNX Runtime backend via the `ort` 2.x crate.
//!
//! Cross-vendor inference: one backend, many execution providers
//! (CPU, CUDA, CoreML, OpenVINO, DirectML, TensorRT, ROCm).
//!
//! Selection is via the `device` field in `[inference]`:
//!
//! ```toml
//! [inference]
//! backend = "onnx"
//! device  = "cuda"        # or "cuda:1", "cpu", "coreml", "openvino", ...
//!
//! [model]
//! # Either an explicit file:
//! path = "path/to/yolo11s.onnx"
//! # Or registry-style discovery:
//! # dir  = "../models/public"
//! # name = "yolo11s"
//! ```
//!
//! Whichever non-CPU EP is requested is registered with CPU as fallback —
//! if the runtime build lacks the requested EP it surfaces as a clear
//! [`ManaError::ModelLoad`] at session-commit time.

#![cfg(feature = "backend-onnx")]

use crate::registry;
use crate::traits::{InferBackend, InferOutput};
use mana_core::{Dims, ManaError, ModelMetadata, Task};
use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

/// ONNX Runtime inference backend.
///
/// Owns a compiled [`Session`] and its input/output binding metadata.
/// Single-threaded by design — multi-stream parallelism is the caller's
/// responsibility, mirroring [`SessionBackend`](super::SessionBackend).
pub struct OrtBackend {
    session: Session,
    metadata: ModelMetadata,
    input_name: String,
    num_outputs: usize,
}

impl OrtBackend {
    /// Load an ONNX model from disk and compile it with the requested
    /// execution provider chain.
    pub fn load(
        model_path: &Path,
        device: &str,
        metadata: ModelMetadata,
    ) -> Result<Self, ManaError> {
        let providers = resolve_providers(device)?;

        let session = Session::builder()
            .map_err(|e| ManaError::ModelLoad(format!("ort builder: {e}")))?
            .with_execution_providers(providers)
            .map_err(|e| ManaError::ModelLoad(format!("ort eps: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| ManaError::ModelLoad(format!("ort load {}: {e}", model_path.display())))?;

        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| ManaError::ModelLoad("ort: model has no inputs".into()))?
            .name()
            .to_string();

        let num_outputs = session.outputs().len();
        let output_names: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
        debug!(
            input = %input_name,
            outputs = ?output_names,
            "ort session ready"
        );

        Ok(Self {
            session,
            metadata,
            input_name,
            num_outputs,
        })
    }
}

impl InferBackend for OrtBackend {
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError> {
        self.infer_batch(input_tensor, 1)
    }

    fn infer_batch(
        &mut self,
        input_tensor: &[f32],
        batch_size: usize,
    ) -> Result<InferOutput, ManaError> {
        let h = self.metadata.imgsz.h as usize;
        let w = self.metadata.imgsz.w as usize;

        let view = ndarray::ArrayView4::from_shape((batch_size, 3, h, w), input_tensor)
            .map_err(|e| ManaError::Inference(format!("ort input shape: {e}")))?;

        let tensor = TensorRef::from_array_view(view)
            .map_err(|e| ManaError::Inference(format!("ort tensor ref: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| ManaError::Inference(format!("ort run: {e}")))?;

        let mut tensors = Vec::with_capacity(self.num_outputs);
        let mut shapes = Vec::with_capacity(self.num_outputs);

        for i in 0..self.num_outputs {
            let (shape, data) = outputs[i]
                .try_extract_tensor::<f32>()
                .map_err(|e| ManaError::Inference(format!("ort extract output {i}: {e}")))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            tensors.push(data.to_vec());
            shapes.push(dims);
        }

        Ok(InferOutput { tensors, shapes })
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

/// Map a `device` string to an EP chain (requested EP + CPU fallback).
fn resolve_providers(device: &str) -> Result<Vec<ExecutionProviderDispatch>, ManaError> {
    use ort::ep::{CoreML, DirectML, OpenVINO, ROCm, TensorRT, CPU, CUDA};

    let dev = device.to_lowercase();
    let dev = dev.trim();

    let primary: ExecutionProviderDispatch = match dev {
        "cpu" => return Ok(vec![CPU::default().build()]),
        "cuda" => CUDA::default().build(),
        s if s.starts_with("cuda:") => {
            let id: i32 = s[5..]
                .parse()
                .map_err(|_| ManaError::config(format!("invalid cuda device id in '{s}'")))?;
            CUDA::default().with_device_id(id).build()
        }
        "coreml" => CoreML::default().build(),
        "openvino" => OpenVINO::default().build(),
        "directml" => DirectML::default().build(),
        "tensorrt" => TensorRT::default().build(),
        "rocm" => ROCm::default().build(),
        other => {
            return Err(ManaError::config(format!(
                "onnx backend: unknown device '{other}'. \
                 known: cpu, cuda, cuda:N, coreml, openvino, directml, tensorrt, rocm",
            )))
        }
    };

    Ok(vec![primary, CPU::default().build()])
}

/// Resolve the model path from TOML: explicit `path` wins, otherwise
/// look for `{dir}/{name}/{name}.onnx` then `{dir}/{name}.onnx`.
fn resolve_model_path(
    path: Option<&str>,
    dir: Option<&str>,
    name: Option<&str>,
) -> Result<PathBuf, ManaError> {
    if let Some(p) = path {
        let pb = PathBuf::from(p);
        if !pb.exists() {
            return Err(ManaError::config(format!(
                "onnx model not found: {}",
                pb.display()
            )));
        }
        return Ok(pb);
    }

    let (dir, name) = match (dir, name) {
        (Some(d), Some(n)) => (d, n),
        _ => {
            return Err(ManaError::config(
                "onnx backend: provide `path = \"...onnx\"` or `dir` + `name`",
            ))
        }
    };

    let candidates = [
        PathBuf::from(dir).join(name).join(format!("{name}.onnx")),
        PathBuf::from(dir).join(format!("{name}.onnx")),
    ];
    candidates
        .iter()
        .find(|p| p.exists())
        .cloned()
        .ok_or_else(|| ManaError::config(format!("onnx model '{name}.onnx' not found under {dir}")))
}

/// Load `metadata.yaml` sibling of the .onnx file, or fall back to a
/// minimal detection default. Matches the discovery rules used by the
/// OpenVINO registry.
fn load_metadata(model_path: &Path, name: Option<&str>) -> Result<ModelMetadata, ManaError> {
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let model_name = name.unwrap_or(stem).to_string();

    let yaml = model_path.with_file_name("metadata.yaml");
    if yaml.exists() {
        let txt = std::fs::read_to_string(&yaml)
            .map_err(|e| ManaError::config(format!("read {}: {e}", yaml.display())))?;
        let mut m = ModelMetadata::from_yaml(&txt)
            .map_err(|e| ManaError::config(format!("parse {}: {e}", yaml.display())))?;
        m.model_name = model_name;
        Ok(m)
    } else {
        Ok(ModelMetadata {
            task: Task::Detect,
            imgsz: Dims::new(640, 640),
            stride: 32,
            names: vec!["object".to_string()],
            half: false,
            end2end: false,
            kpt_shape: None,
            nm: 32,
            format: None,
            postprocess_defaults: None,
            model_name,
        })
    }
}

pub(crate) fn register() {
    registry::backends().register("onnx", |config| {
        let path = config.get("path").and_then(|v| v.as_str());
        let dir = config.get("dir").and_then(|v| v.as_str());
        let name = config.get("name").and_then(|v| v.as_str());
        let device = config
            .get("device")
            .and_then(|v| v.as_str())
            .unwrap_or("cpu");

        let model_path = resolve_model_path(path, dir, name)?;
        let metadata = load_metadata(&model_path, name)?;

        info!(
            model = %model_path.display(),
            device = %device,
            task = ?metadata.task,
            "loading onnx model"
        );

        let backend = OrtBackend::load(&model_path, device, metadata)?;
        Ok(Box::new(backend) as Box<dyn InferBackend>)
    });
}
