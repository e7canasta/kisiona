//! Inference-backend implementations.
//!
//! OpenVINO is always compiled-in. Each backend registers itself in the
//! global registry via `register_all()`.

use crate::registry;
use crate::traits::{InferBackend, InferOutput};
use mana_core::{Device, ManaError, ModelMetadata};
use mana_models::{ManaSession, ModelRegistry};
use std::path::Path;

mod onnx;

// ── Session backend — wraps a ManaSession into an InferBackend ──

/// Adapter that wraps a [`ManaSession`] and implements [`InferBackend`].
pub struct SessionBackend {
    session: ManaSession,
    cached: Vec<(Vec<f32>, Vec<usize>)>,
    padded_input: Option<Vec<f32>>,
}

impl SessionBackend {
    /// Create a new backend from an already-loaded session.
    pub fn new(session: ManaSession) -> Self {
        Self {
            session,
            cached: Vec::new(),
            padded_input: None,
        }
    }
}

impl InferBackend for SessionBackend {
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError> {
        self.infer_with_batch(input_tensor, 1)
    }

    fn infer_batch(
        &mut self,
        input_tensor: &[f32],
        batch_size: usize,
    ) -> Result<InferOutput, ManaError> {
        if batch_size <= 1 {
            return self.infer_with_batch(input_tensor, 1);
        }

        // Try true batched inference first
        if self.session.batch_flexible {
            match self.infer_with_batch(input_tensor, batch_size) {
                Ok(output) => return Ok(output),
                Err(e) => {
                    tracing::warn!(
                        %e,
                        batch_size,
                        "dynamic batch inference failed — disabling for this session"
                    );
                    self.session.reset_request();
                    self.session.batch_flexible = false;
                }
            }
        }

        // Sequential fallback: N single-frame calls, results concatenated
        let per_frame = input_tensor.len() / batch_size;
        let mut all_tensors: Vec<Vec<f32>> = Vec::new();
        let mut all_shapes: Vec<Vec<usize>> = Vec::new();

        for i in 0..batch_size {
            let frame_data = &input_tensor[i * per_frame..(i + 1) * per_frame];
            let single = self.infer_with_batch(frame_data, 1)?;
            if i == 0 {
                all_tensors = single.tensors;
                all_shapes = single.shapes;
            } else {
                for (ti, tensor) in single.tensors.into_iter().enumerate() {
                    all_tensors[ti].extend_from_slice(&tensor);
                }
                for (si, _shape) in single.shapes.into_iter().enumerate() {
                    if !all_shapes[si].is_empty() {
                        all_shapes[si][0] = i + 1;
                    }
                }
            }
        }

        tracing::debug!(
            batch_size,
            "sequential fallback completed {} frames",
            batch_size
        );

        Ok(InferOutput {
            tensors: all_tensors,
            shapes: all_shapes,
        })
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.session.metadata
    }

    fn compiled_batch(&self) -> usize {
        self.session.compiled_batch
    }
}

impl SessionBackend {
    fn infer_with_batch(
        &mut self,
        input_tensor: &[f32],
        batch_size: usize,
    ) -> Result<InferOutput, ManaError> {
        let compiled_batch = self.session.compiled_batch.max(1);
        let actual_batch = if batch_size == compiled_batch
            || compiled_batch <= 1
        {
            // Exact match or single-frame model — no padding needed
            batch_size
        } else {
            // Pad to compiled batch size with zero frames
            let per_frame = input_tensor.len() / batch_size;
            let total = per_frame * compiled_batch;
            let mut padded = vec![0.0f32; total];
            padded[..input_tensor.len()].copy_from_slice(input_tensor);
            // Store the padded data — we'll use it instead of input_tensor
            self.padded_input = Some(padded);
            compiled_batch
        };

        let tensor = self.session.create_input_tensor(
            if batch_size == actual_batch {
                input_tensor
            } else {
                self.padded_input.as_deref().unwrap()
            },
            actual_batch,
        )?;

        let all = self.session.infer_all(&tensor)?;

        let num_outputs = all.len();

        for (i, out) in all.iter().enumerate() {
            let data = self.session.get_output_data_f32(out)?;

            let shape = out
                .get_shape()
                .map_err(|e| ManaError::Inference(e.to_string()))?;
            let dims: Vec<usize> = shape.get_dimensions().iter().map(|&d| d as usize).collect();

            if i < self.cached.len() {
                self.cached[i] = (data, dims);
            } else {
                self.cached.push((data, dims));
            }
        }

        let (tensors, shapes): (Vec<_>, Vec<_>) = (0..num_outputs)
            .map(|i| std::mem::take(&mut self.cached[i]))
            .unzip();

        // Trim padded frames if the actual batch exceeded the requested size
        if actual_batch > batch_size {
            let mut trimmed_tensors = Vec::with_capacity(tensors.len());
            let mut trimmed_shapes = Vec::with_capacity(shapes.len());
            for (data, shape) in tensors.into_iter().zip(shapes) {
                let per_frame_elements: usize = shape[1..].iter().product();
                let keep = per_frame_elements * batch_size;
                let mut new_data = data;
                new_data.truncate(keep);
                let mut new_shape = shape;
                new_shape[0] = batch_size;
                trimmed_tensors.push(new_data);
                trimmed_shapes.push(new_shape);
            }
            Ok(InferOutput {
                tensors: trimmed_tensors,
                shapes: trimmed_shapes,
            })
        } else {
            Ok(InferOutput { tensors, shapes })
        }
    }
}

// ── OpenVINO factory ──

fn register_openvino() {
    registry::backends().register("openvino", |config| {
        let models_dir = crate::registry::require_str(config, "dir", "inference.dir / model.dir")?;
        let model_name =
            crate::registry::require_str(config, "name", "inference.name / model.name")?;
        let precision = config
            .get("precision")
            .and_then(|v| v.as_str())
            .unwrap_or("fp16");
        let device_str = config
            .get("device")
            .and_then(|v| v.as_str())
            .unwrap_or("cpu");

        let models_dir = Path::new(models_dir);
        if !models_dir.exists() {
            return Err(ManaError::config(format!(
                "models dir not found: {}",
                models_dir.display()
            )));
        }

        let registry = ModelRegistry::discover(models_dir)
            .map_err(|e| ManaError::config(format!("model registry: {e}")))?;

        // Reject unknown precision instead of silently treating it as fp16.
        let key = match precision.to_lowercase().as_str() {
            "fp16" => model_name.to_string(),
            "fp32" => format!("{model_name}@fp32"),
            other => {
                return Err(ManaError::config(format!(
                    "precision must be 'fp16' or 'fp32', got '{other}'"
                )))
            }
        };

        let entry = registry
            .get(&key)
            .ok_or_else(|| ManaError::config(format!("model '{key}' not found in registry")))?;

        // `FromStr` rejects unknown devices; `Device::parse` silently fell
        // back to CPU, so a typo like `device = "gpuu"` ran on the wrong device.
        let device = device_str.parse::<Device>().map_err(ManaError::config)?;

        let _batch_size = config
            .get("batch")
            .and_then(|b| b.get("max_size"))
            .and_then(|v| v.as_integer())
            .map(|n| n.max(1) as usize)
            .unwrap_or(0);

        // Pass batch_size=0 to keep the model's natural shape.
        // The compiled_batch field is read from the model after loading.
        let session = ManaSession::load(
            &entry.xml_path,
            &entry.bin_path,
            device,
            entry.metadata.clone(),
            0,  // keep natural shape — padding handles the mismatch later
        )
        .map_err(|e| ManaError::config(format!("session: {e}")))?;

        Ok(Box::new(SessionBackend::new(session)) as Box<dyn InferBackend>)
    });
}

/// Register all compiled-in inference backends.
pub fn register_all() {
    register_openvino();
    #[cfg(feature = "backend-onnx")]
    onnx::register();
}
