//! Model registry — filesystem-based discovery of OpenVINO IR models.
//!
//! Scans a directory tree for `.xml`/`.bin` pairs with optional
//! `metadata.yaml` and builds an index queryable by name or
//! `name@precision`.

use mana_core::metadata::ModelMetadata;
use mana_core::task::Task;
use mana_core::ManaError;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tracing::debug;

/// A discovered model variant.
///
/// Each entry represents one model at one precision (FP16 or FP32).
/// Multiple entries can share the same `name` when different precisions
/// are available.
#[derive(Debug, Clone)]
pub struct ModelEntry {
    /// Model name (e.g. `"yolo11x-seg"`).
    pub name: String,
    /// Path to the OpenVINO IR XML graph descriptor.
    pub xml_path: PathBuf,
    /// Path to the OpenVINO IR binary weights file.
    pub bin_path: PathBuf,
    /// Precision string (`"fp16"` or `"fp32"`).
    pub precision: String,
    /// Parsed model metadata.
    pub metadata: ModelMetadata,
}

/// Registry of discovered OpenVINO IR models.
///
/// Built by [`discover`](ModelRegistry::discover) from a directory tree.
/// Models are indexed by `name@precision` with the bare `name` key
/// defaulting to FP16 when available.
///
/// # Directory layout
///
/// ```text
/// models/public/
///   yolo11s-pose/
///     FP16/
///       yolo11s-pose.xml
///       yolo11s-pose.bin
///       metadata.yaml
///     FP32/
///       yolo11s-pose.xml
///       yolo11s-pose.bin
///       metadata.yaml
/// ```
///
/// # Query examples
///
/// ```
/// # use mana_models::ModelRegistry;
/// # use std::path::Path;
/// # fn example() -> Result<(), mana_core::ManaError> {
/// # let dir = Path::new("nonexistent");
/// # if !dir.exists() { return Ok(()); }
/// # let registry = ModelRegistry::discover(dir)?;
/// // Prefer FP16, fall back to FP32
/// let entry = registry.get("yolo11s-pose");
///
/// // Explicit precision
/// let entry = registry.get("yolo26x-seg@fp32");
/// # Ok(())
/// # }
/// ```
pub struct ModelRegistry {
    entries: HashMap<String, ModelEntry>,
}

impl ModelRegistry {
    /// Discover all models under `models_dir`.
    ///
    /// Recursively scans for `{name}/*/*.xml` + `{name}/*/*.bin` pairs.
    /// Parses `metadata.yaml` when present. Returns an error if no
    /// models are found.
    ///
    /// # Errors
    ///
    /// Returns [`ManaError::Config`] if the directory doesn't exist or
    /// contains no valid model files.
    pub fn discover(models_dir: &Path) -> Result<Self, ManaError> {
        let mut entries = HashMap::new();

        if !models_dir.exists() {
            return Err(ManaError::Config(format!(
                "models directory not found: {}",
                models_dir.display()
            )));
        }

        for variant_dir in std::fs::read_dir(models_dir)
            .map_err(|e| ManaError::Config(format!("cannot read models dir: {e}")))?
        {
            let variant_dir = variant_dir.map_err(ManaError::from)?;
            if !variant_dir.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }

            let model_name = variant_dir.file_name().to_string_lossy().to_string();
            debug!("scanning model: {model_name}");

            Self::scan_precisions(&model_name, &variant_dir.path(), &mut entries);
        }

        if entries.is_empty() {
            return Err(ManaError::Config(
                "no models found in registry directory".into(),
            ));
        }

        Ok(Self { entries })
    }

    fn scan_precisions(
        model_name: &str,
        variant_path: &Path,
        entries: &mut HashMap<String, ModelEntry>,
    ) {
        let Ok(prec_dirs) = std::fs::read_dir(variant_path) else {
            return;
        };

        for prec_dir in prec_dirs {
            let Ok(prec_dir) = prec_dir else {
                continue;
            };
            if !prec_dir.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }

            let precision = prec_dir.file_name().to_string_lossy().to_string();
            let prec_path = prec_dir.path();

            let xml_path = prec_path.join(format!("{model_name}.xml"));
            let bin_path = prec_path.join(format!("{model_name}.bin"));
            let yaml_path = prec_path.join("metadata.yaml");

            if !xml_path.exists() || !bin_path.exists() {
                continue;
            }

            let metadata = if yaml_path.exists() {
                match std::fs::read_to_string(&yaml_path) {
                    Ok(yaml) => {
                        let mut m = ModelMetadata::from_yaml(&yaml).unwrap_or_else(|_| {
                            default_metadata(model_name, &precision)
                        });
                        m.model_name = model_name.to_string();

                        let pp_path = prec_path.join("postprocess.yaml");
                        if pp_path.exists() {
                            if let Ok(pp_yaml) = std::fs::read_to_string(&pp_path) {
                                m.postprocess_defaults =
                                    serde_yaml::from_str(&pp_yaml).ok();
                            }
                        }

                        m
                    }
                    Err(_) => continue,
                }
            } else {
                default_metadata(model_name, &precision)
            };

            let entry = ModelEntry {
                name: model_name.to_string(),
                xml_path,
                bin_path,
                precision: precision.to_lowercase(),
                metadata,
            };

            let key = match precision.to_lowercase().as_str() {
                "fp16" => format!("{model_name}@fp16"),
                "fp32" => format!("{model_name}@fp32"),
                other => format!("{model_name}@{other}"),
            };

            debug!("  found {key}");
            entries.insert(key, entry.clone());

            if precision.to_lowercase() == "fp16" {
                entries
                    .entry(model_name.to_string())
                    .or_insert_with(|| entry);
            }
        }

        let name_key = model_name.to_string();
        if !entries.contains_key(&name_key) {
            let first = entries.values().next().cloned();
            if let Some(entry) = first {
                entries.insert(name_key, entry);
            }
        }
    }

    /// Look up a model by name or `name@precision`.
    ///
    /// Returns `None` if the key is not in the registry.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&ModelEntry> {
        self.entries.get(key)
    }

    /// List all unique model variants (deduplicated by XML path).
    #[must_use]
    pub fn list(&self) -> Vec<&ModelEntry> {
        let mut seen = std::collections::HashSet::new();
        self.entries
            .values()
            .filter(|e| seen.insert(&e.xml_path))
            .collect()
    }
}

fn default_metadata(model_name: &str, precision: &str) -> ModelMetadata {
    ModelMetadata {
        task: Task::Detect,
        imgsz: mana_core::Dims::new(640, 640),
        stride: 32,
        names: vec!["object".to_string()],
        half: precision.to_lowercase().contains("fp16"),
        end2end: false,
        kpt_shape: None,
        nm: 32,
        format: None,
        model_name: model_name.to_string(),
        postprocess_defaults: None,
    }
}
