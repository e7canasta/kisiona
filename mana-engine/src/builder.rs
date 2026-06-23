//! Pipeline builder — single TOML parse, pure registry dispatch.

use crate::config::PipelineConfig;
use crate::engine::strategy::Strategy;
use crate::engine::Pipeline;
use crate::sources::{MultiSource, SourceFactory};
use crate::traits::{Annotator, FrameSource};
use mana_core::{ManaError, NmsParams};
use std::collections::HashMap;

/// A fully type-erased pipeline: boxed inference backend + postprocessor.
pub type DynPipeline =
    Pipeline<Box<dyn crate::traits::InferBackend>, Box<dyn crate::traits::Postprocessor>>;

/// Build a [`Pipeline`] from a TOML configuration file.
///
/// Parses the TOML once, derives [`PipelineConfig`] from the raw value,
/// and passes sub-tables directly to each registry factory. Model config
/// is merged into the inference sub-table so backend factories have
/// access to `name`, `dir`, `precision`, etc.
pub fn build_from_toml<P: AsRef<std::path::Path>>(
    toml_path: P,
) -> Result<(DynPipeline, PipelineConfig), ManaError> {
    // 1. Register all compiled-in implementations
    crate::register_all();

    // 2. Parse TOML once
    let path = toml_path.as_ref();
    let raw: toml::Value = std::fs::read_to_string(path)
        .map_err(|e| ManaError::io(format!("read {path:?}: {e}")))
        .and_then(|s| {
            toml::from_str(&s).map_err(|e| ManaError::config(format!("parse {path:?}: {e}")))
        })?;

    let cfg: PipelineConfig = raw
        .clone()
        .try_into()
        .map_err(|e| ManaError::config(format!("invalid config: {e}")))?;

    // 3. Build source(s) via registry
    if cfg.sources.is_empty() {
        return Err(ManaError::config("no source configured"));
    }

    let source: Box<dyn FrameSource> = if cfg.sources.len() == 1 {
        // Single source — backward-compatible path
        let src_cfg = &cfg.sources[0];
        let toml_source = raw
            .get("source")
            .cloned()
            .unwrap_or(toml::Value::Table(toml::value::Table::new()));
        crate::registry::sources().build(&src_cfg.source_type, &toml_source)?
    } else {
        // Multiple sources → MultiSource combinator with reconnection
        let raw_sources: Vec<&toml::Value> = raw
            .get("source")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().collect())
            .unwrap_or_default();
        if raw_sources.len() != cfg.sources.len() {
            return Err(ManaError::config("[[source]] array mismatch with config"));
        }
        let entries: Vec<_> = cfg
            .sources
            .iter()
            .zip(raw_sources)
            .map(|(src_cfg, raw_src)| {
                let id = src_cfg
                    .id
                    .clone()
                    .unwrap_or_else(|| src_cfg.source_type.clone());
                let source_type = src_cfg.source_type.clone();
                let toml_val: toml::Value = raw_src.clone();
                let factory: SourceFactory =
                    Box::new(move || crate::registry::sources().build(&source_type, &toml_val));
                (id, factory)
            })
            .collect();
        Box::new(MultiSource::new(
            entries,
            Box::new(crate::sources::RoundRobin),
        ))
    };

    // 4. Build backend via registry — merge [model] into [inference]
    let mut toml_inference = {
        let mut tbl = raw
            .get("inference")
            .and_then(|v| v.as_table())
            .cloned()
            .unwrap_or_default();
        if let Some(model) = raw.get("model") {
            for (k, v) in model.as_table().iter().flat_map(|m| m.iter()) {
                tbl.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        tbl
    };

    // If gpu_batch is enabled, auto-select the batch model variant
    if let Some(ref batch_cfg) = cfg.inference.batch {
        if batch_cfg.gpu_batch {
            let batch_name = format!("{}-batch{}", cfg.model.name, batch_cfg.max_size);
            toml_inference.insert("name".into(), toml::Value::String(batch_name.clone()));
            tracing::info!(
                gpu_batch = true,
                model = %batch_name,
                "selected batch model variant"
            );
        }
    }

    let backend = crate::registry::backends().build(
        &cfg.inference.backend,
        &toml::Value::Table(toml_inference),
    )?;

    // 5. Postprocessor + annotator via registry
    let postprocessor_format = backend
        .metadata()
        .format
        .as_deref()
        .unwrap_or("yolo");
    tracing::info!(
        format = %postprocessor_format,
        "selected postprocessor by model format"
    );
    let postprocessor = crate::registry::postprocessors()
        .build(postprocessor_format, &toml::Value::Table(toml::value::Table::new()))?;
    let mut annotator = crate::registry::annotators()
        .build("default", &toml::Value::Table(toml::value::Table::new()))?;
    annotator.set_draw_polygons(cfg.output.draw_polygons);

    // 6. Assemble — merge model defaults with TOML overrides
    let pp = &cfg.postprocess;
    let merged = backend.metadata().postprocess_defaults.as_ref().map_or_else(
        || mana_core::MergedPostprocess {
            confidence: pp.confidence,
            iou: pp.iou,
            max_det: pp.max_det,
            min_component_area: pp.min_component_area,
            min_bbox_dim: pp.min_bbox_dim,
            keypoint_confidence: pp.keypoint_confidence.unwrap_or(0.0),
            keypoint_visibility: pp.keypoint_visibility.unwrap_or(0.0),
            classes: pp.classes.clone(),
        },
        |ppd| {
            ppd.merge(
                pp.confidence,
                pp.iou,
                pp.max_det,
                pp.min_component_area,
                pp.min_bbox_dim,
                pp.keypoint_confidence,
                pp.keypoint_visibility,
                pp.classes.clone(),
            )
        },
    );

    let nms = NmsParams {
        confidence_threshold: merged.confidence,
        iou_threshold: merged.iou,
        max_det: merged.max_det,
    };

    let min_component = merged.min_component_area;
    let min_bbox = merged.min_bbox_dim;
    let kp_conf = merged.keypoint_confidence;
    let kp_vis = merged.keypoint_visibility;
    let classes = merged.classes.clone();
    if kp_conf > 0.0 || kp_vis > 0.0 {
        tracing::info!(
            kp_conf = %kp_conf,
            kp_vis = %kp_vis,
            "keypoint filters enabled"
        );
    }
    if let Some(ref cls) = classes {
        if cls.is_empty() {
            tracing::warn!("class allowlist is empty — all detections will be dropped");
        } else {
            tracing::info!(classes = ?cls, "class allowlist enabled");
        }
    }

    let mut pipeline = Pipeline::new(crate::engine::PipelineAssembly {
        source,
        infer_backend: backend,
        postprocessor,
        annotator,
        nms,
        crop: cfg.preprocess.crop,
        square_crop: cfg.preprocess.square_crop,
        square_crop_offset: (
            cfg.preprocess.square_crop_offset_x,
            cfg.preprocess.square_crop_offset_y,
        ),
        debug_masks: cfg.output.debug_masks,
        debug_output_dir: Some(std::path::PathBuf::from(&cfg.output.dir)),
        min_component_area: min_component,
        min_bbox_dim: min_bbox,
        keypoint_confidence_threshold: kp_conf,
        keypoint_visibility_threshold: kp_vis,
        classes,
        tracker_config: {
            let mut tc = cfg.tracker.clone();
            // Propagate bed_class from [scene_sync] into the tracker's cardinality guard.
            tc.bed_class = cfg.scene_sync.bed_class;
            tc
        },
        scene_sync_config: cfg.scene_sync.clone(),
    });

    // Collect per-source latency budgets
    let mut source_max_latency_ms = HashMap::new();
    for src in &cfg.sources[..] {
        if let Some(ref timing) = src.timing {
            if let Some(lat) = timing.max_latency_ms {
                let id = src.id.clone().unwrap_or_else(|| src.source_type.clone());
                source_max_latency_ms.insert(id, lat);
            }
        }
    }

    // Select execution strategy from config (Strategy pattern).
    // ─ gpu_batch=true  → Drain with NAPI collector + batch model variant
    // ─ otherwise        → Simple (one frame at a time, zero overhead)
    pipeline.set_strategy(match cfg.inference.batch {
        Some(ref batch_cfg) if batch_cfg.gpu_batch => {
            Strategy::drain(
                batch_cfg.max_size,
                batch_cfg.timeout_ms,
                cfg.sources.len(),
                source_max_latency_ms,
            )
        }
        _ => Strategy::simple(),
    });
    tracing::info!(
        strategy = %pipeline.strategy,
        gpu_batch = cfg.inference.batch.is_some_and(|b| b.gpu_batch),
        "execution strategy selected"
    );

    let raw_branches = raw
        .get("branches")
        .and_then(toml::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if raw_branches.len() != cfg.branches.len() {
        return Err(ManaError::config("invalid inference branch configuration"));
    }
    for (branch_cfg, raw_branch) in cfg.branches.iter().zip(raw_branches) {
        let mut inference = raw_branch
            .get("inference")
            .and_then(toml::Value::as_table)
            .cloned()
            .unwrap_or_default();
        if let Some(model) = raw_branch.get("model").and_then(toml::Value::as_table) {
            for (key, value) in model {
                inference
                    .entry(key.clone())
                    .or_insert_with(|| value.clone());
            }
        }
        let branch_backend = crate::registry::backends().build(
            &branch_cfg.inference.backend,
            &toml::Value::Table(inference),
        )?;
        let branch_nms = NmsParams {
            confidence_threshold: branch_cfg.postprocess.confidence,
            iou_threshold: branch_cfg.postprocess.iou,
            max_det: branch_cfg.postprocess.max_det,
        };
        let precision = if branch_cfg.model.precision.eq_ignore_ascii_case("fp16") {
            "FP16"
        } else {
            "FP32"
        };
        pipeline.add_inference_branch(
            &branch_cfg.id,
            branch_backend,
            branch_nms,
            &branch_cfg.inference.device,
            precision,
        )?;
    }

    Ok((pipeline, cfg))
}

/// Build a [`Pipeline`] and wire all bus publishers declared in the config.
///
/// Calls `build_from_toml` internally, then enables publishers for every
/// feature gate that is compiled in (`bus-detections`, `bus-entities`, etc.)
/// using the node id derived from the first source.
pub fn serve_from_toml<P: AsRef<std::path::Path>>(
    toml_path: P,
    node_id: impl Into<String>,
) -> Result<(DynPipeline, PipelineConfig), ManaError> {
    let (mut pipeline, cfg) = build_from_toml(toml_path)?;

    let node = node_id.into();

    #[cfg(feature = "bus-detections")]
    pipeline.enable_bus_detections(&node)?;

    #[cfg(feature = "bus-entities")]
    pipeline.enable_bus_entities(&node)?;

    tracing::info!(node_id = %node, "bus publishers enabled");
    Ok((pipeline, cfg))
}
