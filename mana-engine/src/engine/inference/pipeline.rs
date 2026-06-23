use super::result::{BranchInferFrameResult, InferFrameResult};
use crate::engine::Pipeline;
use crate::metrics as mn;
use crate::traits::{InferBackend, InferOutput, Postprocessor};
use image::DynamicImage;
use mana_core::{Dims, ManaError, Results, Speed};
use std::sync::Arc;
use tracing::trace_span;

impl<B: InferBackend, P: Postprocessor> Pipeline<B, P> {
    /// Run preprocess + infer and return raw tensors with timing.
    ///
    /// `source_id` tags the per-stage latency metrics so multi-source
    /// pipelines get a `source` label per camera.
    pub(in crate::engine) fn infer_frame(
        &mut self,
        image: &DynamicImage,
        source_id: Option<&str>,
    ) -> Result<InferFrameResult, ManaError> {
        let original_w = image.width();
        let original_h = image.height();

        let crop_rect: Option<mana_core::CropRect> = match self.crop {
            Some(c) => {
                let (cx, cy, cw, ch) =
                    mana_preprocess::compute_crop(original_w, original_h, c.aspect[0], c.aspect[1], c.offset_x, c.offset_y)
                        .ok_or_else(|| ManaError::config("crop: zero aspect ratio"))?;
                Some(mana_core::CropRect {
                    x: cx,
                    y: cy,
                    w: cw,
                    h: ch,
                })
            }
            None if self.square_crop => {
                let (cx, cy, cw, ch) =
                    mana_preprocess::compute_crop(original_w, original_h, 1, 1, self.square_crop_offset.0, self.square_crop_offset.1)
                        .ok_or_else(|| ManaError::config("square_crop: zero dimensions"))?;
                Some(mana_core::CropRect {
                    x: cx,
                    y: cy,
                    w: cw,
                    h: ch,
                })
            }
            None => None,
        };

        let cropped_storage;
        let proc_image: &DynamicImage = if let Some(ref cr) = crop_rect {
            cropped_storage = image.crop_imm(cr.x, cr.y, cr.w, cr.h);
            &cropped_storage
        } else {
            image
        };

        let _span = trace_span!("infer_frame", w = original_w, h = original_h).entered();

        let t0 = std::time::Instant::now();
        let pre_span = trace_span!(parent: &_span, "preprocess").entered();
        let mut pr = self.infer_backend.preprocess(proc_image).inspect_err(|_| {
            mn::stage_error(mn::stage::PREPROCESS);
        })?;
        let pre_ms = t0.elapsed().as_secs_f64() * 1000.0;
        drop(pre_span);
        mn::stage_ms(mn::stage::PREPROCESS, pre_ms, source_id);

        if let Some(ref cr) = crop_rect {
            pr.transform.orig_shape = Dims::new(original_h, original_w);
            pr.transform.crop_offset = (cr.x as f32, cr.y as f32);
        }

        let input_data = &pr.data;
        let t1 = std::time::Instant::now();
        let inf_span = trace_span!(parent: &_span, "inference_fanout").entered();
        let primary_backend = &mut self.infer_backend;
        let branches = &mut self.inference_branches;
        let (primary_output, branch_outputs) = std::thread::scope(|scope| {
            let handles: Vec<_> = branches
                .iter_mut()
                .map(|branch| {
                    let id = branch.id.clone();
                    scope.spawn(move || {
                        let started = std::time::Instant::now();
                        let output = branch.backend.infer(input_data);
                        (id, output, started.elapsed().as_secs_f64() * 1000.0)
                    })
                })
                .collect();

            let primary_output = primary_backend.infer(input_data);
            let mut outputs = Vec::with_capacity(handles.len());
            for handle in handles {
                outputs.push(
                    handle
                        .join()
                        .map_err(|_| ManaError::Inference("inference branch panicked".into()))?,
                );
            }
            Ok::<_, ManaError>((primary_output?, outputs))
        })
        .inspect_err(|_| mn::stage_error(mn::stage::INFERENCE))?;
        let inf_ms = t1.elapsed().as_secs_f64() * 1000.0;
        drop(inf_span);
        mn::stage_ms(mn::stage::INFERENCE, inf_ms, source_id);

        let InferOutput { tensors, shapes } = primary_output;
        tracing::info!(
            "ONNX primary output: {} tensors, shapes={:?}, tensor_lens={:?}",
            tensors.len(),
            shapes,
            tensors.iter().map(|t| t.len()).collect::<Vec<_>>()
        );
        let mut branch_results = Vec::with_capacity(branch_outputs.len());
        for (branch, (id, output, branch_inf_ms)) in
            self.inference_branches.iter().zip(branch_outputs)
        {
            let output =
                output.map_err(|error| ManaError::Inference(format!("branch '{id}': {error}")))?;
            let mut metadata = branch.backend.metadata().clone();
            branch_results.push(BranchInferFrameResult {
                id,
                names: mana_core::compact_names(std::mem::take(&mut metadata.names)),
                metadata,
                nms: branch.nms,
                device: branch.device.clone(),
                precision: branch.precision.clone(),
                tensors: output.tensors,
                shapes: output.shapes,
                inf_ms: branch_inf_ms,
            });
        }

        let inference_shape = pr.wh;

        Ok(InferFrameResult {
            tensors,
            shapes,
            transform: pr.transform,
            inference_shape,
            pre_ms,
            inf_ms,
            crop_rect,
            source_id: source_id.map(|s| s.to_owned()),
            branches: branch_results,
        })
    }

    /// Run inference on a single frame.
    pub fn predict_frame(
        &mut self,
        image: &DynamicImage,
        path: &str,
        source_id: Option<&str>,
    ) -> Result<Results, ManaError> {
        let mut ifr = self.infer_frame(image, source_id)?;
        let metadata = self.infer_backend.metadata().clone();

        let post_input = self.build_postprocess_input(&mut ifr, &metadata, path.to_owned());

        let t0 = std::time::Instant::now();
        let post_span = trace_span!("postprocess").entered();
        let mut results = self.postprocessor.process(post_input);
        let post_ms = t0.elapsed().as_secs_f64() * 1000.0;
        drop(post_span);
        mn::stage_ms(mn::stage::POSTPROCESS, post_ms, source_id);
        let n_det = results.boxes.as_ref().map(|b| b.len() as u64).unwrap_or(0);
        mn::detections(n_det);

        results.speed = Speed {
            preprocess_ms: Some(ifr.pre_ms),
            inference_ms: Some(ifr.inf_ms),
            postprocess_ms: Some(post_ms),
        };
        results.inference_shape = ifr.inference_shape;
        results.crop_rect = ifr.crop_rect;
        results.branches = ifr
            .branches
            .drain(..)
            .map(|branch| {
                let job = branch.into_postprocess_job(
                    ifr.transform,
                    ifr.inference_shape,
                    path,
                    ifr.pre_ms,
                );
                super::process_branch_job(job, ifr.crop_rect)
            })
            .collect();

        Ok(results)
    }

    /// Run batched inference on multiple frames.
    ///
    /// Preprocesses each image individually (each gets its own crop/transform),
    /// concatenates tensors into `[N, 3, H, W]`, runs a single GPU invocation
    /// (primary + branches concurrently), and splits the output per frame.
    pub(in crate::engine) fn infer_batch(
        &mut self,
        images: &[&DynamicImage],
        source_ids: &[Option<&str>],
    ) -> Result<Vec<InferFrameResult>, ManaError> {
        let n = images.len();
        debug_assert_eq!(n, source_ids.len());
        if n == 0 {
            return Ok(Vec::new());
        }

        if n == 1 {
            return Ok(vec![self.infer_frame(images[0], source_ids[0])?]);
        }

        let compiled_batch = self.infer_backend.compiled_batch();
        if compiled_batch <= 1 {
            return images
                .iter()
                .zip(source_ids.iter())
                .map(|(img, sid)| self.infer_frame(img, *sid))
                .collect();
        }

        // ── Preprocess each image ────────────────────────
        let t0 = std::time::Instant::now();
        let _span = trace_span!("infer_batch", batch_size = n).entered();

        let mut pre_results = Vec::with_capacity(n);
        let mut crop_rects = Vec::with_capacity(n);

        for (i, image) in images.iter().enumerate() {
            let original_w = image.width();
            let original_h = image.height();

            let crop_rect: Option<mana_core::CropRect> = match self.crop {
                Some(c) => {
                    let (cx, cy, cw, ch) = mana_preprocess::compute_crop(
                        original_w, original_h, c.aspect[0], c.aspect[1], c.offset_x, c.offset_y,
                    )
                    .ok_or_else(|| ManaError::config("crop: zero aspect ratio"))?;
                    Some(mana_core::CropRect { x: cx, y: cy, w: cw, h: ch })
                }
                None if self.square_crop => {
                    let (cx, cy, cw, ch) =
                        mana_preprocess::compute_crop(original_w, original_h, 1, 1, self.square_crop_offset.0, self.square_crop_offset.1)
                            .ok_or_else(|| ManaError::config("square_crop: zero dimensions"))?;
                    Some(mana_core::CropRect { x: cx, y: cy, w: cw, h: ch })
                }
                None => None,
            };

            let cropped_storage;
            let proc_image: &DynamicImage = if let Some(ref cr) = crop_rect {
                cropped_storage = image.crop_imm(cr.x, cr.y, cr.w, cr.h);
                &cropped_storage
            } else {
                image
            };

            let mut pr = self.infer_backend.preprocess(proc_image).inspect_err(|_| {
                mn::stage_error(mn::stage::PREPROCESS);
            })?;

            if let Some(ref cr) = crop_rect {
                pr.transform.orig_shape = Dims::new(original_h, original_w);
                pr.transform.crop_offset = (cr.x as f32, cr.y as f32);
            }

            let sid = source_ids[i];
            mn::stage_ms(mn::stage::PREPROCESS, 0.0, sid);

            pre_results.push(pr);
            crop_rects.push(crop_rect);
        }
        let pre_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // ── Concatenate into batched tensor ──────────────
        let total: usize = pre_results.iter().map(|p| p.data.len()).sum();
        let mut batch_data = Vec::with_capacity(total);
        for p in &pre_results {
            batch_data.extend_from_slice(&p.data);
        }

        // ── Inference (primary + branches) ──────────────
        let t1 = std::time::Instant::now();
        let inf_span = trace_span!(parent: &_span, "inference_fanout").entered();
        let primary_backend = &mut self.infer_backend;
        let branches = &mut self.inference_branches;
        let batch_data_ref = batch_data.as_slice();
        let (primary_output, branch_outputs) = std::thread::scope(|scope| {
            let handles: Vec<_> = branches
                .iter_mut()
                .map(|branch| {
                    let id = branch.id.clone();
                    let data = batch_data_ref;
                    scope.spawn(move || {
                        let started = std::time::Instant::now();
                        let output = branch.backend.infer_batch(data, n);
                        (id, output, started.elapsed().as_secs_f64() * 1000.0)
                    })
                })
                .collect();

            let primary_output = primary_backend.infer_batch(batch_data_ref, n);
            let mut outputs = Vec::with_capacity(handles.len());
            for handle in handles {
                outputs.push(
                    handle.join().map_err(|_| {
                        ManaError::Inference("inference branch panicked".into())
                    })?,
                );
            }
            Ok::<_, ManaError>((primary_output?, outputs))
        })
        .inspect_err(|_| mn::stage_error(mn::stage::INFERENCE))?;
        let inf_ms = t1.elapsed().as_secs_f64() * 1000.0;
        drop(inf_span);

        mn::batch_size(n as u64, "primary");
        tracing::debug!(
            batch_size = n,
            inf_ms,
            "batched inference — primary model"
        );

        for sid in source_ids.iter().copied() {
            mn::stage_ms(mn::stage::INFERENCE, 0.0, sid);
        }

        // ── Split primary output per frame ───────────────
        let primary_shape = &primary_output.shapes[0];
        let features = primary_shape[1];
        let preds = primary_shape[2];
        let per_frame_flat = features * preds;

        let has_protos = primary_output.tensors.len() > 1;
        let proto_per_frame = if has_protos {
            let proto_shape = &primary_output.shapes[1];
            proto_shape[1..].iter().product::<usize>()
        } else {
            0
        };

        // ── Split branch outputs per frame ──────────────
        let mut per_frame_branches: Vec<Vec<BranchInferFrameResult>> =
            (0..n).map(|_| Vec::with_capacity(branches.len())).collect();

        for (bi, (id, output, branch_inf_ms)) in branch_outputs.iter().enumerate() {
            match output {
                Ok(out) => {
                    let branch_meta = &branches[bi];
                    mn::batch_size(n as u64, &branch_meta.id);
                    tracing::debug!(
                        batch_size = n,
                        branch = %branch_meta.id,
                        "batched inference — branch model"
                    );
                    let b_shape = &out.shapes[0];
                    let b_features = b_shape[1];
                    let b_preds = b_shape[2];
                    let b_per_frame = b_features * b_preds;
                    let b_has_protos = out.tensors.len() > 1;
                    let b_proto_per_frame = if b_has_protos {
                        let bp_shape = &out.shapes[1];
                        bp_shape[1..].iter().product::<usize>()
                    } else {
                        0
                    };

                    let mut metadata = branch_meta.backend.metadata().clone();
                    let names = mana_core::compact_names(std::mem::take(&mut metadata.names));
                    let nms = branch_meta.nms;
                    let device = branch_meta.device.clone();
                    let precision = branch_meta.precision.clone();

                    for i in 0..n {
                        let start = i * b_per_frame;
                        let frame_tensor =
                            out.tensors[0][start..start + b_per_frame].to_vec();
                        let frame_shape = vec![1, b_features, b_preds];

                        let mut tensors = vec![frame_tensor];
                        let mut shapes = vec![frame_shape];
                        if b_has_protos {
                            let ps = i * b_proto_per_frame;
                            tensors.push(
                                out.tensors[1][ps..ps + b_proto_per_frame].to_vec(),
                            );
                            let bp_shape = &out.shapes[1];
                            shapes.push(vec![1, bp_shape[1], bp_shape[2], bp_shape[3]]);
                        }

                        per_frame_branches[i].push(BranchInferFrameResult {
                            id: id.clone(),
                            metadata: metadata.clone(),
                            names: Arc::clone(&names),
                            nms,
                            device: device.clone(),
                            precision: precision.clone(),
                            tensors,
                            shapes,
                            inf_ms: *branch_inf_ms,
                        });
                    }
                }
                Err(error) => {
                    let id = &branches[bi].id;
                    tracing::error!(branch = %id, %error, "branch inference failed, skipping for batch");
                }
            }
        }

        // ── Assemble per-frame results ──────────────────
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let start = i * per_frame_flat;
            let frame_tensor =
                primary_output.tensors[0][start..start + per_frame_flat].to_vec();
            let frame_shape = vec![1, features, preds];

            let mut tensors = vec![frame_tensor];
            let mut shapes = vec![frame_shape];
            if has_protos {
                let ps = i * proto_per_frame;
                tensors.push(primary_output.tensors[1][ps..ps + proto_per_frame].to_vec());
                let p_shape = &primary_output.shapes[1];
                shapes.push(vec![1, p_shape[1], p_shape[2], p_shape[3]]);
            }

            let branches = std::mem::take(&mut per_frame_branches[i]);

            results.push(InferFrameResult {
                tensors,
                shapes,
                transform: pre_results[i].transform,
                inference_shape: pre_results[i].wh,
                pre_ms,
                inf_ms,
                crop_rect: crop_rects[i],
                source_id: source_ids[i].map(|s| s.to_owned()),
                branches,
            });
        }

        Ok(results)
    }

    /// Run batched inference on multiple frames and postprocess each.
    pub fn predict_batch(
        &mut self,
        images: &[&DynamicImage],
        paths: &[&str],
        source_ids: &[Option<&str>],
    ) -> Result<Vec<Results>, ManaError> {
        let batch = self.infer_batch(images, source_ids)?;
        let metadata = self.infer_backend.metadata().clone();

        batch
            .into_iter()
            .enumerate()
            .map(|(i, ifr)| {
                let mut ifr = ifr;
                let path = paths[i].to_owned();

                let post_input = self.build_postprocess_input(&mut ifr, &metadata, path.clone());

                let t0 = std::time::Instant::now();
                let _post_span = trace_span!("postprocess").entered();
                let mut results = self.postprocessor.process(post_input);
                let post_ms = t0.elapsed().as_secs_f64() * 1000.0;
                mn::stage_ms(
                    mn::stage::POSTPROCESS,
                    post_ms,
                    ifr.source_id.as_deref(),
                );
                let n_det = results.boxes.as_ref().map(|b| b.len() as u64).unwrap_or(0);
                mn::detections(n_det);

                results.speed = Speed {
                    preprocess_ms: Some(ifr.pre_ms),
                    inference_ms: Some(ifr.inf_ms),
                    postprocess_ms: Some(post_ms),
                };
                results.inference_shape = ifr.inference_shape;
                results.crop_rect = ifr.crop_rect;
                results.branches = ifr
                    .branches
                    .drain(..)
                    .map(|branch| {
                        let job = branch.into_postprocess_job(
                            ifr.transform,
                            ifr.inference_shape,
                            &path,
                            ifr.pre_ms,
                        );
                        super::process_branch_job(job, ifr.crop_rect)
                    })
                    .collect();

                Ok(results)
            })
            .collect()
    }
}
