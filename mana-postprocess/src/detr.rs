//! DETR-family postprocessing: RF-DETR detection, instance segmentation, and keypoints.
//!
//! DETR models output query-based tensors: `dets` (cxcywh normalised [0,1])
//! and `labels` (per-class logits).  No anchor grid, no NMS.
//!
//! Detection and pose use a global top-k across all (query, class) pairs
//! (matching inference-main).  Segmentation uses per-query top-k for
//! single-label mask ownership.

use mana_core::results::{BboxJson, Boxes, Keypoints, Polygon, Polygons};
use ndarray::Array2;
use std::cmp::Ordering;

use super::PostprocessInput;
use crate::mask::wrap_mask_as_single_component;

/// DETR keypoint prediction dimension (x, y, findable, visible, log_l11, l21, log_l22, class).
const KP_DIM: usize = 8;
/// Max COCO keypoints (17 body + 5 face + 10 hand = 32). Buffer-safe upper bound.
const MAX_KP: usize = 32;
/// Trace fusion alpha (matching inference-main).
const FUSION_ALPHA: f32 = 0.20;
const EPS: f32 = 1e-12;

// ── Ordered f32 wrapper for BinaryHeap ────────────────────────────

/// An `f32` wrapper that implements `Eq` and `Ord` (panics on NaN).
/// Only used for `BinaryHeap` top-k selection.
#[derive(PartialEq, PartialOrd, Clone, Copy)]
struct OrdF32(f32);

impl Eq for OrdF32 {}
#[allow(clippy::derive_ord_xor_partial_ord)]
impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

/// Candidate (score, class, query_idx).
#[derive(Eq, PartialEq, Ord, PartialOrd, Clone, Copy)]
struct Candidate {
    score: OrdF32,
    class: usize,
    query_idx: usize,
}

impl Candidate {
    fn new(score: f32, class: usize, query_idx: usize) -> Self {
        Self { score: OrdF32(score), class, query_idx }
    }

    fn to_tuple(&self) -> (f32, usize, usize) {
        (self.score.0, self.class, self.query_idx)
    }
}

/// Result of DETR per-query top-k (used by segmentation mask pipeline).
pub(super) struct TopkResult {
    pub score: f32,
    pub class: usize,
    pub query_idx: usize,
}

/// Select top-k candidates across all `(query, class)` pairs.
///
/// All output classes are included (no-object filtering happens downstream).
/// Uses a full sort — for typical sizes (Q≤100, C≤90, K≤300) this is fine.
fn select_global_topk(
    scores: &[f32],
    num_queries: usize,
    num_output_classes: usize,
    max_det: usize,
) -> Vec<(f32, usize, usize)> {
    let total = num_queries * num_output_classes;
    if scores.len() < total || max_det == 0 {
        return Vec::new();
    }

    let mut pairs: Vec<Candidate> = (0..num_queries)
        .flat_map(|q| {
            let base = q * num_output_classes;
            (0..num_output_classes).map(move |c| Candidate::new(scores[base + c], c, q))
        })
        .collect();

    pairs.sort_unstable_by(|a, b| b.cmp(a));
    pairs.truncate(max_det);
    pairs.iter().map(Candidate::to_tuple).collect()
}

/// Per-query best-class top-k (legacy, used by segmentation mask pipeline
/// where each query owns exactly one class label).
fn select_topk_per_query(
    scores: &[f32],
    num_queries: usize,
    num_output_classes: usize,
) -> Vec<TopkResult> {
    let total = num_queries * num_output_classes;
    if scores.len() < total {
        return Vec::new();
    }
    let num_classes = num_output_classes.saturating_sub(1);
    if num_classes == 0 {
        return Vec::new();
    }

    let k = num_queries.min(total);
    let mut best_per_query: Vec<TopkResult> = Vec::with_capacity(num_queries);
    for q in 0..num_queries {
        let base = q * num_output_classes;
        let row = &scores[base..base + num_classes];
        let (class, &score) = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(Ordering::Equal))
            .unwrap_or((0, &0.0));
        best_per_query.push(TopkResult {
            score,
            class,
            query_idx: q,
        });
    }
    best_per_query.sort_unstable_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    best_per_query.truncate(k);
    best_per_query
}

// ── Detection ─────────────────────────────────────────────────────

/// DETR detection: global top-k → threshold filter → boxes.
pub(super) fn postprocess_detr_detect(
    labels: &[f32],
    labels_shape: &[usize],
    dets_data: &[f32],
    _dets_shape: &[usize],
    input: &PostprocessInput,
) -> Option<Boxes> {
    let (num_queries, num_output_classes) = parse_shape_1qc(labels_shape, "detr detect")?;

    let scores = sigmoid(labels);
    let candidates = select_global_topk(&scores, num_queries, num_output_classes, input.nms.max_det);

    if candidates.is_empty() {
        return None;
    }

    let kept: Vec<_> = candidates
        .iter()
        .filter(|(s, _, _)| *s > input.nms.confidence_threshold)
        .collect();

    if kept.is_empty() {
        return None;
    }

    let h = input.inference_shape.h as f32;
    let w = input.inference_shape.w as f32;
    let mut array = Array2::<f32>::zeros((kept.len(), 6));
    for (i, &&(score, class, query_idx)) in kept.iter().enumerate() {
        let mut row = array.row_mut(i);
        let cxcywh = dets_at(dets_data, num_queries, query_idx);
        let (x1, y1, x2, y2) = cxcywh_to_xyxy(cxcywh, w, h);
        let [ox1, oy1, ox2, oy2] = input.transform.scale_and_clip(&[x1, y1, x2, y2]);
        row[0] = ox1;
        row[1] = oy1;
        row[2] = ox2;
        row[3] = oy2;
        row[4] = score;
        row[5] = class as f32;
    }
    Some(Boxes::new(array, input.transform.orig_shape))
}

// ── Segmentation ──────────────────────────────────────────────────

/// DETR segmentation: per-query top-k → boxes + mask→polygon decode.
/// Keeps per-query selection because each query owns one mask.
pub(super) fn postprocess_detr_segment(
    labels: &[f32],
    labels_shape: &[usize],
    dets_data: &[f32],
    _dets_shape: &[usize],
    mask_logits_data: &[f32],
    mask_logits_shape: &[usize],
    input: &PostprocessInput,
) -> (Option<Boxes>, Option<Polygons>) {
    let (num_queries, num_output_classes) = match parse_shape_1qc(labels_shape, "detr seg") {
        Some(v) => v,
        None => return (None, None),
    };
    let num_classes = num_output_classes.saturating_sub(1);
    if num_classes == 0 {
        return (None, None);
    }

    let (mask_h, mask_w) = match mask_logits_shape {
        &[1, _q, mh, mw] | &[_, _q, mh, mw] => (mh, mw),
        other => {
            tracing::warn!("detr seg: unexpected mask shape {:?}", other);
            return (None, None);
        }
    };

    let scores = sigmoid(labels);
    let topk = select_topk_per_query(&scores, num_queries, num_output_classes);

    let mut kept: Vec<&TopkResult> = topk
        .iter()
        .filter(|r| r.score > input.nms.confidence_threshold)
        .take(input.nms.max_det)
        .collect();
    kept.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));

    let boxes: Option<Boxes> = if kept.is_empty() {
        None
    } else {
        let h = input.inference_shape.h as f32;
        let w = input.inference_shape.w as f32;
        let mut array = Array2::<f32>::zeros((kept.len(), 6));
        for (i, r) in kept.iter().enumerate() {
            let mut row = array.row_mut(i);
            let cxcywh = dets_at(dets_data, num_queries, r.query_idx);
            let (x1, y1, x2, y2) = cxcywh_to_xyxy(cxcywh, w, h);
            let [ox1, oy1, ox2, oy2] = input.transform.scale_and_clip(&[x1, y1, x2, y2]);
            row[0] = ox1;
            row[1] = oy1;
            row[2] = ox2;
            row[3] = oy2;
            row[4] = r.score;
            row[5] = r.class as f32;
        }
        Some(Boxes::new(array, input.transform.orig_shape))
    };

    let polygons = build_detr_polygons(
        dets_data, mask_logits_data, mask_h, mask_w, num_queries, &kept, input,
    );

    if input.debug_masks {
        debug_save_detr_masks(&kept, mask_logits_data, mask_h, mask_w, input);
    }

    (boxes, polygons)
}

// ── Keypoint (pose) ───────────────────────────────────────────────

/// DETR keypoint postprocessing: global top-k → trace fusion → boxes + keypoints.
pub(super) fn postprocess_detr_pose(
    labels: &[f32],
    labels_shape: &[usize],
    dets_data: &[f32],
    _dets_shape: &[usize],
    keypoints_data: &[f32],
    keypoints_shape: &[usize],
    input: &PostprocessInput,
) -> (Option<Boxes>, Option<Keypoints>) {
    let (num_queries, num_output_classes) = match parse_shape_1qc(labels_shape, "detr pose") {
        Some(v) => v,
        None => return (None, None),
    };
    if num_output_classes.saturating_sub(1) == 0 {
        return (None, None);
    }

    let (kp_padded, kp_dim) = match keypoints_shape {
        &[1, _q, k, d] | &[_, _q, k, d] => (k, d),
        other => {
            tracing::warn!("detr pose: unexpected keypoints shape {:?}", other);
            return (None, None);
        }
    };
    if kp_dim != KP_DIM {
        tracing::warn!("detr pose: unexpected kp_dim={kp_dim}, expected {KP_DIM}");
        return (None, None);
    }
    let kp_per_class = kp_padded / num_output_classes;
    if kp_per_class == 0 {
        tracing::warn!("detr pose: kp_per_class is 0");
        return (None, None);
    }

    let num_keypoints: usize = input.kpt_shape.map(|(k, _)| k).unwrap_or(kp_per_class);
    let kp_stride = kp_padded * kp_dim;
    let kp_row_stride = kp_per_class * kp_dim;

    let scores = sigmoid(labels);

    // 1) Global top-k by raw sigmoid score.
    let candidates = select_global_topk(&scores, num_queries, num_output_classes, input.nms.max_det);
    if candidates.is_empty() {
        return (None, None);
    }

    // 2) Trace fusion per candidate, filter by threshold.
    let h = input.inference_shape.h as f32;
    let w = input.inference_shape.w as f32;

    let mut fused: Vec<(f32, usize, usize)> = Vec::with_capacity(candidates.len());
    let mut buf = TraceFusionBuf::new();

    for &(score, class, query_idx) in &candidates {
        let kp_base = query_idx * kp_stride + class * kp_row_stride;
        let fused_score = if kp_base + num_keypoints * kp_dim <= keypoints_data.len() {
            buf.compute(score, keypoints_data, kp_base, num_keypoints)
        } else {
            score
        };
        if fused_score > input.nms.confidence_threshold {
            fused.push((fused_score, class, query_idx));
        }
    }

    fused.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    fused.truncate(input.nms.max_det);

    if fused.is_empty() {
        return (None, None);
    }

    // 3) Build output arrays — 4-channel keypoints: (x, y, findable, visible).
    let n = fused.len();
    let dim_kpt = 4;
    let mut boxes_array = Array2::<f32>::zeros((n, 6));
    let mut kpt_array = Array2::<f32>::zeros((n, num_keypoints * dim_kpt));

    for (i, &(score, class, query_idx)) in fused.iter().enumerate() {
        let cxcywh = dets_at(dets_data, num_queries, query_idx);
        let (x1, y1, x2, y2) = cxcywh_to_xyxy(cxcywh, w, h);
        let [ox1, oy1, ox2, oy2] = input.transform.scale_and_clip(&[x1, y1, x2, y2]);
        {
            let mut row = boxes_array.row_mut(i);
            row[0] = ox1;
            row[1] = oy1;
            row[2] = ox2;
            row[3] = oy2;
            row[4] = score;
            row[5] = class as f32;
        }

        let kp_base = query_idx * kp_stride + class * kp_row_stride;
        let kp_conf_th = input.keypoint_confidence_threshold;
        let kp_vis_th = input.keypoint_visibility_threshold;
        // Pre-compute logit-space thresholds: sigmoid(x) < t  ⇔  x < ln(t/(1-t))
        let findable_logit_th = if kp_conf_th > 0.0 && kp_conf_th < 1.0 {
            (kp_conf_th / (1.0 - kp_conf_th)).ln()
        } else {
            f32::NEG_INFINITY
        };
        let visible_logit_th = if kp_vis_th > 0.0 && kp_vis_th < 1.0 {
            (kp_vis_th / (1.0 - kp_vis_th)).ln()
        } else {
            f32::NEG_INFINITY
        };

        for k in 0..num_keypoints {
            let off = kp_base + k * kp_dim;
            if off + kp_dim > keypoints_data.len() {
                break;
            }
            let kp_x = keypoints_data[off];
            let kp_y = keypoints_data[off + 1];
            let findable_logit = keypoints_data[off + 2];
            let visible_logit = keypoints_data[off + 3];

            // Short-circuit: raw logit already below threshold → zeroed
            if findable_logit < findable_logit_th || visible_logit < visible_logit_th {
                continue;
            }

            let findable_conf = sigmoid_one(findable_logit);
            let visible_conf = sigmoid_one(visible_logit);

            let keep = findable_conf >= kp_conf_th && visible_conf >= kp_vis_th;
            let col = k * dim_kpt;
            if keep {
                let px = (kp_x * w).clamp(0.0, w);
                let py = (kp_y * h).clamp(0.0, h);
                let [ox, oy, _, _] = input.transform.scale_coords(&[px, py, px, py]);
                kpt_array[[i, col]] = ox.clamp(0.0, input.transform.orig_shape.w as f32);
                kpt_array[[i, col + 1]] = oy.clamp(0.0, input.transform.orig_shape.h as f32);
                kpt_array[[i, col + 2]] = findable_conf;
                kpt_array[[i, col + 3]] = visible_conf;
            }
            // else: race condition between logit threshold check and sigmoid — trust the sigmoid
        }
    }

    let orig_shape = input.transform.orig_shape;
    (
        Some(Boxes::new(boxes_array, orig_shape)),
        Some(Keypoints::with_dim(kpt_array, orig_shape, num_keypoints, dim_kpt)),
    )
}

// ── Trace fusion (keypoint uncertainty → amplified score) ────────

/// Reusable buffer for trace fusion computation — avoids per-frame allocations.
struct TraceFusionBuf {
    log_wt: [f32; MAX_KP],
    log_w: [f32; MAX_KP],
    count: usize,
}

impl TraceFusionBuf {
    fn new() -> Self {
        Self {
            log_wt: [0.0; MAX_KP],
            log_w: [0.0; MAX_KP],
            count: 0,
        }
    }

    fn compute(
        &mut self,
        score: f32,
        kp_data: &[f32],
        kp_base: usize,
        num_keypoints: usize,
    ) -> f32 {
        debug_assert!(num_keypoints <= MAX_KP);
        self.count = 0;

        for k in 0..num_keypoints {
            let off = kp_base + k * KP_DIM;
            let findable_logit = kp_data[off + 2];
            let findable = sigmoid_one(findable_logit);
            if findable <= 0.0 {
                continue;
            }

            let log_l11 = kp_data[off + 4];
            let l21 = kp_data[off + 5];
            let log_l22 = kp_data[off + 6];

            let log_trace = compute_log_trace(log_l11, l21, log_l22);
            let log_w = findable.max(EPS).ln();

            self.log_wt[self.count] = log_w + log_trace;
            self.log_w[self.count] = log_w;
            self.count += 1;
        }

        if self.count == 0 {
            return score;
        }

        let log_sum_wt = logsumexp(&self.log_wt[..self.count]);
        let log_sum_w = logsumexp(&self.log_w[..self.count]);
        let log_mean_trace = log_sum_wt - log_sum_w;

        let amplified = score * (-FUSION_ALPHA * log_mean_trace).exp();
        amplified / (1.0 + amplified)
    }
}

/// Compute log(trace(Σ)) for one keypoint from its Cholesky precision parameters.
///
/// Σ = (L L^T)^{-1} where L = [[exp(log_l11), 0], [l21, exp(log_l22)]]
/// trace(Σ) = 1/l11² + 1/l22² + l21²/(l11·l22)²
///
/// Computed via logsumexp of three log-terms for numerical stability.
#[inline]
fn compute_log_trace(log_l11: f32, l21: f32, log_l22: f32) -> f32 {
    let log_t1 = -2.0 * log_l11;
    let log_t2 = -2.0 * log_l22;
    let log_t3 = 2.0 * l21.abs().max(EPS).ln() + log_t1 + log_t2;
    let max_log = log_t1.max(log_t2).max(log_t3);
    max_log + ((log_t1 - max_log).exp() + (log_t2 - max_log).exp() + (log_t3 - max_log).exp()).ln()
}

/// Numerically stable log-sum-exp over a slice.
#[inline]
fn logsumexp(values: &[f32]) -> f32 {
    if values.is_empty() {
        return f32::NEG_INFINITY;
    }
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if max.is_infinite() {
        return max;
    }
    let sum: f32 = values.iter().map(|v| (v - max).exp()).sum();
    max + sum.ln()
}

// ── Shared helpers ────────────────────────────────────────────────

fn parse_shape_1qc(shape: &[usize], context: &str) -> Option<(usize, usize)> {
    match shape {
        &[1, q, c] | &[_, q, c] => Some((q, c)),
        other => {
            tracing::warn!("{context}: unexpected shape {:?}", other);
            None
        }
    }
}

fn sigmoid(data: &[f32]) -> Vec<f32> {
    data.iter().map(|&x| sigmoid_one(x)).collect()
}

/// Numerically stable sigmoid for a single value.
/// Returns exactly 0 for values <= -87 (f32 underflow boundary).
#[inline]
fn sigmoid_one(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else if x <= -87.0 {
        0.0 // exp(87) overflows f32, so sigmoid is indistinguishable from 0
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn dets_at(data: &[f32], _num_queries: usize, query_idx: usize) -> (f32, f32, f32, f32) {
    let base = query_idx * 4;
    (data[base], data[base + 1], data[base + 2], data[base + 3])
}

fn cxcywh_to_xyxy(cxcywh: (f32, f32, f32, f32), w: f32, h: f32) -> (f32, f32, f32, f32) {
    let (cx, cy, bw, bh) = cxcywh;
    let half_w = (bw * 0.5).max(0.0);
    let half_h = (bh * 0.5).max(0.0);
    let x1 = ((cx - half_w) * w).max(0.0);
    let y1 = ((cy - half_h) * h).max(0.0);
    let x2 = ((cx + half_w) * w).min(w);
    let y2 = ((cy + half_h) * h).min(h);
    (x1, y1, x2, y2)
}

// ── DETR mask → polygon pipeline ───────────────────────────────────

fn build_detr_polygons(
    dets_data: &[f32],
    mask_data: &[f32],
    mh: usize,
    mw: usize,
    num_queries: usize,
    kept: &[&TopkResult],
    input: &PostprocessInput,
) -> Option<Polygons> {
    if kept.is_empty() {
        return None;
    }

    let h_inf = input.inference_shape.h as usize;
    let w_inf = input.inference_shape.w as usize;
    let mask_stride = mh * mw;
    let all_bboxes: Vec<[f32; 4]> = kept
        .iter()
        .map(|r| {
            let cxcywh = dets_at(dets_data, num_queries, r.query_idx);
            let (x1, y1, x2, y2) =
                cxcywh_to_xyxy(cxcywh, input.inference_shape.w as f32, input.inference_shape.h as f32);
            let [ox1, oy1, ox2, oy2] = input.transform.scale_and_clip(&[x1, y1, x2, y2]);
            [ox1, oy1, ox2, oy2]
        })
        .collect();

    let mut all_polygons: Vec<(Polygon, usize)> = Vec::new();

    for (det_idx, r) in kept.iter().enumerate() {
        let mask_base = r.query_idx * mask_stride;
        let logits = &mask_data[mask_base..mask_base + mask_stride];

        let mask = resize_mask_logits(logits, mh, mw, w_inf, h_inf);

        let components = if input.min_component_area == 0 {
            wrap_mask_as_single_component(&mask)
        } else {
            mana_image::all_connected_components(&mask, input.min_component_area)
        };

        if components.is_empty() {
            tracing::warn!(
                "detr seg: query {} (score {:.3}, class {}) has no connected components >= {} px",
                r.query_idx, r.score, r.class, input.min_component_area,
            );
            continue;
        }

        let total_components = components.len();
        let mut kept_components = 0usize;
        for component in components {
            let contours = mana_image::find_contours(&component.mask);
            let Some(outer) = contours.first() else {
                continue;
            };
            if outer.points.len() < 3 {
                continue;
            }
            let (off_x, off_y) = component.crop_offset;
            let outer_global: Vec<(u32, u32)> = outer
                .points
                .iter()
                .map(|&(cx, cy)| (cx + off_x, cy + off_y))
                .collect();
            let epsilon = (mana_image::arc_length(&outer_global, true) * 0.002).max(1.0);
            let simplified = mana_image::approximate_polygon_dp(&outer_global, epsilon, true);
            if simplified.len() < 3 {
                continue;
            }
            let polygon_original = input.transform.map_contour(&simplified);
            if polygon_original.len() < 3 {
                continue;
            }

            let bbox = polygon_bbox(&polygon_original);
            let bbox_w = bbox.x2 - bbox.x1;
            let bbox_h = bbox.y2 - bbox.y1;
            if bbox_w < input.min_bbox_dim && bbox_h < input.min_bbox_dim {
                continue;
            }

            kept_components += 1;
            all_polygons.push((
                Polygon {
                    points: polygon_original,
                    class: r.class,
                    confidence: r.score,
                    bbox,
                },
                det_idx,
            ));
        }

        if kept_components == 0 {
            tracing::warn!(
                "detr seg: query {} (score {:.3}, class {}) all {} components filtered",
                r.query_idx, r.score, r.class, total_components,
            );
        }
    }

    if all_polygons.is_empty() {
        return None;
    }

    let items: Vec<Polygon> = all_polygons
        .into_iter()
        .filter(|(p, det_idx)| {
            if !input.filter_isolated_fragments {
                return true;
            }
            overlaps_any_other(&p.bbox, &all_bboxes, *det_idx)
        })
        .map(|(p, _)| p)
        .collect();

    if items.is_empty() {
        None
    } else {
        Some(Polygons::new(items, input.transform.orig_shape))
    }
}

/// Save per-query DETR masks as a single combined grayscale debug image.
pub(super) fn debug_save_detr_masks(
    kept: &[&TopkResult],
    mask_logits_data: &[f32],
    mask_h: usize,
    mask_w: usize,
    input: &PostprocessInput,
) {
    use image::{GrayImage, Luma};

    let w = input.inference_shape.w as u32;
    let h = input.inference_shape.h as u32;
    if w == 0 || h == 0 || kept.is_empty() {
        return;
    }

    let n = kept.len();
    let mask_stride = mask_h * mask_w;
    let mut canvas = GrayImage::from_pixel(w, h, Luma([0u8]));

    for (order, r) in kept.iter().enumerate() {
        let mask_base = r.query_idx * mask_stride;
        let logits = &mask_logits_data[mask_base..mask_base + mask_stride];
        let mask = resize_mask_logits(logits, mask_h, mask_w, w as usize, h as usize);

        let gray = ((order + 1) * 255 / (n + 1)) as u8;
        for (x, y, pixel) in mask.enumerate_pixels() {
            if pixel[0] > 128 {
                canvas.put_pixel(x, y, Luma([gray]));
            }
        }
    }

    let stem = std::path::Path::new(&input.path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("debug");
    let out_dir = match &input.debug_output_dir {
        Some(d) => d,
        None => {
            tracing::warn!("debug_masks: debug_output_dir not set, skipping DETR mask debug image");
            return;
        }
    };
    let path = out_dir.join(format!("{stem}_masks.png"));
    if let Err(e) = canvas.save(&path) {
        tracing::warn!("debug_masks: failed to save DETR masks {}: {e}", path.display());
    }
}

fn resize_mask_logits(
    logits: &[f32],
    mh: usize,
    mw: usize,
    out_w: usize,
    out_h: usize,
) -> image::ImageBuffer<image::Luma<u8>, Vec<u8>> {
    if out_h == mh && out_w == mw {
        let buf: Vec<u8> = (0..mh * mw)
            .map(|i| if logits[i] > 0.0 { 255u8 } else { 0u8 })
            .collect();
        return image::ImageBuffer::from_raw(out_w as u32, out_h as u32, buf)
            .expect("valid mask dimensions");
    }

    let scale_x = mw as f64 / out_w as f64;
    let scale_y = mh as f64 / out_h as f64;
    let mut buf: Vec<u8> = Vec::with_capacity(out_w * out_h);

    for oy in 0..out_h {
        let sy = oy as f64 * scale_y;
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(mh - 1);
        let wy = sy - y0 as f64;

        for ox in 0..out_w {
            let sx = ox as f64 * scale_x;
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(mw - 1);
            let wx = sx - x0 as f64;

            let v00 = logits[y0 * mw + x0] as f64;
            let v01 = logits[y0 * mw + x1] as f64;
            let v10 = logits[y1 * mw + x0] as f64;
            let v11 = logits[y1 * mw + x1] as f64;

            let v0 = v00 + (v01 - v00) * wx;
            let v1 = v10 + (v11 - v10) * wx;
            let v = v0 + (v1 - v0) * wy;

            buf.push(if v > 0.0 { 255u8 } else { 0u8 });
        }
    }

    image::ImageBuffer::from_raw(out_w as u32, out_h as u32, buf)
        .expect("valid mask dimensions")
}

fn polygon_bbox(points: &[(f32, f32)]) -> BboxJson {
    let mut x1 = f32::MAX;
    let mut y1 = f32::MAX;
    let mut x2 = f32::NEG_INFINITY;
    let mut y2 = f32::NEG_INFINITY;
    for &(x, y) in points {
        if x < x1 { x1 = x; }
        if y < y1 { y1 = y; }
        if x > x2 { x2 = x; }
        if y > y2 { y2 = y; }
    }
    BboxJson { x1, y1, x2, y2 }
}

fn overlaps_any_other(bbox: &BboxJson, all_bboxes: &[[f32; 4]], self_idx: usize) -> bool {
    all_bboxes.iter().enumerate().any(|(i, other)| {
        i != self_idx
            && bbox.x2 >= other[0]
            && other[2] >= bbox.x1
            && bbox.y2 >= other[1]
            && other[3] >= bbox.y1
    })
}

// ── Tests ─────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_extremes() {
        let inp = vec![-50.0f32, -10.0, -1.0, 0.0, 1.0, 10.0, 50.0];
        let out = sigmoid(&inp);
        assert!(out[0] < 1e-10);
        assert!(out[1] < 0.001);
        assert!((out[2] - 0.2689).abs() < 0.01);
        assert!((out[3] - 0.5).abs() < 1e-6);
        assert!((out[4] - 0.7311).abs() < 0.01);
        assert!(out[5] > 0.999);
        assert!((out[6] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn sigmoid_range_is_01() {
        let inp: Vec<f32> = (-50..=50).map(|i| i as f32 * 0.2).collect();
        let out = sigmoid(&inp);
        for &v in &out {
            assert!((0.0..=1.0).contains(&v), "sigmoid produced {v}");
        }
    }

    #[test]
    fn cxcywh_to_xyxy_identity() {
        let (x1, y1, x2, y2) = cxcywh_to_xyxy((0.5, 0.5, 1.0, 1.0), 100.0, 200.0);
        assert!((x1 - 0.0).abs() < 1e-4);
        assert!((y1 - 0.0).abs() < 1e-4);
        assert!((x2 - 100.0).abs() < 1e-4);
        assert!((y2 - 200.0).abs() < 1e-4);
    }

    #[test]
    fn cxcywh_to_xyxy_quarter() {
        let (x1, y1, x2, y2) = cxcywh_to_xyxy((0.25, 0.25, 0.5, 0.5), 640.0, 480.0);
        assert!((x1 - 0.0).abs() < 1e-4);
        assert!((y1 - 0.0).abs() < 1e-4);
        assert!((x2 - 320.0).abs() < 1e-4);
        assert!((y2 - 240.0).abs() < 1e-4);
    }

    #[test]
    fn select_topk_per_query_simple() {
        let scores = vec![
            0.9, 0.1, 0.2, 0.01,
            0.3, 0.8, 0.1, 0.02,
            0.1, 0.1, 0.7, 0.03,
        ];
        let result = select_topk_per_query(&scores, 3, 4);
        assert_eq!(result.len(), 3);
        let mut sorted: Vec<_> = result.iter().map(|r| (r.query_idx, r.class, r.score)).collect();
        sorted.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        assert_eq!(sorted[0], (0, 0, 0.9));
        assert_eq!(sorted[1], (1, 1, 0.8));
        assert_eq!(sorted[2], (2, 2, 0.7));
    }

    #[test]
    fn select_topk_per_query_filters_no_object() {
        let scores = vec![
            0.01, 0.01, 0.01, 0.99,
            0.8, 0.1, 0.1, 0.2,
            0.1, 0.1, 0.1, 0.05,
        ];
        let result = select_topk_per_query(&scores, 3, 4);
        let has_class0 = result.iter().any(|r| r.query_idx == 1 && r.class == 0);
        let has_noobj = result.iter().any(|r| r.class >= 3);
        assert!(has_class0, "should keep q1,c0");
        assert!(!has_noobj, "should drop no-object class");
    }

    #[test]
    fn dets_at_correct_stride() {
        let data = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2];
        let (cx, cy, w, h) = dets_at(&data, 3, 1);
        assert_eq!((cx, cy, w, h), (0.5, 0.6, 0.7, 0.8));
    }

    #[test]
    fn select_global_topk_heap() {
        let scores = vec![
            0.9, 0.01,   // q0: class0=0.9 class1=0.01
            0.3, 0.8,    // q1: class0=0.3 class1=0.8
            0.1, 0.7,    // q2: class0=0.1 class1=0.7
        ];
        let result = select_global_topk(&scores, 3, 2, 3);
        assert_eq!(result.len(), 3);
        // Should be top 3 scores across all pairs: 0.9(q0,c0), 0.8(q1,c1), 0.7(q2,c1)
        assert!((result[0].0 - 0.9).abs() < 1e-6);
        assert_eq!(result[0].1, 0);
        assert_eq!(result[0].2, 0);
    }

    #[test]
    fn select_global_topk_respects_max_det() {
        let mut scores = vec![0.0f32; 200]; // 100 queries × 2 classes
        for i in 0..100 {
            scores[i * 2] = i as f32 * 0.01; // class 0
            scores[i * 2 + 1] = 0.0; // class 1
        }
        let result = select_global_topk(&scores, 100, 2, 5);
        assert_eq!(result.len(), 5);
        assert!((result[0].0 - 0.99).abs() < 1e-6);
    }

    #[test]
    fn compute_log_trace_identity() {
        // L = I (identity precision) → Σ = I, trace = 2
        // log_l11=0, l21=0, log_l22=0 → trace = exp(0)+exp(0) = 2
        let log_trace = compute_log_trace(0.0, 0.0, 0.0);
        let trace = log_trace.exp();
        assert!((trace - 2.0).abs() < 0.05, "expected ~2.0, got {trace}");
    }

    #[test]
    fn compute_log_trace_high_precision() {
        // High precision: log_l11=1.0, l21=0, log_l22=1.0
        // l11 = e^1 = 2.718, l22 = e^1 = 2.718
        // 1/l11² = 1/7.389 = 0.135, same for l22
        // trace = 0.135 + 0.135 = 0.271
        let log_trace = compute_log_trace(1.0, 0.0, 1.0);
        let trace = log_trace.exp();
        assert!((trace - 0.27).abs() < 0.01, "expected ~0.271, got {trace}");
    }

    #[test]
    fn trace_fusion_no_keypoints() {
        // All findable logits very negative → sigmoid ≈ 0 → no fusion
        let mut kp_data = vec![0.0f32; 17 * KP_DIM];
        for i in 0..17 {
            kp_data[i * KP_DIM + 2] = -100.0; // findable_logit ≈ -100 → sigmoid ≈ 0
        }
        let mut buf = TraceFusionBuf::new();
        let result = buf.compute(0.5, &kp_data, 0, 17);
        assert!((result - 0.5).abs() < 1e-6, "no fusion when findable ≈ 0");
    }

    #[test]
    fn trace_fusion_amplifies() {
        // Keypoints with high findable → score amplified
        let mut kp_data = vec![0.0f32; 17 * KP_DIM];
        for i in 0..17 {
            let off = i * KP_DIM;
            kp_data[off + 2] = 5.0;   // high findable logit → sigmoid ≈ 0.993
            kp_data[off + 4] = 1.0;   // log_l11 = 1.0 (high precision)
            kp_data[off + 5] = 0.0;   // l21 = 0
            kp_data[off + 6] = 1.0;   // log_l22 = 1.0
        }
        let mut buf = TraceFusionBuf::new();
        let result = buf.compute(0.01, &kp_data, 0, 17);
        assert!(result > 0.01, "fusion should amplify score with certain keypoints");
    }

    #[test]
    fn mask_short_circuit_tiny_masks() {
        use crate::mask::wrap_mask_as_single_component;
        use image::{GrayImage, Luma};

        let mut mask = GrayImage::new(10, 10);
        mask.put_pixel(2, 3, Luma([255]));
        mask.put_pixel(8, 7, Luma([255]));

        let components = wrap_mask_as_single_component(&mask);
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].area, 2);
        let (cx, cy) = components[0].crop_offset;
        assert_eq!((cx, cy), (2, 3));
        assert_eq!(components[0].mask.dimensions(), (7, 5));
    }

    #[test]
    fn mask_short_circuit_empty_mask() {
        use crate::mask::wrap_mask_as_single_component;
        use image::GrayImage;

        let mask = GrayImage::new(10, 10);
        assert!(wrap_mask_as_single_component(&mask).is_empty());
    }

    #[test]
    fn keypoint_filter_zeroes_below_threshold() {
        use mana_core::{Dims, NmsParams, Task};

        let num_q = 1;
        let num_c = 2;
        let num_k = 1;
        let kp_padded = num_c * num_k;

        let labels = vec![-10.0f32, 10.0]; // q0,c0 very low, q0,c1 high
        let dets = vec![0.5f32, 0.5, 0.3, 0.3];

        let mut kp = vec![0.0f32; num_q * kp_padded * KP_DIM];
        let off = 1 * num_k * KP_DIM; // class 1
        kp[off + 2] = -100.0;  // findable → 0
        kp[off + 3] = 10.0;    // visible → 1
        kp[off + 4] = 0.0; kp[off + 5] = 0.0; kp[off + 6] = 0.0;

        let mut input = PostprocessInput::for_test(Task::Pose);
        input.kpt_shape = Some((num_k, 4));
        input.keypoint_confidence_threshold = 0.5;
        input.keypoint_visibility_threshold = 0.0;
        input.nms.confidence_threshold = 0.1;
        input.nms.max_det = 1;
        input.names = vec!["no-object".into(), "person".into()].into();

        let (_, kpts) = super::postprocess_detr_pose(
            &labels, &vec![1, num_q, num_c],
            &dets, &vec![1, num_q, 4],
            &kp, &vec![1, num_q, kp_padded, KP_DIM],
            &input,
        );

        let kpts = kpts.unwrap();
        assert_eq!(kpts.len(), 1);
        assert_eq!(kpts.dim_per_kpt, 4);
        assert!((kpts.data[[0, 0]]).abs() < 1e-6, "x should be 0 for filtered kp");
        assert!((kpts.data[[0, 2]]).abs() < 1e-6, "confidence should be 0");
    }
}
