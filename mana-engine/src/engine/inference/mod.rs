mod pipeline;
pub(in crate::engine) mod result;

pub(in crate::engine) use result::*;

use mana_core::{BranchResults, Speed};
use mana_postprocess;

pub(super) fn process_branch_job(
    job: super::exec::BranchPostprocessJob,
    crop_rect: Option<mana_core::CropRect>,
) -> BranchResults {
    let inference_shape = job.input.inference_shape;
    let started = std::time::Instant::now();
    let mut results = mana_postprocess::postprocess(job.input);
    let post_ms = started.elapsed().as_secs_f64() * 1000.0;
    results.speed = Speed {
        preprocess_ms: Some(job.pre_ms),
        inference_ms: Some(job.inf_ms),
        postprocess_ms: Some(post_ms),
    };
    results.inference_shape = inference_shape;
    results.crop_rect = crop_rect;
    BranchResults {
        id: job.id,
        task: job.task,
        model_name: job.model_name,
        device: job.device,
        precision: job.precision,
        results: Box::new(results),
    }
}
