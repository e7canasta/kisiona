use super::exec::frame_filename;
use super::Pipeline;
use crate::metrics as mn;
use crate::traits::{Frame, InferBackend, Postprocessor};
use mana_core::{ManaError, Results};

impl<B: InferBackend, P: Postprocessor> Pipeline<B, P> {
    /// Enable async output: subsequent `save_output` calls dispatch image
    /// encoding + disk write to a dedicated worker thread, returning
    /// immediately once annotation is done.
    ///
    /// `capacity` bounds the queue depth (back-pressure): the producer
    /// blocks once it's full, so peak memory stays predictable.
    /// Reasonable defaults: 4–16 for live pipelines, larger for batch.
    pub fn enable_async_output(&mut self, capacity: usize) {
        self.output_sink = Some(crate::sink::AsyncOutputSink::start(capacity));
    }

    /// Wait for any pending async writes to drain. Idempotent.
    /// Called automatically when the pipeline is dropped.
    pub fn flush_output(&mut self) {
        if let Some(mut sink) = self.output_sink.take() {
            sink.flush();
        }
    }

    /// Save annotated frame + JSON to `{dir}/annotated/` and `{dir}/json/`.
    ///
    /// If [`enable_async_output`](Self::enable_async_output) was called,
    /// the disk write runs on a worker thread; this call only blocks on
    /// annotation and the queue back-pressure.
    pub fn save_output(
        &mut self,
        results: &Results,
        frame: &Frame,
        output_dir: &str,
    ) -> Result<(), ManaError> {
        let base = std::path::Path::new(output_dir);
        let img_dir = base.join("annotated");
        let json_dir = base.join("json");
        std::fs::create_dir_all(&img_dir)
            .map_err(|e| ManaError::io(format!("mkdir {img_dir:?}: {e}")))?;
        std::fs::create_dir_all(&json_dir)
            .map_err(|e| ManaError::io(format!("mkdir {json_dir:?}: {e}")))?;

        let source_id = frame.meta.source_id.as_deref();
        let name = frame_filename(&frame.meta.path, frame.meta.index as usize);
        let mut img = (*frame.image).clone();
        let t_ann = std::time::Instant::now();
        self.annotator.draw(&mut img, results);
        mn::stage_ms(
            mn::stage::ANNOTATE,
            t_ann.elapsed().as_secs_f64() * 1000.0,
            source_id,
        );

        let stem = std::path::Path::new(&name)
            .file_stem()
            .unwrap_or(std::ffi::OsStr::new("output"))
            .to_os_string();
        let metadata = self.infer_backend.metadata();
        let precision = if self.infer_cfg.resolve_half(metadata) {
            "FP16"
        } else {
            "FP32"
        };
        let json = mana_core::build_annotation_json(
            results,
            metadata.task.as_str(),
            &metadata.model_name,
            "openvino",
            precision,
        );

        let image_path = img_dir.join(&name);
        let json_path = json_dir.join(&stem).with_extension("json");

        if let Some(sink) = self.output_sink.as_ref() {
            sink.submit(crate::sink::OutputJob {
                image: img,
                image_path,
                json,
                json_path,
                source_id: source_id.map(mana_core::SourceId::new),
            })?;
            return Ok(());
        }

        let t_save = std::time::Instant::now();
        img.save(&image_path).map_err(|e| {
            mn::stage_error(mn::stage::SAVE);
            ManaError::io(format!("save annotated: {e}"))
        })?;
        std::fs::write(&json_path, &json).map_err(|e| {
            mn::stage_error(mn::stage::SAVE);
            ManaError::io(format!("save json: {e}"))
        })?;
        mn::stage_ms(
            mn::stage::SAVE,
            t_save.elapsed().as_secs_f64() * 1000.0,
            source_id,
        );

        Ok(())
    }

    /// Build a JSON annotation string for a single result.
    #[must_use]
    pub fn build_json(&self, results: &Results) -> String {
        let m = self.infer_backend.metadata();
        let precision = if m.half { "FP16" } else { "FP32" };
        mana_core::build_annotation_json(
            results,
            m.task.as_str(),
            &m.model_name,
            "openvino",
            precision,
        )
    }
}
