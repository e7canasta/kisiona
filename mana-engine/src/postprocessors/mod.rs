//! Postprocessor implementations.

use crate::registry;
use crate::traits::Postprocessor;
use mana_core::Results;
use mana_postprocess::PostprocessInput;

/// Default postprocessor that delegates to [`mana_postprocess::postprocess`].
pub struct DefaultPostprocessor;

impl Postprocessor for DefaultPostprocessor {
    fn process(&self, input: PostprocessInput) -> Results {
        mana_postprocess::postprocess(input)
    }
}

fn register_default() {
    registry::postprocessors().register("default", |_config| {
        Ok(Box::new(DefaultPostprocessor) as Box<dyn Postprocessor>)
    });
    registry::postprocessors().register("yolo", |_config| {
        Ok(Box::new(DefaultPostprocessor) as Box<dyn Postprocessor>)
    });
    registry::postprocessors().register("detr", |_config| {
        Ok(Box::new(DefaultPostprocessor) as Box<dyn Postprocessor>)
    });
}

/// Register all compiled-in postprocessors.
pub fn register_all() {
    register_default();
}
