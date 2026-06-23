//! Annotator implementations.

use crate::registry;
use crate::traits::Annotator;
use image::DynamicImage;
use mana_core::Results;

impl Annotator for mana_viz::Annotator {
    fn draw(&mut self, image: &mut DynamicImage, results: &Results) {
        self.draw_results(image, results, None);
    }
    fn set_draw_polygons(&mut self, enabled: bool) {
        self.set_draw_polygons(enabled);
    }
}

fn register_default() {
    registry::annotators().register("default", |_config| {
        Ok(Box::new(mana_viz::Annotator::new()) as Box<dyn Annotator>)
    });
}

/// Register all compiled-in annotators.
pub fn register_all() {
    register_default();
}
