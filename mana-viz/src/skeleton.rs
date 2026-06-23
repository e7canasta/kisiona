//! Re-exports of COCO pose domain constants from `mana-core`.
//!
//! These are the Shared Kernel constants that both evaluation metrics
//! and visualization code consume. Kept as a thin re-export module so
//! existing `use skeleton::*` imports continue to work.

pub use mana_core::COCO_KPT_COLORS as KPT_COLOR_INDICES;
pub use mana_core::COCO_LIMB_COLORS as LIMB_COLOR_INDICES;
pub use mana_core::COCO_SKELETON as SKELETON;
