#![warn(missing_docs)]

//! Lightweight image utilities for segmentation mask processing.
//!
//! Provides contour extraction from binary masks, multi-component extraction,
//! and polygon simplification (Douglas-Peucker).  Intended for YOLO
//! segmentation postprocessing.
//!
//! # Design
//!
//! Only depends on the `image` crate.  No `num`, `nalgebra`, or other heavy
//! dependencies.  Contour extraction uses Moore-Neighbor boundary tracing;
//! polygon approximation uses the standard Ramer-Douglas-Peucker algorithm.

pub mod contour;
pub mod geometry;
pub mod mask;

pub use contour::{find_contours, find_contours_buffered};
pub use geometry::{approximate_polygon_dp, arc_length};
pub use mask::{
    all_connected_components, count_foreground, largest_connected_component, rasterize_polygon,
    ConnectedComponent,
};
