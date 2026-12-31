//! Dependency-free implementation of the Galaxy10 fiducial classifier.
mod angles;
mod pitch;
pub use pitch::*;
mod arms;
mod bridge;
mod classes;
mod features;
mod image;
mod math;
mod model;
mod structure;
pub use classes::{Classifier, Prediction, TREE};
pub use model::*;
mod trace;
pub use trace::Trace;
