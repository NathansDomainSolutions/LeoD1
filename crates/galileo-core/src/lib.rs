#![forbid(unsafe_code)]
// Plain index loops mirror the equations; keep them readable.
#![allow(clippy::needless_range_loop)]
#![deny(missing_docs)]
//! # galileo-core
//!
//! The Delacroix Hebbian core with the text taken out: neurons that fire
//! together wire together, and meaning is the geometry of those links in a
//! non-Euclidean Galileo space (Woelfel & Fink 1980). Raw data reaches it
//! only through a [`sensor::Sensor`], so the same manifold serves 1D
//! waveforms, 2D patches and 3D voxels.
//!
//! | Piece | Module |
//! |---|---|
//! | Sensor interface (encode / decode) | [`sensor`] |
//! | Tent-kernel Hebbian links, single pass | [`hebb`] |
//! | Huey diagonal, triangle rule, full-signature Torgerson space | [`space`] |
//! | Phase channel (START anchor, agreeing pairs) | [`phase`] |
//! | Spreading activation (readout cut-off 0.005) | [`activation`] |
//! | Training and phase agreement | [`manifold`] |
//! | Criterion-pair ruler, ATYPICAL flag | [`criterion`] |
//!
//! Deterministic: no randomness, no back-propagation, no pretrained data,
//! no divisive normalisation.

pub mod accel;
pub mod activation;
pub mod config;
pub mod criterion;
pub mod hebb;
pub mod manifold;
pub mod mat;
pub mod phase;
pub mod sensor;
pub mod space;

pub use config::Config;
pub use criterion::{Atypical, CriterionPair, Readout, Verdict};
pub use manifold::{Manifold, Sample};
pub use sensor::{Encoding, Event, Sensor, Token};
