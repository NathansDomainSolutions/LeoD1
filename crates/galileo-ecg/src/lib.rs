#![forbid(unsafe_code)]
#![deny(missing_docs)]
//! # galileo-ecg
//!
//! The 1D physiological front-end for `galileo-core`: a Haar
//! [`sensor::Wavelet1DSensor`], a synthetic ECG generator with injectable
//! anomalies ([`synth`]), a MIT-BIH loader ([`wfdb`]), the N = 1
//! personalisation test ([`eval`]) and its run on real records ([`mitdb`]).

pub mod eval;
pub mod mitdb;
pub mod sensor;
pub mod synth;
pub mod wavelet;
pub mod wfdb;

pub use sensor::Wavelet1DSensor;
