//! Every tunable of the manifold, in one validated [`Config`].
//!
//! Defaults are the values validated on the Delacroix language model
//! (SPEC.md §7–§8): tent radius 3, learning rate 0.005, the 0.005 activation
//! readout cut-off, phase reach 8 with 8 colors. An invalid configuration is
//! reported as a [`ConfigError`]; nothing here panics.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The single configuration of the manifold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Radius `R` of the tent kernel that wires the links: events `g < R`
    /// apart (in the sensor's grid units) wire with weight `1 − g / R`.
    pub link_radius: usize,
    /// Hebbian increment.
    pub learning_rate: f64,
    /// Activation lost per spreading cycle.
    pub decay: f64,
    /// Spreading-activation cycles at readout time.
    pub cycles: usize,
    /// Number of competition winners.
    pub top_k: usize,
    /// Losers keep `1 - inhibition` of their activation.
    pub inhibition: f64,
    /// Readout cut-off: a concept whose activation is not above this does
    /// not take part in the readout.
    pub activation_threshold: f64,
    /// The Galileo distance unit (a fixed constant, not a normalisation).
    pub criterion_distance: f64,
    /// Relative zero for eigenvalues (reporting and triangle tolerance only).
    pub eigen_tolerance: f64,
    /// Phase channel: weight of a vote `g` slots back is `order_decay^(g−1)`.
    pub order_decay: f64,
    /// Phase channel: the farthest gap, in slots, a phase link spans.
    pub phase_reach: usize,
    /// Phase channel: phase frequencies ("colors") per link.
    pub phase_colors: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            link_radius: 3,
            learning_rate: 0.005,
            decay: 0.2,
            cycles: 4,
            top_k: 8,
            inhibition: 0.85,
            activation_threshold: 0.005,
            criterion_distance: 100.0,
            eigen_tolerance: 1e-9,
            order_decay: 0.5,
            phase_reach: 8,
            phase_colors: 8,
        }
    }
}

/// Why a [`Config`] was rejected.
#[derive(Debug, Error, PartialEq)]
pub enum ConfigError {
    /// A count that must be a positive integer was zero.
    #[error("`{0}` must be a positive integer")]
    NotPositiveCount(&'static str),
    /// A rate fell outside `[0, 1]`.
    #[error("`{0}` must lie in [0, 1], got {1}")]
    RateOutOfRange(&'static str, f64),
    /// A value was not strictly positive and finite.
    #[error("`{0}` must be positive and finite, got {1}")]
    NotPositive(&'static str, f64),
}

impl Config {
    /// Check every field; returns the first problem found.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (name, value) in [
            ("link_radius", self.link_radius),
            ("cycles", self.cycles),
            ("top_k", self.top_k),
            ("phase_reach", self.phase_reach),
            ("phase_colors", self.phase_colors),
        ] {
            if value == 0 {
                return Err(ConfigError::NotPositiveCount(name));
            }
        }
        for (name, value) in [
            ("decay", self.decay),
            ("learning_rate", self.learning_rate),
            ("inhibition", self.inhibition),
            ("activation_threshold", self.activation_threshold),
            ("order_decay", self.order_decay),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(ConfigError::RateOutOfRange(name, value));
            }
        }
        for (name, value) in [("criterion_distance", self.criterion_distance), ("eigen_tolerance", self.eigen_tolerance)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(ConfigError::NotPositive(name, value));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_valid_and_keeps_the_validated_constants() {
        let c = Config::default();
        assert_eq!(c.validate(), Ok(()));
        assert_eq!((c.link_radius, c.activation_threshold), (3, 0.005));
    }

    #[test]
    fn invalid_values_are_errors() {
        let c = Config { top_k: 0, ..Config::default() };
        assert_eq!(c.validate(), Err(ConfigError::NotPositiveCount("top_k")));
        let c = Config { decay: 1.5, ..Config::default() };
        assert!(matches!(c.validate(), Err(ConfigError::RateOutOfRange("decay", _))));
        let c = Config { criterion_distance: 0.0, ..Config::default() };
        assert!(matches!(c.validate(), Err(ConfigError::NotPositive("criterion_distance", _))));
    }
}
