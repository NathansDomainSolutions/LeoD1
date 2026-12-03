//! The bidirectional sensor interface: the only place that knows what the
//! raw data is.
//!
//! A [`Sensor`] turns raw data (a 1D waveform, a 2D image, a 3D volume) into
//! discrete [`Event`]s by a fixed, deterministic forward transform with no
//! training, and maps per-event weights back onto the raw input with the
//! inverse transform ([`Sensor::decode`]), so whatever lights up in the
//! manifold can be shown on the input it came from.
//!
//! The manifold sees only events: a token id (a neuron), a position on the
//! sensor's grid (for the tent kernel) and a scan slot (for the phase
//! channel). It never knows whether the tokens came from time samples,
//! patches or voxels.

use serde::{Deserialize, Serialize};

/// A neuron id. Sensor tokens are `0..Sensor::vocabulary()`; the manifold
/// puts its own concepts (criterion anchors, `START`) after them.
pub type Token = u32;

/// One token firing at one place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Event {
    /// Which neuron fires.
    pub token: Token,
    /// Where it fires on the sensor's grid, in grid units (1D uses `pos[0]`;
    /// 2D `pos[0..2]`; 3D all three). The tent kernel uses the Euclidean
    /// distance between positions.
    pub pos: [i32; 3],
    /// Its slot in the sensor's scan order (time for 1D, raster order for
    /// 2D/3D), counted from 1; slot 0 is the `START` anchor of the phase
    /// channel. Several events may share a slot.
    pub slot: u32,
}

impl Event {
    /// Euclidean grid distance to another event.
    pub fn gap(&self, other: &Event) -> f64 {
        let d: i64 = (0..3).map(|k| (self.pos[k] as i64 - other.pos[k] as i64).pow(2)).sum();
        (d as f64).sqrt()
    }
}

/// What a sensor's forward transform produced: the events, and for each
/// event the transform coefficient it stands for, so the inverse transform
/// can project per-event weights back onto the raw input.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Encoding {
    /// The events, in scan order.
    pub events: Vec<Event>,
    /// `sites[e]`: index of event `e`'s coefficient in the sensor's transform.
    pub sites: Vec<usize>,
    /// Shape of the raw input (1D: `[len]`).
    pub shape: Vec<usize>,
}

/// A deterministic, invertible front-end.
pub trait Sensor {
    /// Raw input (for example `[f64]` for a 1D waveform).
    type Raw: ?Sized;

    /// Number of distinct tokens this sensor can emit (fixed, data-free).
    fn vocabulary(&self) -> usize;

    /// The forward transform: raw data to events. Deterministic and
    /// training-free.
    fn encode(&self, raw: &Self::Raw) -> Encoding;

    /// The inverse transform: each event's quantized coefficient times its
    /// weight, transformed back to the raw domain. All weights 1 reconstruct
    /// the (quantized) input; an indicator on some events shows exactly the
    /// part of the input they stand for.
    fn decode(&self, encoding: &Encoding, weights: &[f64]) -> Vec<f64>;

    /// Tokens that compete for the same place: the phase channel's
    /// "destructive drop" for an event is measured against the best-scoring
    /// token of its rival group (for a wavelet sensor: same band and
    /// segment, any bin). Default: every token is one group.
    fn rival_group(&self, token: Token) -> u32 {
        let _ = token;
        0
    }

    /// A readable name for a token (for reports).
    fn describe(&self, token: Token) -> String {
        format!("t{token}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_is_euclidean_on_the_grid() {
        let a = Event { token: 0, pos: [0, 0, 0], slot: 1 };
        let b = Event { token: 1, pos: [3, 4, 0], slot: 2 };
        assert_eq!(a.gap(&b), 5.0);
    }
}
