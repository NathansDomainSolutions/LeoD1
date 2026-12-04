//! [`Wavelet1DSensor`]: a 1D window (one beat) to morphological tokens and
//! back.
//!
//! Forward: a fixed multi-level Haar DWT ([`crate::wavelet`]); every
//! coefficient is quantized with a **fixed** step per band (constants in
//! signal units, chosen once, never taken from the data) into a bin
//! `−B..=B` (clamped at the ends). A token is (band, beat segment, bin): what
//! the waveform does, at which coarse part of the beat. The coefficient's
//! centre sample gives its grid position (`frame` samples per grid unit) and
//! its scan slot (`position + 1`; slot 0 is the beat's `START` anchor).
//!
//! The coarsest approximation band `a_L` carries the window's level and
//! everything below `fs / 2^(L+1)` (about 8 Hz at 250 Hz, L = 4). With
//! `approx: false` it is left out of the token stream (Oscar, December 2026:
//! baseline wander and DC offset made new tokens on real records).
//!
//! Inverse: each event's dequantized coefficient (`bin × step`) times its
//! weight, then the inverse DWT; a band that makes no events contributes
//! zero. With every band kept, all weights 1 reconstruct the window to
//! within half a step per coefficient.

use crate::wavelet::{self, Band};
use galileo_core::sensor::{Encoding, Event, Sensor, Token};

/// The 1D wavelet sensor's fixed parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Wavelet1DSensor {
    /// Window length in samples (a multiple of `2^levels`, of `frame`, and of `segments`).
    pub len: usize,
    /// DWT levels.
    pub levels: usize,
    /// Samples per grid unit / scan slot.
    pub frame: usize,
    /// Coarse segments of the window that tokens are told apart by.
    pub segments: usize,
    /// Bins run `−bins..=bins`.
    pub bins: i32,
    /// Does the coarsest approximation band `a_L` make tokens?
    pub approx: bool,
    /// Fixed quantization step per band: `[a_L, d_L, d_{L−1}, …, d_1]`.
    pub steps: Vec<f64>,
}

impl Default for Wavelet1DSensor {
    /// 256-sample beat windows (≈1 s at 250 Hz), 4 Haar levels, 8-sample
    /// slots (32 ms), 8 segments, bins −20..=20 (±10 clamped record 119's
    /// R waves), `a4` left out of the tokens, steps (mV) 0.5, 0.4, 0.3,
    /// 0.25, 0.25 for a4, d4, d3, d2, d1. Steps this coarse keep the
    /// patient's own beat-to-beat noise inside one bin, so the phase channel
    /// hears morphology, not noise (finer steps: 0.25…0.04 gave the baseline
    /// itself drops as deep as any anomaly).
    fn default() -> Self {
        Wavelet1DSensor { len: 256, levels: 4, frame: 8, segments: 8, bins: 20, approx: false, steps: vec![0.5, 0.4, 0.3, 0.25, 0.25] }
    }
}

impl Wavelet1DSensor {
    /// Band index into `steps`: 0 for `a_L`, then `L − j + 1` for `d_j`.
    fn band_index(&self, band: Band) -> usize {
        match band {
            Band::Approx => 0,
            Band::Detail(j) => self.levels - j + 1,
        }
    }

    fn bands(&self) -> usize {
        self.levels + 1
    }

    fn token(&self, band: usize, segment: usize, bin: i32) -> Token {
        let nb = (2 * self.bins + 1) as usize;
        ((band * self.segments + segment) * nb + (bin + self.bins) as usize) as Token
    }

    /// `(band index, segment, bin)` of a token.
    pub fn parts(&self, token: Token) -> (usize, usize, i32) {
        let nb = (2 * self.bins + 1) as usize;
        let t = token as usize;
        ((t / nb) / self.segments, (t / nb) % self.segments, (t % nb) as i32 - self.bins)
    }

    /// The sample range a slot covers.
    pub fn slot_samples(&self, slot: u32) -> std::ops::Range<usize> {
        let s = slot.saturating_sub(1) as usize * self.frame;
        s..s + self.frame
    }

    /// The part of `raw` the tokens carry: the window with the bands that make
    /// no tokens (`a_L` when `approx` is off) removed, unquantized. What
    /// `decode` with all weights 1 reconstructs, to within quantization.
    pub fn tokenized(&self, raw: &[f64]) -> Vec<f64> {
        let mut c = wavelet::forward(raw, self.levels);
        if !self.approx {
            for (site, k) in c.iter_mut().enumerate() {
                if wavelet::locate(site, self.len, self.levels).0 == Band::Approx {
                    *k = 0.0;
                }
            }
        }
        wavelet::inverse(&c, self.levels)
    }

    /// Number of slots in a window.
    pub fn slots(&self) -> usize {
        self.len / self.frame
    }
}

impl Sensor for Wavelet1DSensor {
    type Raw = [f64];

    fn vocabulary(&self) -> usize {
        self.bands() * self.segments * (2 * self.bins + 1) as usize
    }

    fn encode(&self, raw: &[f64]) -> Encoding {
        assert_eq!(raw.len(), self.len, "window length");
        let c = wavelet::forward(raw, self.levels);
        let seg_len = self.len / self.segments;
        let mut events = Vec::with_capacity(c.len());
        let mut sites = Vec::with_capacity(c.len());
        for (site, &x) in c.iter().enumerate() {
            let (band, range) = wavelet::locate(site, self.len, self.levels);
            if band == Band::Approx && !self.approx {
                continue;
            }
            let b = self.band_index(band);
            let bin = ((x / self.steps[b]).round() as i32).clamp(-self.bins, self.bins);
            let centre = (range.start + range.end) / 2;
            let at = (centre / self.frame) as i32;
            events.push(Event { token: self.token(b, centre / seg_len, bin), pos: [at, 0, 0], slot: at as u32 + 1 });
            sites.push(site);
        }
        // Scan order: by slot, coarse bands first within a slot.
        let mut order: Vec<usize> = (0..events.len()).collect();
        order.sort_by_key(|&e| (events[e].slot, sites[e]));
        Encoding {
            events: order.iter().map(|&e| events[e]).collect(),
            sites: order.iter().map(|&e| sites[e]).collect(),
            shape: vec![self.len],
        }
    }

    fn decode(&self, encoding: &Encoding, weights: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0; self.len];
        for ((e, &site), &w) in encoding.events.iter().zip(&encoding.sites).zip(weights) {
            let (b, _, bin) = self.parts(e.token);
            c[site] = w * bin as f64 * self.steps[b];
        }
        wavelet::inverse(&c, self.levels)
    }

    fn rival_group(&self, token: Token) -> u32 {
        let (b, seg, _) = self.parts(token);
        (b * self.segments + seg) as u32
    }

    fn describe(&self, token: Token) -> String {
        let (b, seg, bin) = self.parts(token);
        let band = if b == 0 { format!("a{}", self.levels) } else { format!("d{}", self.levels + 1 - b) };
        format!("{band}/seg{seg}/{bin:+}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave() -> Vec<f64> {
        (0..256).map(|i| (i as f64 * 0.07).sin() * 0.6 + if (98..103).contains(&i) { 1.0 } else { 0.0 }).collect()
    }

    #[test]
    fn encoding_is_deterministic_and_tokens_are_in_the_vocabulary() {
        let s = Wavelet1DSensor::default();
        let (a, b) = (s.encode(&wave()), s.encode(&wave()));
        assert_eq!(a, b);
        assert_eq!(a.events.len(), 256 - 16, "a4's 16 coefficients make no tokens");
        assert!(a.events.iter().all(|e| s.parts(e.token).0 != 0));
        assert!(a.events.iter().all(|e| (e.token as usize) < s.vocabulary()));
        assert!(a.events.windows(2).all(|w| w[0].slot <= w[1].slot));
        assert_eq!(a.events.iter().map(|e| e.slot).max(), Some(32));
        for t in [0, 17, s.vocabulary() as Token - 1] {
            let (b, seg, bin) = s.parts(t);
            assert_eq!(s.token(b, seg, bin), t);
        }
    }

    #[test]
    fn decode_with_unit_weights_reconstructs_within_quantization() {
        let s = Wavelet1DSensor { bins: 1000, approx: true, ..Wavelet1DSensor::default() };
        let x = wave();
        let enc = s.encode(&x);
        let y = s.decode(&enc, &vec![1.0; enc.events.len()]);
        // Orthonormal inverse: the error energy equals the coefficient
        // quantization error energy, at most Σ (step/2)².
        let err: f64 = x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum();
        let bound: f64 = (0..256).map(|site| {
            let (band, _) = wavelet::locate(site, 256, 4);
            (s.steps[s.band_index(band)] / 2.0).powi(2)
        }).sum();
        assert!(err <= bound, "{err} > {bound}");
    }

    #[test]
    fn decode_of_one_slot_stays_near_that_slot() {
        let s = Wavelet1DSensor::default();
        let enc = s.encode(&wave());
        let w: Vec<f64> = enc.events.iter().map(|e| if e.slot == 13 { 1.0 } else { 0.0 }).collect();
        let y = s.decode(&enc, &w);
        // Slot 13 is samples 96..104; coarse coefficients centred there
        // spread at most to their 16-sample support.
        assert!(y.iter().enumerate().all(|(i, &v)| v == 0.0 || (88..112).contains(&i)));
        assert!(y[96..104].iter().any(|&v| v != 0.0));
    }
}
