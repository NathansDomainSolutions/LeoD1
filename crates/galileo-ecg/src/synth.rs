//! A clean synthetic ECG for fast, offline tests.
//!
//! Each beat window is a sum of Gaussian waves (P, Q, R, S, T; the
//! McSharry-style dynamical model reduced to its waveform), R-aligned at a
//! fixed sample, with beat-to-beat jitter in amplitudes and timing, a slow
//! baseline wander and white noise. A [`Patient`] fixes the person's own
//! morphology from a seed, so a model trained on one patient is an N = 1
//! personalised model.
//!
//! Anomalies are injected into the same random draws as a normal twin, so
//! the samples where an anomaly changes the waveform (the ground-truth
//! region) are known exactly.
//!
//! Everything is deterministic given the seed.

use std::ops::Range;

/// Sampling rate, Hz.
pub const FS: f64 = 250.0;
/// Window length in samples.
pub const LEN: usize = 256;
/// Sample of the R peak in the window.
pub const R_AT: usize = 100;

/// What a beat window holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// Normal sinus beat.
    Normal,
    /// Premature ventricular contraction: no P wave, wide bizarre QRS,
    /// inverted T.
    Pvc,
    /// A dropped beat: the P wave conducts nothing (no QRS, no T).
    Missed,
    /// ST-segment elevation.
    StElevation,
    /// An unseen artifact: a 62.5 Hz square-wave burst (electrode / device
    /// interference) on an otherwise normal beat. Never shown in training.
    Novel,
}

impl Kind {
    /// All kinds, in report order.
    pub const ALL: [Kind; 5] = [Kind::Normal, Kind::Pvc, Kind::Missed, Kind::StElevation, Kind::Novel];

    /// Short name.
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Normal => "normal",
            Kind::Pvc => "PVC",
            Kind::Missed => "missed beat",
            Kind::StElevation => "ST elevation",
            Kind::Novel => "novel artifact",
        }
    }
}

/// One generated beat window.
#[derive(Clone, Debug, PartialEq)]
pub struct Beat {
    /// The waveform, mV, `LEN` samples.
    pub signal: Vec<f64>,
    /// What it is.
    pub kind: Kind,
    /// Samples where the anomaly changes the noise-free waveform by more
    /// than 0.03 mV (first to last); `None` for normal beats.
    pub truth: Option<Range<usize>>,
}

/// A deterministic random stream (xorshift64*), Box–Muller normals.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Seeded stream (seed 0 is remapped).
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal.
    pub fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// One Gaussian wave: time from R (s), amplitude (mV), width σ (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wave {
    /// Centre, seconds from the R peak.
    pub t: f64,
    /// Peak amplitude, mV.
    pub a: f64,
    /// Width σ, seconds.
    pub s: f64,
}

/// A patient: their own P, Q, R, S, T and noise level.
#[derive(Clone, Debug, PartialEq)]
pub struct Patient {
    /// P, Q, R, S, T.
    pub waves: [Wave; 5],
    /// White-noise σ, mV.
    pub noise: f64,
    /// Baseline-wander amplitude, mV.
    pub wander: f64,
}

impl Patient {
    /// A patient whose morphology is drawn (once) from `seed`.
    pub fn new(seed: u64) -> Patient {
        let mut r = Rng::new(seed ^ 0xC0FF_EE00);
        let mut v = |x: f64, rel: f64| x * (1.0 + rel * r.normal());
        let waves = [
            Wave { t: v(-0.18, 0.05), a: v(0.15, 0.15), s: v(0.022, 0.1) },
            Wave { t: v(-0.028, 0.05), a: v(-0.10, 0.2), s: v(0.008, 0.1) },
            Wave { t: 0.0, a: v(1.10, 0.15), s: v(0.009, 0.1) },
            Wave { t: v(0.028, 0.05), a: v(-0.22, 0.2), s: v(0.009, 0.1) },
            Wave { t: v(0.26, 0.05), a: v(0.32, 0.15), s: v(0.045, 0.1) },
        ];
        Patient { waves, noise: 0.012, wander: 0.04 }
    }

    /// One beat of `kind`, drawn from `rng`.
    pub fn beat(&self, rng: &mut Rng, kind: Kind) -> Beat {
        // The draws every kind shares (so a twin is the same beat, normal).
        let mut waves = self.waves;
        for w in waves.iter_mut() {
            w.a *= 1.0 + 0.04 * rng.normal();
            if w.t != 0.0 {
                w.t += 0.004 * rng.normal();
            }
        }
        let phase = std::f64::consts::TAU * rng.uniform();
        let offset = 0.02 * rng.normal();
        let shift = (rng.uniform() * 3.0).floor() - 1.0; // R detection jitter: −1, 0, +1 sample
        let noise: Vec<f64> = (0..LEN).map(|_| self.noise * rng.normal()).collect();
        let burst_at = 20 + (rng.uniform() * 180.0) as usize;

        let t = |i: usize| (i as f64 - R_AT as f64 - shift) / FS;
        let gauss = |w: &Wave, i: usize| w.a * (-(t(i) - w.t).powi(2) / (2.0 * w.s * w.s)).exp();
        let clean = |ws: &[Wave], extra: &dyn Fn(usize) -> f64| -> Vec<f64> {
            (0..LEN).map(|i| ws.iter().map(|w| gauss(w, i)).sum::<f64>() + extra(i)).collect()
        };
        let none = |_: usize| 0.0;
        let normal = clean(&waves, &none);
        let [p, _q, r, _s, tw] = waves;
        let anomalous = match kind {
            Kind::Normal => normal.clone(),
            Kind::Pvc => {
                let wide = [
                    Wave { t: 0.01, a: r.a * 1.4, s: 0.028 },
                    Wave { t: 0.075, a: -0.45, s: 0.03 },
                    Wave { t: tw.t + 0.06, a: -1.2 * tw.a, s: 0.06 },
                ];
                clean(&wide, &none)
            }
            Kind::Missed => clean(&[p], &none),
            Kind::StElevation => {
                let plateau = |i: usize| {
                    let (a, b, edge) = (0.05, tw.t - 0.04, 0.015);
                    let x = t(i);
                    let up = ((x - a) / edge).clamp(0.0, 1.0);
                    let down = ((b + edge - x) / edge).clamp(0.0, 1.0);
                    let smooth = |u: f64| 0.5 - 0.5 * (std::f64::consts::PI * u).cos();
                    0.22 * smooth(up) * smooth(down)
                };
                clean(&waves, &plateau)
            }
            Kind::Novel => {
                let burst = |i: usize| {
                    if (burst_at..burst_at + 25).contains(&i) {
                        if (i - burst_at) % 4 < 2 { 0.5 } else { -0.5 }
                    } else {
                        0.0
                    }
                };
                clean(&waves, &burst)
            }
        };
        let changed: Vec<usize> = (0..LEN).filter(|&i| (anomalous[i] - normal[i]).abs() > 0.03).collect();
        let truth = (kind != Kind::Normal).then(|| changed[0]..changed[changed.len() - 1] + 1);
        let signal = (0..LEN)
            .map(|i| {
                let secs = i as f64 / FS;
                anomalous[i] + noise[i] + offset + self.wander * (std::f64::consts::TAU * 0.3 * secs + phase).sin()
            })
            .collect();
        Beat { signal, kind, truth }
    }

    /// `count` beats of `kind`.
    pub fn beats(&self, rng: &mut Rng, kind: Kind, count: usize) -> Vec<Beat> {
        (0..count).map(|_| self.beat(rng, kind)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beats_are_deterministic_and_r_aligned() {
        let p = Patient::new(7);
        let (a, b) = (p.beat(&mut Rng::new(1), Kind::Normal), p.beat(&mut Rng::new(1), Kind::Normal));
        assert_eq!(a, b);
        let peak = (0..LEN).fold(0, |m, i| if a.signal[i] > a.signal[m] { i } else { m });
        assert!((R_AT - 2..=R_AT + 2).contains(&peak), "{peak}");
        assert!(a.truth.is_none());
    }

    #[test]
    fn every_anomaly_has_a_ground_truth_region() {
        let p = Patient::new(7);
        let mut r = Rng::new(3);
        for kind in [Kind::Pvc, Kind::Missed, Kind::StElevation, Kind::Novel] {
            let b = p.beat(&mut r, kind);
            let t = b.truth.clone().unwrap();
            assert!(t.start < t.end && t.end <= LEN, "{kind:?} {t:?}");
        }
        let st = p.beat(&mut Rng::new(4), Kind::StElevation).truth.unwrap();
        assert!(st.start > R_AT && st.end < R_AT + 80, "ST region after the QRS: {st:?}");
    }
}
