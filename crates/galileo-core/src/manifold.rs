//! The manifold: one Hebbian pass over sensor events, the Galileo map of
//! the links, and the phase channel. Sensor-agnostic: it sees only
//! [`Event`]s.
//!
//! Concepts are the sensor's tokens `0..tokens`, then the criterion anchors
//! (`tokens..tokens + anchors`). The phase channel also has a `START`
//! anchor, token `tokens + anchors`, which lives only there (slot 0 of every
//! sample), as in the language model.
//!
//! * **Links.** The tent kernel ([`crate::hebb::train_events`]). A labelled
//!   reference sample fires its anchor at every position of the sample, so
//!   the anchor wires (gap 0, full rate) with everything the sample shows,
//!   exactly as two co-located tokens would.
//! * **Map.** Huey's computed diagonal, the triangle rule × the criterion
//!   unit, global double-centring, one full eigendecomposition, every axis
//!   kept ([`crate::space`]).
//! * **Phase.** Learned from the unlabelled samples only: it is the model of
//!   the subject's own baseline order, against which a new sample's order is
//!   heard ([`Manifold::agreement`]).
//!
//! Nothing is fitted or back-propagated and nothing taken from the data
//! rescales anything.

use crate::config::{Config, ConfigError};
use crate::mat::Mat32;
use crate::phase::Phase;
use crate::sensor::{Event, Token};
use crate::space::{self, Points, RoundTrip, Space, SpaceError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// One training sample: its events, and the anchor it is a labelled
/// reference for (`None`: part of the unlabelled baseline).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    /// The sensor's events.
    pub events: Vec<Event>,
    /// Index into the manifold's anchors, if labelled.
    pub label: Option<usize>,
}

/// Why a manifold could not be built.
#[derive(Debug, Error, PartialEq)]
pub enum ManifoldError {
    /// Bad configuration.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The map could not be computed.
    #[error(transparent)]
    Space(#[from] SpaceError),
    /// A sample's label names no anchor.
    #[error("label {0} names no anchor")]
    BadLabel(usize),
}

/// The numbers every change to the geometry is reported with (SPEC.md §7).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MapReport {
    /// Concepts in the map (tokens + anchors).
    pub concepts: usize,
    /// Positive eigenvalues (real axes).
    pub real_axes: usize,
    /// Negative eigenvalues (imaginary axes).
    pub imaginary_axes: usize,
    /// Exactly zero eigenvalues.
    pub null_axes: usize,
    /// Σ positive / Σ all eigenvalues.
    pub warp: f64,
    /// How well the coordinates on every axis rebuild `d²`.
    pub round_trip: RoundTrip,
}

/// A trained manifold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifold {
    /// The configuration it was trained with.
    pub config: Config,
    /// Sensor vocabulary size.
    pub tokens: usize,
    /// Criterion anchor names, concepts `tokens..tokens + anchors.len()`.
    pub anchors: Vec<String>,
    /// Symmetric links `W` (zero diagonal), `n × n` row-major.
    pub w: Vec<f64>,
    /// Signed squared distances `n × n` (criterion units).
    pub d2: Vec<f64>,
    /// Mean of each row of `d2` (Gower's `r_j`), computed once at training.
    #[serde(default)]
    pub d2_row_means: Vec<f64>,
    /// Huey's squared vector lengths `S_ii` (mass² of each concept).
    pub lengths: Vec<f64>,
    /// The Galileo space.
    pub space: Space,
    /// Coordinates on every axis with the signature.
    pub points: Points,
    /// Grand-mean-centred links for spreading activation.
    pub links: Mat32,
    /// The phase channel (tokens + anchors + START).
    pub phase: Phase,
    /// Geometry report.
    pub report: MapReport,
}

impl Manifold {
    /// Concepts in the map.
    pub fn n(&self) -> usize {
        self.tokens + self.anchors.len()
    }

    /// The concept id of anchor `k`.
    pub fn anchor(&self, k: usize) -> Token {
        (self.tokens + k) as Token
    }

    /// The anchor index called `name`.
    pub fn anchor_named(&self, name: &str) -> Option<usize> {
        self.anchors.iter().position(|a| a == name)
    }

    /// The phase channel's `START` token.
    pub fn start(&self) -> Token {
        self.n() as Token
    }

    /// Train a fresh manifold in a single pass.
    pub fn train(config: Config, tokens: usize, anchors: &[&str], samples: &[Sample]) -> Result<Manifold, ManifoldError> {
        config.validate()?;
        let n = tokens + anchors.len();
        let mut wired: Vec<Vec<Event>> = Vec::with_capacity(samples.len());
        for s in samples {
            let mut events = s.events.clone();
            if let Some(k) = s.label {
                if k >= anchors.len() {
                    return Err(ManifoldError::BadLabel(k));
                }
                // The anchor fires at every position the sample fires at.
                let mut at: Vec<([i32; 3], u32)> = s.events.iter().map(|e| (e.pos, e.slot)).collect();
                at.sort_unstable();
                at.dedup();
                events.extend(at.into_iter().map(|(pos, slot)| Event { token: (tokens + k) as Token, pos, slot }));
            }
            wired.push(events);
        }
        let w = crate::hebb::train_events(wired.iter().map(Vec::as_slice), n, &config);
        let (d2, lengths) = space::squared_distances(&w, n, config.criterion_distance)?;
        let space = Space::from_squared(&d2, n, config.eigen_tolerance)?;
        let d2_row_means = row_means(&d2, n);
        let points = space.points();
        let (real_axes, imaginary_axes, null_axes) = space.spectrum_counts();
        let report =
            MapReport { concepts: n, real_axes, imaginary_axes, null_axes, warp: space.warp(), round_trip: space.round_trip(&d2) };
        let links = space::centred_links(&Mat32::from_vec(n, w.iter().map(|&x| x as f32).collect()).expect("n × n"));
        let baseline = samples.iter().filter(|s| s.label.is_none()).map(|s| s.events.as_slice());
        let phase =
            Phase::learn_events(baseline, n + 1, n as Token, config.phase_reach as u32, config.phase_colors as u32);
        Ok(Manifold {
            config,
            tokens,
            anchors: anchors.iter().map(|a| a.to_string()).collect(),
            w,
            d2,
            d2_row_means,
            lengths,
            space,
            points,
            links,
            phase,
            report,
        })
    }

    /// Phase readout of a sample, slot by slot (index = slot; slot 0 unused).
    /// For each slot, the phase channel scores every token given everything
    /// before it (START in slot 0, the sample's own earlier slots):
    ///
    /// * `agreement[k]`: the score of the tokens that actually fire in slot
    ///   `k`. Where the sample follows the baseline's order the votes add in
    ///   phase and agreeing pairs bind.
    /// * `drop[k]`: for each event, how far its token's score falls below the
    ///   best-scoring token of its rival group (`rival(token)`), summed over
    ///   the slot. Zero where the sample says what the baseline predicts;
    ///   large where the votes for what is there cancel (destructive
    ///   interference) while they resonate for something else.
    ///
    /// Raw scores and differences; nothing is divided.
    pub fn phase_profile(&self, events: &[Event], rival: impl Fn(Token) -> u32) -> PhaseProfile {
        self.phase_profile_with(&self.phase, events, rival)
    }

    /// [`Manifold::phase_profile`] read with another phase channel over the
    /// same concepts (for example one relearned, in a fresh single pass,
    /// from a later window of the subject's own beats).
    pub fn phase_profile_with(&self, phase: &Phase, events: &[Event], rival: impl Fn(Token) -> u32) -> PhaseProfile {
        let last = events.iter().map(|e| e.slot).max().unwrap_or(0) as usize;
        let mut prof = PhaseProfile { agreement: vec![0.0; last + 1], drop: vec![0.0; last + 1] };
        let mut history: Vec<(u32, Token)> = Vec::with_capacity(events.len() + 1);
        history.push((0, self.start()));
        let mut scores = vec![0.0; self.n() + 1];
        let (mut sum, mut sq) = (Vec::with_capacity(scores.len()), Vec::with_capacity(scores.len()));
        let groups: Vec<u32> = (0..self.tokens as Token).map(&rival).collect();
        // The best score per rival group, a flat table reset every slot.
        let mut best = vec![f64::NEG_INFINITY; groups.iter().max().map_or(0, |&g| g as usize + 1)];
        // Sensors emit events in scan order; sort (stably, by slot) only if not.
        let owned: Vec<Event>;
        let sorted: &[Event] = if events.is_sorted_by_key(|e| e.slot) {
            events
        } else {
            let mut v = events.to_vec();
            v.sort_by_key(|e| e.slot);
            owned = v;
            &owned
        };
        let mut i = 0;
        while i < sorted.len() {
            let slot = sorted[i].slot;
            let j = i + sorted[i..].iter().take_while(|e| e.slot == slot).count();
            phase.scores_at_with_scratch(&history, slot, self.config.order_decay, &mut scores, &mut sum, &mut sq);
            best.iter_mut().for_each(|b| *b = f64::NEG_INFINITY);
            for (t, &g) in groups.iter().enumerate() {
                let b = &mut best[g as usize];
                *b = b.max(scores[t]);
            }
            for e in &sorted[i..j] {
                let s = scores.get(e.token as usize).copied().unwrap_or(0.0);
                prof.agreement[slot as usize] += s;
                let top = groups.get(e.token as usize).map_or(s, |&g| best[g as usize]);
                prof.drop[slot as usize] += (top - s).max(0.0);
            }
            history.extend(sorted[i..j].iter().map(|e| (e.slot, e.token)));
            i = j;
        }
        prof
    }
}

/// Mean of each row of an `n × n` matrix, summed left to right.
pub fn row_means(d2: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|j| d2[j * n..(j + 1) * n].iter().sum::<f64>() / n as f64).collect()
}

/// See [`Manifold::phase_profile`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseProfile {
    /// Score of what fires, per slot.
    pub agreement: Vec<f64>,
    /// Shortfall below the best rival, per slot.
    pub drop: Vec<f64>,
}

impl PhaseProfile {
    /// Per slot, the largest value a set of profiles reached (for example
    /// the baseline's drops: a ceiling above which a slot breaks the
    /// subject's own order).
    pub fn ceiling<'a>(values: impl IntoIterator<Item = &'a [f64]>) -> Vec<f64> {
        let mut top: Vec<f64> = Vec::new();
        for v in values {
            if top.len() < v.len() {
                top.resize(v.len(), f64::NEG_INFINITY);
            }
            for (t, &x) in top.iter_mut().zip(v) {
                *t = t.max(x);
            }
        }
        top
    }

    /// Rank-order ceiling: per slot, the `k`-th largest value the profiles
    /// reached (`k = 1` is [`PhaseProfile::ceiling`]). A pure order
    /// statistic: nothing is divided or rescaled. A single outlier among the
    /// profiles cannot raise it while `k > 1`. With fewer than `k` values in
    /// a slot, the smallest of them is used.
    pub fn ceiling_rank<'a>(values: impl IntoIterator<Item = &'a [f64]>, k: usize) -> Vec<f64> {
        let k = k.max(1);
        // Per slot, the k largest so far, in descending order.
        let mut top: Vec<Vec<f64>> = Vec::new();
        for v in values {
            if top.len() < v.len() {
                top.resize_with(v.len(), || Vec::with_capacity(k + 1));
            }
            for (t, &x) in top.iter_mut().zip(v) {
                if t.len() < k || x > t[t.len() - 1] {
                    let at = t.partition_point(|&y| y >= x);
                    t.insert(at, x);
                    t.truncate(k);
                }
            }
        }
        top.into_iter().map(|t| t.last().copied().unwrap_or(f64::NEG_INFINITY)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(tokens: &[Token]) -> Vec<Event> {
        tokens.iter().enumerate().map(|(p, &t)| Event { token: t, pos: [p as i32, 0, 0], slot: p as u32 + 1 }).collect()
    }

    #[test]
    fn anchors_wire_with_their_references_and_the_map_round_trips() {
        let mut samples: Vec<Sample> = (0..6).map(|_| Sample { events: line(&[0, 1, 2, 3]), label: None }).collect();
        samples.push(Sample { events: line(&[0, 1, 2, 3]), label: Some(0) });
        samples.push(Sample { events: line(&[0, 4, 5, 3]), label: Some(1) });
        let m = Manifold::train(Config::default(), 6, &["A", "B"], &samples).unwrap();
        let (a, b) = (m.anchor(0) as usize, m.anchor(1) as usize);
        let n = m.n();
        assert!(m.w[a * n + 1] > 0.0 && m.w[a * n + 4] == 0.0);
        assert!(m.w[b * n + 4] > 0.0 && m.w[b * n + 1] == 0.0);
        assert!(m.report.round_trip.passes(), "{:?}", m.report.round_trip);
        assert_eq!(m.report.real_axes + m.report.imaginary_axes + m.report.null_axes, n);
    }

    /// The phase readout as first written (a hash map of group bests, fresh
    /// buffers and a rotation recomputed for every vote): the optimised
    /// [`Manifold::phase_profile`] must match it bit for bit.
    fn reference_profile(m: &Manifold, events: &[Event], rival: impl Fn(Token) -> u32) -> PhaseProfile {
        let p = &m.phase;
        let last = events.iter().map(|e| e.slot).max().unwrap_or(0) as usize;
        let mut prof = PhaseProfile { agreement: vec![0.0; last + 1], drop: vec![0.0; last + 1] };
        let mut history: Vec<(u32, Token)> = vec![(0, m.start())];
        let mut scores = vec![0.0; m.n() + 1];
        let groups: Vec<u32> = (0..m.tokens as Token).map(&rival).collect();
        let mut sorted: Vec<&Event> = events.iter().collect();
        sorted.sort_by_key(|e| e.slot);
        let theta = |k: u32, g: u32| std::f64::consts::PI * k as f64 * g as f64 / p.reach.max(1) as f64;
        let mut i = 0;
        while i < sorted.len() {
            let slot = sorted[i].slot;
            let j = i + sorted[i..].iter().take_while(|e| e.slot == slot).count();
            scores.iter_mut().for_each(|x| *x = 0.0);
            let c = p.colors as usize;
            let (mut sum, mut sq) = (vec![0.0f64; scores.len()], vec![0.0f64; scores.len()]);
            for &(hs, a) in &history {
                let a = a as usize;
                if hs >= slot || slot - hs > p.reach || a + 1 >= p.start.len() {
                    continue;
                }
                let gap = slot - hs;
                let weight = m.config.order_decay.powi(gap as i32 - 1);
                let back: Vec<(f64, f64)> = (0..p.colors).map(|k| (theta(k, gap).cos(), theta(k, gap).sin())).collect();
                for k in p.start[a] as usize..p.start[a + 1] as usize {
                    let z = &p.z[k * 2 * c..(k + 1) * 2 * c];
                    let vote: f64 = back.iter().enumerate().map(|(q, &(cos, sin))| z[2 * q] as f64 * cos + z[2 * q + 1] as f64 * sin).sum();
                    let t = p.target[k] as usize;
                    if t < scores.len() {
                        let v = weight * vote;
                        sum[t] += v;
                        sq[t] += v * v;
                    }
                }
            }
            for t in 0..scores.len() {
                scores[t] = sum[t] + (sum[t] * sum[t] - sq[t]) / 2.0;
            }
            let mut best: rustc_hash::FxHashMap<u32, f64> = rustc_hash::FxHashMap::default();
            for (t, &g) in groups.iter().enumerate() {
                let b = best.entry(g).or_insert(f64::NEG_INFINITY);
                *b = b.max(scores[t]);
            }
            for e in &sorted[i..j] {
                let s = scores.get(e.token as usize).copied().unwrap_or(0.0);
                prof.agreement[slot as usize] += s;
                let top = groups.get(e.token as usize).and_then(|g| best.get(g)).copied().unwrap_or(s);
                prof.drop[slot as usize] += (top - s).max(0.0);
            }
            history.extend(sorted[i..j].iter().map(|e| (e.slot, e.token)));
            i = j;
        }
        prof
    }

    #[test]
    fn the_optimised_phase_profile_is_bit_identical_to_the_reference() {
        // Several events per slot, several rival groups, and unsorted input.
        let ev = |token, slot: u32| Event { token, pos: [slot as i32, 0, 0], slot };
        let sample = |shift: u32| -> Vec<Event> {
            (1..=14u32).flat_map(|s| [ev((s * 3 + shift) % 12, s), ev((s * 5 + 1) % 12, s)]).collect()
        };
        let samples: Vec<Sample> = (0..9).map(|k| Sample { events: sample(k % 3), label: None }).collect();
        let m = Manifold::train(Config::default(), 12, &["A", "B"], &samples).unwrap();
        let rival = |t: Token| t % 4;
        for probe in [sample(0), sample(1), sample(7), { let mut v = sample(2); v.reverse(); v }] {
            let (a, b) = (m.phase_profile(&probe, rival), reference_profile(&m, &probe, rival));
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.agreement), bits(&b.agreement));
            assert_eq!(bits(&a.drop), bits(&b.drop));
        }
        assert_eq!(m.d2_row_means, row_means(&m.d2, m.n()));
    }

    #[test]
    fn the_baseline_order_agrees_and_a_changed_order_drops() {
        let samples: Vec<Sample> = (0..10).map(|_| Sample { events: line(&[0, 1, 2, 3, 4]), label: None }).collect();
        let m = Manifold::train(Config::default(), 5, &["A", "B"], &samples).unwrap();
        let same = m.phase_profile(&line(&[0, 1, 2, 3, 4]), |_| 0);
        let swapped = m.phase_profile(&line(&[0, 1, 3, 2, 4]), |_| 0);
        assert!(same.agreement[1..].iter().all(|&x| x > 0.0));
        assert!(same.drop.iter().all(|&x| x == 0.0), "the baseline says what it predicts: {:?}", same.drop);
        assert_eq!(same.agreement[1..3], swapped.agreement[1..3], "identical up to the swap");
        assert!(swapped.agreement[3] < same.agreement[3] && swapped.agreement[4] < same.agreement[4]);
        assert!(swapped.drop[3] > 0.0 && swapped.drop[4] > 0.0, "{:?}", swapped.drop);
        assert_eq!(PhaseProfile::ceiling([same.drop.as_slice(), swapped.drop.as_slice()]), swapped.drop);
    }

    #[test]
    fn the_rank_ceiling_is_an_order_statistic() {
        let rows: Vec<Vec<f64>> = vec![vec![0.0, 5.0, 1.0], vec![0.0, 9.0], vec![0.0, 1.0, 7.0], vec![0.0, 3.0, 2.0]];
        let it = || rows.iter().map(Vec::as_slice);
        assert_eq!(PhaseProfile::ceiling_rank(it(), 1), PhaseProfile::ceiling(it()));
        assert_eq!(PhaseProfile::ceiling_rank(it(), 2), vec![0.0, 5.0, 2.0]);
        assert_eq!(PhaseProfile::ceiling_rank(it(), 3), vec![0.0, 3.0, 1.0]);
        assert_eq!(PhaseProfile::ceiling_rank(it(), 9), vec![0.0, 1.0, 1.0], "fewer than k: the smallest");
        // One outlier cannot lift a k = 2 ceiling.
        let mut spiked = rows.clone();
        spiked.push(vec![0.0, 1e12, 0.0]);
        assert_eq!(PhaseProfile::ceiling_rank(spiked.iter().map(Vec::as_slice), 2)[1], 9.0);
    }
}
