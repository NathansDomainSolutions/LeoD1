//! The N = 1 pipeline on a real MIT-BIH record.
//!
//! One pass on the record's first `baseline` normal (`N`) beats, unlabelled:
//! the patient's own baseline. Every later beat annotation is then read by
//! the phase channel (the primary verdict, as in [`crate::eval`]): `ANOMALY`
//! if any slot's destructive drop exceeds the most the baseline itself
//! reached there, otherwise `NORMAL_SINUS`. The cardiologists' labels are
//! used only to score the verdicts.
//!
//! Beat windows are R-aligned on the annotation sample, resampled from the
//! record's rate to the sensor's 250 Hz, in the header's millivolts. No
//! filtering, no baseline removal, no amplitude scaling: what the sensor
//! sees is the raw lead.
//!
//! [`Options`] add three measured refinements, each strictly causal and
//! free of any data-derived scaling:
//!
//! * **Rank-order ceiling** ([`Options::rank`]): the `k`-th largest baseline
//!   drop per slot instead of the largest, so one outlier beat cannot blind
//!   a slot.
//! * **RR-interval token** ([`Options::rr`]): the time since the previous
//!   annotated R peak, quantised in fixed 40 ms bins, fires in slot 1 so the
//!   phase channel hears prematurity directly.
//! * **Drift adaptation** ([`Options::adapt`]): a rolling window of the most
//!   recent beats Leo itself passed as `NORMAL_SINUS` (never the
//!   cardiologists' labels) updates the ceiling, and optionally relearns the
//!   phase channel in a fresh single pass every few beats. A beat is only
//!   ever read with a model built from beats before it.

use crate::eval::ANCHORS;
use crate::sensor::Wavelet1DSensor;
use crate::synth::{FS, LEN, R_AT};
use crate::wfdb::{is_beat, Record};
use galileo_core::manifold::{MapReport, PhaseProfile};
use galileo_core::phase::Phase;
use galileo_core::{Config, Event, Manifold, Sample, Sensor, Token};
use rayon::prelude::*;
use std::collections::{BTreeMap, VecDeque};

/// The `N` annotation code.
pub const NORMAL: u8 = 1;

/// Default baseline: the record's first 400 `N` beats (about 5–8 minutes;
/// 200 did not cover a 30-minute strip's variation).
pub const BASELINE: usize = 400;

/// One evaluated beat.
#[derive(Clone, Debug)]
pub struct BeatRead {
    /// Annotation sample (record rate).
    pub sample: usize,
    /// MIT annotation code.
    pub code: u8,
    /// Slots past the baseline ceiling.
    pub flagged: Vec<u32>,
    /// Destructive drop per slot (index = slot; see `Manifold::phase_profile`).
    pub drop: Vec<f64>,
    /// The largest `drop − ceiling` over slots `1..`: positive exactly when
    /// the beat is flagged (`−∞` for a beat with no slots).
    pub max_excess: f64,
    /// The ceiling the beat was read against (it moves when the ceiling adapts).
    pub ceiling: Vec<f64>,
}

impl BeatRead {
    /// The primary verdict.
    pub fn verdict(&self) -> &'static str {
        ANCHORS[!self.flagged.is_empty() as usize]
    }
}

/// How the fixed quantization fits a set of windows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fit {
    /// Coefficients per band (`a_L, d_L, …, d_1`).
    pub coefficients: Vec<usize>,
    /// Of those, clamped at `±bins` (saturated).
    pub clamped: Vec<usize>,
    /// Largest |bin| per band before clamping.
    pub max_bin: Vec<i32>,
    /// Largest |decode(all) − window|, mV: what the tokens can show of the
    /// raw window.
    pub max_error: f64,
    /// Largest |decode(all) − the window's tokenized bands|, mV: the
    /// quantization error alone (equals `max_error` when every band is kept).
    pub max_error_kept: f64,
    /// Mean of each window's first 25 samples (100 ms of the PR segment
    /// side), mV: where the baseline sits.
    pub mean_level: f64,
    /// Mean R amplitude above that level, mV.
    pub mean_r: f64,
}

/// A record's evaluation.
#[derive(Clone, Debug)]
pub struct RecordEval {
    /// Geometry numbers of the trained map.
    pub map: MapReport,
    /// Distinct tokens the baseline used.
    pub tokens_used: usize,
    /// Sample of the last training beat.
    pub trained_through: usize,
    /// Beat annotations after it whose window ran off the record.
    pub skipped: usize,
    /// Every evaluated beat.
    pub beats: Vec<BeatRead>,
    /// Quantization fit on the training beats.
    pub fit: Fit,
    /// The baseline's own ceiling: the largest drop it reached, per slot.
    pub ceiling: Vec<f64>,
    /// The record channel that was read.
    pub channel: usize,
    /// The options it was read with.
    pub options: Options,
    /// Beats that entered the adaptive window (0 without adaptation).
    pub adapted: usize,
}

/// Fixed RR-interval bins: the time since the previous R peak, clamped to
/// `min_ms..=max_ms`, in steps of `bin_ms`. Constants, never taken from the
/// data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RrBins {
    /// Bin width, ms.
    pub bin_ms: f64,
    /// Shortest interval told apart, ms.
    pub min_ms: f64,
    /// Longest interval told apart, ms.
    pub max_ms: f64,
}

impl Default for RrBins {
    /// 40 ms bins over 200–2000 ms (300–30 beats per minute).
    fn default() -> Self {
        RrBins { bin_ms: 40.0, min_ms: 200.0, max_ms: 2000.0 }
    }
}

impl RrBins {
    /// Number of RR tokens.
    pub fn count(&self) -> usize {
        ((self.max_ms - self.min_ms) / self.bin_ms).floor() as usize + 1
    }

    /// The bin of an interval of `ms` milliseconds.
    pub fn bin(&self, ms: f64) -> usize {
        (((ms.clamp(self.min_ms, self.max_ms) - self.min_ms) / self.bin_ms).floor() as usize).min(self.count() - 1)
    }
}

/// How the reading follows the patient after the baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Adapt {
    /// The baseline's ceiling and phase channel, fixed.
    Off,
    /// The ceiling is taken over the last `window` beats passed as normal.
    Ceiling {
        /// Beats in the window.
        window: usize,
    },
    /// As `Ceiling`, and every `every` beats the phase channel is relearned
    /// (one fresh Hebbian pass) from the window's beats.
    Phase {
        /// Beats in the window.
        window: usize,
        /// Beats between relearnings.
        every: usize,
    },
    /// The baseline is kept and every beat passed as normal is added to it;
    /// every `every` beats the phase channel is relearned (one fresh pass)
    /// from the whole set, with its in-sample ceiling.
    Grow {
        /// Beats between relearnings.
        every: usize,
    },
}

/// Reading options (see the module notes).
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// The ceiling is the `rank`-th largest drop per slot (1: the largest).
    pub rank: usize,
    /// RR-interval token in slot 1, if any.
    pub rr: Option<RrBins>,
    /// Drift adaptation.
    pub adapt: Adapt,
}

impl Default for Options {
    fn default() -> Self {
        Options { rank: 1, rr: None, adapt: Adapt::Off }
    }
}

impl Options {
    /// The first reading: largest baseline drop, no RR token, no adaptation.
    pub fn original() -> Options {
        Options { rank: 1, rr: None, adapt: Adapt::Off }
    }
}

/// Per-symbol counts: `(beats, flagged ANOMALY)`.
pub type Breakdown = BTreeMap<u8, (usize, usize)>;

/// How the sensor's fixed steps fit `windows`.
pub fn fit(sensor: &Wavelet1DSensor, windows: &[Vec<f64>]) -> Fit {
    let bands = sensor.levels + 1;
    let mut f = Fit { coefficients: vec![0; bands], clamped: vec![0; bands], max_bin: vec![0; bands], ..Fit::default() };
    for w in windows {
        let c = crate::wavelet::forward(&sensor.centred(w), sensor.levels);
        for (site, &x) in c.iter().enumerate() {
            let b = match crate::wavelet::locate(site, sensor.len, sensor.levels).0 {
                crate::wavelet::Band::Approx => 0,
                crate::wavelet::Band::Detail(j) => sensor.levels - j + 1,
            };
            let bin = (x / sensor.steps[b]).round() as i32;
            f.coefficients[b] += 1;
            f.clamped[b] += (bin.abs() > sensor.bins) as usize;
            f.max_bin[b] = f.max_bin[b].max(bin.abs());
        }
        let e = sensor.encode(w);
        let back = sensor.decode(&e, &vec![1.0; e.events.len()]);
        f.max_error = back.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(f.max_error, f64::max);
        let kept = sensor.tokenized(w);
        f.max_error_kept = back.iter().zip(&kept).map(|(a, b)| (a - b).abs()).fold(f.max_error_kept, f64::max);
        let level = w[..25].iter().sum::<f64>() / 25.0;
        f.mean_level += level;
        f.mean_r += w[R_AT] - level;
    }
    let n = windows.len().max(1) as f64;
    f.mean_level /= n;
    f.mean_r /= n;
    f
}

/// Train on the first `baseline` `N` beats of `channel`, read the rest
/// (default [`Options`]).
pub fn evaluate(rec: &Record, channel: usize, sensor: &Wavelet1DSensor, config: Config, baseline: usize) -> RecordEval {
    evaluate_full(rec, channel, sensor, config, baseline, &Options::default(), &|_, _| {}).0
}

/// Beats read between two progress reports when nothing is relearned.
const CHUNK: usize = 256;

/// [`evaluate`] with explicit options, also returning the trained manifold,
/// with progress reports (`fraction done, stage`) from the calling thread.
/// Beats are read in parallel within a block; a block is read only with
/// the ceiling and phase channel built from the beats before it.
pub fn evaluate_full(
    rec: &Record,
    channel: usize,
    sensor: &Wavelet1DSensor,
    config: Config,
    baseline: usize,
    opts: &Options,
    progress: &dyn Fn(f32, &str),
) -> (RecordEval, Manifold) {
    let window = |at: usize| rec.window(channel, at, LEN, R_AT, FS);
    let beats: Vec<(usize, u8)> = rec.annotations.iter().copied().filter(|&(_, c)| is_beat(c)).collect();
    let vocab = sensor.vocabulary();
    let rr_group = (sensor.levels as u32 + 1) * sensor.segments as u32;
    let rival = |t: Token| if (t as usize) < vocab { sensor.rival_group(t) } else { rr_group };
    // A beat's events: the wavelet tokens, plus its RR token in slot 1.
    let events = |k: usize, w: &[f64]| -> Vec<Event> {
        let mut ev = sensor.encode(w).events;
        if let (Some(rr), Some(&(prev, _))) = (opts.rr, k.checked_sub(1).and_then(|p| beats.get(p))) {
            let ms = (beats[k].0 - prev) as f64 * 1000.0 / rec.fs;
            ev.insert(0, Event { token: (vocab + rr.bin(ms)) as Token, pos: [0, 0, 0], slot: 1 });
        }
        ev
    };
    progress(0.02, "Cutting baseline beats");
    let mut train: Vec<Vec<f64>> = Vec::new();
    let mut base_events: Vec<Vec<Event>> = Vec::new();
    let mut next = beats.len();
    for (k, &(at, code)) in beats.iter().enumerate() {
        if code == NORMAL {
            if let Some(w) = window(at) {
                base_events.push(events(k, &w));
                train.push(w);
            }
        }
        if train.len() == baseline {
            next = k + 1;
            break;
        }
    }
    let trained_through = beats.get(next.saturating_sub(1)).map_or(0, |b| b.0);
    let samples: Vec<Sample> = base_events.iter().map(|e| Sample { events: e.clone(), label: None }).collect();
    let mut used: Vec<u32> = samples.iter().flat_map(|s| s.events.iter().map(|e| e.token)).collect();
    used.sort_unstable();
    used.dedup();
    let tokens = vocab + opts.rr.map_or(0, |r| r.count());
    progress(0.08, &format!("Single-pass Hebbian training on {} baseline beats; full-signature Torgerson map", samples.len()));
    let m = Manifold::train(config, tokens, &ANCHORS, &samples).expect("manifold");
    progress(0.55, "Baseline phase ceiling");
    let profile = |ph: &Phase, ev: &[Event]| m.phase_profile_with(ph, ev, rival).drop;
    let base_drops: Vec<Vec<f64>> = base_events.par_iter().map(|e| profile(&m.phase, e)).collect();
    let rank = opts.rank.max(1);
    let ceiling0 = PhaseProfile::ceiling_rank(base_drops.iter().map(Vec::as_slice), rank);
    let rest: Vec<usize> = (next..beats.len()).collect();
    let encoded: Vec<Option<Vec<Event>>> = rest.par_iter().map(|&k| window(beats[k].0).map(|w| events(k, &w))).collect();

    let (win_len, block) = match opts.adapt {
        Adapt::Off => (0, CHUNK),
        Adapt::Ceiling { window } => (window.max(1), CHUNK),
        Adapt::Phase { window, every } => (window.max(1), every.max(1)),
        Adapt::Grow { every } => (usize::MAX, every.max(1)),
    };
    let mut win_drop: VecDeque<Vec<f64>> = base_drops.into();
    let mut win_ev: VecDeque<Vec<Event>> = base_events.into();
    while win_len > 0 && win_drop.len() > win_len {
        win_drop.pop_front();
        win_ev.pop_front();
    }
    let mut ceiling = ceiling0.clone();
    let mut phase: Option<Phase> = None;
    let (mut out, mut skipped, mut adapted) = (Vec::with_capacity(rest.len()), 0, 0);
    let mut start = 0;
    while start < rest.len() {
        let end = (start + block).min(rest.len());
        progress(0.6 + 0.4 * start as f32 / rest.len() as f32, &format!("Reading beat {} of {}", start + 1, rest.len()));
        let ph = phase.as_ref().unwrap_or(&m.phase);
        let drops: Vec<Option<Vec<f64>>> =
            encoded[start..end].par_iter().map(|e| e.as_ref().map(|ev| profile(ph, ev))).collect();
        for (j, d) in (start..end).zip(drops) {
            let Some(drop) = d else {
                skipped += 1;
                continue;
            };
            let (sample, code) = beats[rest[j]];
            let excess = |k: usize| drop[k] - ceiling.get(k).copied().unwrap_or(0.0);
            let flagged: Vec<u32> = (1..drop.len()).filter(|&k| excess(k) > 0.0).map(|k| k as u32).collect();
            let max_excess = (1..drop.len()).map(excess).fold(f64::NEG_INFINITY, f64::max);
            let normal = flagged.is_empty();
            if win_len > 0 && normal {
                adapted += 1;
                win_drop.push_back(drop.clone());
                win_ev.push_back(encoded[j].clone().expect("read beats have events"));
                if win_drop.len() > win_len {
                    win_drop.pop_front();
                    win_ev.pop_front();
                }
            }
            out.push(BeatRead { sample, code, flagged, drop, max_excess, ceiling: ceiling.clone() });
            if win_len > 0 && normal && matches!(opts.adapt, Adapt::Ceiling { .. }) {
                ceiling = PhaseProfile::ceiling_rank(win_drop.iter().map(Vec::as_slice), rank);
            }
        }
        if let Adapt::Phase { .. } | Adapt::Grow { .. } = opts.adapt {
            // One fresh pass over the window, and its own in-sample ceiling.
            let p = Phase::learn_events(
                win_ev.iter().map(Vec::as_slice),
                m.n() + 1,
                m.n() as Token,
                m.config.phase_reach as u32,
                m.config.phase_colors as u32,
            );
            win_drop = win_ev.par_iter().map(|e| profile(&p, e)).collect::<Vec<_>>().into();
            ceiling = PhaseProfile::ceiling_rank(win_drop.iter().map(Vec::as_slice), rank);
            phase = Some(p);
        }
        start = end;
    }
    let eval = RecordEval {
        map: m.report.clone(),
        tokens_used: used.len(),
        trained_through,
        skipped,
        beats: out,
        fit: fit(sensor, &train),
        ceiling: ceiling0,
        channel,
        options: opts.clone(),
        adapted,
    };
    progress(1.0, "Done");
    (eval, m)
}

/// A beat's raw window (mV, `LEN` samples at `FS`, R at `R_AT`) and its
/// explainable heatmap: `decode()` of the events in the beat's flagged
/// slots (all zero for an unflagged beat). Computed on demand, so a record
/// keeps no heatmaps in memory. `None` if the window runs off the record.
pub fn heatmap_for_beat(rec: &Record, channel: usize, sensor: &Wavelet1DSensor, beat: &BeatRead) -> Option<(Vec<f64>, Vec<f64>)> {
    let w = rec.window(channel, beat.sample, LEN, R_AT, FS)?;
    let e = sensor.encode(&w);
    let weights: Vec<f64> = e.events.iter().map(|ev| if beat.flagged.contains(&ev.slot) { 1.0 } else { 0.0 }).collect();
    let heat = sensor.decode(&e, &weights);
    Some((w, heat))
}

impl RecordEval {
    /// `(beats, flagged)` per annotation code.
    pub fn breakdown(&self) -> Breakdown {
        let mut b = Breakdown::new();
        for r in &self.beats {
            let e = b.entry(r.code).or_default();
            e.0 += 1;
            e.1 += !r.flagged.is_empty() as usize;
        }
        b
    }

    /// Sensitivity (non-`N` beats flagged) and specificity (`N` beats not
    /// flagged), with their counts.
    pub fn sens_spec(&self) -> ((usize, usize), (usize, usize)) {
        let (mut tp, mut pos, mut tn, mut neg) = (0, 0, 0, 0);
        for r in &self.beats {
            let flagged = !r.flagged.is_empty();
            if r.code == NORMAL {
                neg += 1;
                tn += !flagged as usize;
            } else {
                pos += 1;
                tp += flagged as usize;
            }
        }
        ((tp, pos), (tn, neg))
    }

    /// Specificity drift: the `N` beats after the baseline split into four
    /// consecutive quarters, `(not flagged, beats)` in each.
    pub fn quarter_specificity(&self) -> Vec<(usize, usize)> {
        let n: Vec<&BeatRead> = self.beats.iter().filter(|r| r.code == NORMAL).collect();
        let q = n.len().div_ceil(4).max(1);
        n.chunks(q).map(|c| (c.iter().filter(|r| r.flagged.is_empty()).count(), c.len())).collect()
    }
}
