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

use crate::eval::ANCHORS;
use crate::sensor::Wavelet1DSensor;
use crate::synth::{FS, LEN, R_AT};
use crate::wfdb::{is_beat, Record};
use galileo_core::manifold::{MapReport, PhaseProfile};
use galileo_core::{Config, Manifold, Sample, Sensor};
use rayon::prelude::*;
use std::collections::BTreeMap;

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

/// Train on the first `baseline` `N` beats of `channel`, read the rest.
pub fn evaluate(rec: &Record, channel: usize, sensor: &Wavelet1DSensor, config: Config, baseline: usize) -> RecordEval {
    evaluate_full(rec, channel, sensor, config, baseline, &|_, _| {}).0
}

/// Beats read between two progress reports.
const CHUNK: usize = 256;

/// [`evaluate`], also returning the trained manifold, with progress reports
/// (`fraction done, stage`) from the calling thread. Beats after the
/// baseline are read in parallel (each beat's phase readout depends only on
/// the manifold and the ceiling); results keep annotation order.
pub fn evaluate_full(
    rec: &Record,
    channel: usize,
    sensor: &Wavelet1DSensor,
    config: Config,
    baseline: usize,
    progress: &dyn Fn(f32, &str),
) -> (RecordEval, Manifold) {
    let window = |at: usize| rec.window(channel, at, LEN, R_AT, FS);
    let beats: Vec<(usize, u8)> = rec.annotations.iter().copied().filter(|&(_, c)| is_beat(c)).collect();
    progress(0.02, "Cutting baseline beats");
    let mut train: Vec<Vec<f64>> = Vec::new();
    let mut next = beats.len();
    for (k, &(at, code)) in beats.iter().enumerate() {
        if code == NORMAL {
            if let Some(w) = window(at) {
                train.push(w);
            }
        }
        if train.len() == baseline {
            next = k + 1;
            break;
        }
    }
    let trained_through = beats.get(next.saturating_sub(1)).map_or(0, |b| b.0);
    let samples: Vec<Sample> = train.iter().map(|w| Sample { events: sensor.encode(w).events, label: None }).collect();
    let mut used: Vec<u32> = samples.iter().flat_map(|s| s.events.iter().map(|e| e.token)).collect();
    used.sort_unstable();
    used.dedup();
    progress(0.08, &format!("Single-pass Hebbian training on {} baseline beats; full-signature Torgerson map", samples.len()));
    let m = Manifold::train(config, sensor.vocabulary(), &ANCHORS, &samples).expect("manifold");
    progress(0.55, "Baseline phase ceiling");
    let rival = |t| sensor.rival_group(t);
    let drops: Vec<Vec<f64>> = samples.par_iter().map(|s| m.phase_profile(&s.events, rival).drop).collect();
    let ceiling = PhaseProfile::ceiling(drops.iter().map(Vec::as_slice));
    let rest = &beats[next..];
    let mut read: Vec<Option<BeatRead>> = Vec::with_capacity(rest.len());
    for (c, chunk) in rest.chunks(CHUNK).enumerate() {
        progress(0.6 + 0.4 * (c * CHUNK) as f32 / rest.len().max(1) as f32, &format!("Reading beat {} of {}", c * CHUNK + 1, rest.len()));
        read.par_extend(chunk.par_iter().map(|&(sample, code)| {
            let w = window(sample)?;
            let drop = m.phase_profile(&sensor.encode(&w).events, rival).drop;
            let excess = |k: usize| drop[k] - ceiling.get(k).copied().unwrap_or(0.0);
            let flagged = (1..drop.len()).filter(|&k| drop[k] > ceiling.get(k).copied().unwrap_or(0.0)).map(|k| k as u32).collect();
            let max_excess = (1..drop.len()).map(excess).fold(f64::NEG_INFINITY, f64::max);
            Some(BeatRead { sample, code, flagged, drop, max_excess })
        }));
    }
    let skipped = read.iter().filter(|r| r.is_none()).count();
    let eval = RecordEval {
        map: m.report.clone(),
        tokens_used: used.len(),
        trained_through,
        skipped,
        beats: read.into_iter().flatten().collect(),
        fit: fit(sensor, &train),
        ceiling,
        channel,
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
