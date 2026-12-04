//! One evaluated recording: the record, the patient's own manifold, and
//! every beat's phase verdict. Built on the worker thread
//! ([`load_wfdb`], [`run_synthetic`]); read-only afterwards.

use galileo_core::{Config, Manifold, Sensor, Token};
use galileo_ecg::mitdb::{evaluate_full, heatmap_for_beat, BeatRead, RecordEval, NORMAL};
use galileo_ecg::synth::{Kind, Patient, Rng, LEN, R_AT};
use galileo_ecg::wfdb::{is_beat, symbol, Channel, Record};
use galileo_ecg::Wavelet1DSensor;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Where a session's record came from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// A WFDB record: `<base>.hea`, `.dat`, `.atr`.
    Wfdb(PathBuf),
    /// The synthetic N = 1 patient.
    Synthetic {
        /// Patient seed (morphology).
        patient: u64,
        /// Beat-draw seed.
        seed: u64,
    },
}

/// A beat's detail for the inspector, computed on demand.
#[derive(Clone, Debug, PartialEq)]
pub struct BeatDetail {
    /// Index into `eval.beats`.
    pub beat: usize,
    /// Raw window, mV (`LEN` samples at 250 Hz, R at `R_AT`).
    pub raw: Vec<f64>,
    /// `decode()` of the events in the flagged slots, mV.
    pub heat: Vec<f64>,
    /// Tokens the beat fires.
    pub active: Vec<Token>,
    /// Tokens firing in flagged slots.
    pub flagged_tokens: Vec<Token>,
}

/// An evaluated recording.
pub struct Session {
    /// Display name.
    pub name: String,
    /// Where it came from.
    pub source: Source,
    /// The record (signals in mV, annotations).
    pub record: Record,
    /// The lead read.
    pub channel: usize,
    /// Baseline `N` beats requested.
    pub baseline: usize,
    /// The sensor.
    pub sensor: Wavelet1DSensor,
    /// Phase verdicts for every beat after the baseline.
    pub eval: RecordEval,
    /// The patient's manifold.
    pub manifold: Manifold,
    /// Did the loader check the header's first value and checksum?
    pub checksum_verified: bool,
    /// Display names of annotation codes that differ from MIT's symbols.
    pub names: BTreeMap<u8, String>,
    /// Concepts with at least one link (the rest never fired).
    pub live: Vec<usize>,
    /// Beat annotations `(sample, code)`, baseline included.
    pub beats: Vec<(usize, u8)>,
    /// The lead's range, mV (min, max).
    pub range: (f64, f64),
    /// Seconds the evaluation took.
    pub seconds: f64,
}

impl Session {
    /// An annotation code's label.
    pub fn label(&self, code: u8) -> String {
        self.names.get(&code).cloned().unwrap_or_else(|| symbol(code).to_string())
    }

    /// The lead's name.
    pub fn lead(&self) -> &str {
        &self.record.channels[self.channel].name
    }

    /// The lead's samples, mV.
    pub fn signal(&self) -> &[f64] {
        &self.record.signals[self.channel]
    }

    /// Record length, seconds.
    pub fn duration(&self) -> f64 {
        self.signal().len() as f64 / self.record.fs
    }

    /// The evaluated beat at annotation sample `sample`, if any.
    pub fn beat_at_sample(&self, sample: usize) -> Option<usize> {
        self.eval.beats.binary_search_by_key(&sample, |b| b.sample).ok()
    }

    /// The beat's raw window, heatmap and tokens.
    pub fn detail(&self, beat: usize) -> Option<BeatDetail> {
        let b: &BeatRead = self.eval.beats.get(beat)?;
        let (raw, heat) = heatmap_for_beat(&self.record, self.channel, &self.sensor, b)?;
        let enc = self.sensor.encode(&raw);
        let mut active: Vec<Token> = enc.events.iter().map(|e| e.token).collect();
        let mut flagged_tokens: Vec<Token> =
            enc.events.iter().filter(|e| b.flagged.contains(&e.slot)).map(|e| e.token).collect();
        for v in [&mut active, &mut flagged_tokens] {
            v.sort_unstable();
            v.dedup();
        }
        Some(BeatDetail { beat, raw, heat, active, flagged_tokens })
    }

    /// Codes present among evaluated beats, `N` first.
    pub fn codes(&self) -> Vec<u8> {
        let mut c: Vec<u8> = self.eval.breakdown().keys().copied().collect();
        c.sort_by_key(|&k| (k != NORMAL, k));
        c
    }
}

/// The sensor every session uses.
pub fn sensor() -> Wavelet1DSensor {
    Wavelet1DSensor::default()
}

/// Read a WFDB record (`path` may name the `.hea` or the base) and evaluate
/// lead `channel` against its first `baseline` `N` beats.
pub fn load_wfdb(path: &Path, channel: usize, baseline: usize, progress: &dyn Fn(f32, &str)) -> Result<Session, String> {
    let base = path.with_extension("");
    let name = base.file_name().map_or_else(|| "record".into(), |s| s.to_string_lossy().into_owned());
    progress(0.0, &format!("Reading WFDB record {name}"));
    let record = Record::open(&base).map_err(|e| format!("Record {name}: {e}"))?;
    if channel >= record.channels.len() {
        return Err(format!("Record {name} has {} leads; lead {} does not exist", record.channels.len(), channel + 1));
    }
    if !record.annotations.iter().any(|a| is_beat(a.1)) {
        return Err(format!("Record {name} has no beat annotations (.atr); Leo needs R-peak positions"));
    }
    let verified = record.channels.iter().any(|c| c.checksum.is_some() || c.initial.is_some());
    build(format!("MIT-BIH {name}"), Source::Wfdb(base), record, channel, baseline, verified, BTreeMap::new(), progress)
}

/// Annotation codes for the synthetic patient's beat kinds (codes in WFDB's
/// beat range, with their own display names).
pub fn synthetic_code(kind: Kind) -> u8 {
    match kind {
        Kind::Normal => NORMAL,
        Kind::Pvc => 5,
        Kind::Missed => 13,
        Kind::StElevation => 11,
        Kind::Novel => 10,
    }
}

/// The synthetic patient as a continuous strip at 250 Hz: `baseline`
/// normal beats, then `held_out` beats of each anomaly kind and
/// `5 × held_out` normal beats, shuffled (deterministically). Each beat is
/// one generated window, so every window the pipeline cuts is exactly a
/// generated beat.
pub fn synthetic_record(patient: u64, seed: u64, baseline: usize, held_out: usize) -> Record {
    let p = Patient::new(patient);
    let mut rng = Rng::new(seed);
    let mut order = Rng::new(seed ^ 0x5EED);
    let mut kinds = vec![Kind::Normal; baseline];
    let mut tail: Vec<Kind> = [Kind::Pvc, Kind::Missed, Kind::StElevation, Kind::Novel]
        .iter()
        .flat_map(|&k| std::iter::repeat_n(k, held_out))
        .chain(std::iter::repeat_n(Kind::Normal, 5 * held_out))
        .collect();
    for i in (1..tail.len()).rev() {
        let j = ((order.uniform() * (i + 1) as f64) as usize).min(i);
        tail.swap(i, j);
    }
    kinds.extend(tail);
    let mut signal = Vec::with_capacity(kinds.len() * LEN + 2);
    let mut annotations = Vec::with_capacity(kinds.len());
    for (k, &kind) in kinds.iter().enumerate() {
        signal.extend(p.beat(&mut rng, kind).signal);
        annotations.push((k * LEN + R_AT, synthetic_code(kind)));
    }
    // One sample past the last window, for the interpolating window cutter.
    let last = signal.last().copied().unwrap_or(0.0);
    signal.extend([last, last]);
    let channel = Channel { gain: 200.0, baseline: 0, name: "Synthetic II".into(), initial: None, checksum: None };
    Record { fs: galileo_ecg::synth::FS, channels: vec![channel], signals: vec![signal], annotations }
}

/// Generate and evaluate the synthetic N = 1 patient.
pub fn run_synthetic(patient: u64, seed: u64, baseline: usize, progress: &dyn Fn(f32, &str)) -> Result<Session, String> {
    progress(0.0, "Generating the synthetic N = 1 patient");
    let record = synthetic_record(patient, seed, baseline, 30);
    let names: BTreeMap<u8, String> = [
        (synthetic_code(Kind::Missed), "Missed"),
        (synthetic_code(Kind::StElevation), "ST↑"),
        (synthetic_code(Kind::Novel), "Novel"),
    ]
    .into_iter()
    .map(|(c, s)| (c, s.to_string()))
    .collect();
    let source = Source::Synthetic { patient, seed };
    build(format!("Synthetic N=1 · patient {patient}"), source, record, 0, baseline, false, names, progress)
}

#[allow(clippy::too_many_arguments)]
fn build(
    name: String,
    source: Source,
    record: Record,
    channel: usize,
    baseline: usize,
    checksum_verified: bool,
    names: BTreeMap<u8, String>,
    progress: &dyn Fn(f32, &str),
) -> Result<Session, String> {
    let started = std::time::Instant::now();
    let sensor = sensor();
    let (eval, manifold) = evaluate_full(&record, channel, &sensor, Config::default(), baseline, progress);
    if eval.beats.is_empty() {
        return Err(format!("{name}: no beats left after a baseline of {baseline} N beats"));
    }
    let n = manifold.n();
    let live = (0..n).filter(|&i| manifold.w[i * n..(i + 1) * n].iter().any(|&x| x != 0.0)).collect();
    let beats = record.annotations.iter().copied().filter(|a| is_beat(a.1)).collect();
    let range = record.signals[channel].iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    Ok(Session {
        name,
        source,
        record,
        channel,
        baseline,
        sensor,
        eval,
        manifold,
        checksum_verified,
        names,
        live,
        beats,
        range,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// `data/mitdb/119` if it is on disk: in the working directory or next to
/// (any folder above) the executable.
pub fn default_record() -> Option<PathBuf> {
    let rel = Path::new("data").join("mitdb").join("119");
    let mut roots: Vec<PathBuf> = std::env::current_dir().into_iter().collect();
    if let Ok(exe) = std::env::current_exe() {
        roots.extend(exe.ancestors().skip(1).map(Path::to_path_buf));
    }
    roots
        .into_iter()
        .map(|r| r.join(&rel))
        .find(|b| b.with_extension("hea").exists() && b.with_extension("dat").exists())
}
