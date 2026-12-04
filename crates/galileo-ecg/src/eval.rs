//! The N = 1 personalisation test and its two-stage readout.
//!
//! 1. A fresh manifold is trained in **one pass** on one patient: an
//!    unlabelled normal-sinus baseline, plus a few labelled references for
//!    the criterion pair (`NORMAL_SINUS`: normal beats; `ANOMALY`: PVC,
//!    missed beat, ST elevation). The novel artifact is never shown.
//! 2. Held-out beats of every kind are read in two stages:
//!    * **Primary: phase detection and localisation.** The phase channel's
//!      agreement, slot by slot, and its destructive drop (how far what is
//!      there scores below what the baseline's phase predicts there). Slots
//!      whose drop exceeds the most the baseline itself ever reached there
//!      are where the order broke. A beat with any such slot is `ANOMALY`,
//!      one with none `NORMAL_SINUS` (Oscar, December 2026); `decode()` of
//!      the events in those slots projects them back onto the waveform.
//!    * **Secondary: criterion-pair geometry (diagnostic).** The beat placed
//!      in the map by Gower's rule, its raw signed `d²` to `NORMAL_SINUS` and
//!      `ANOMALY`, and the geometric verdict (nearer anchor, or ATYPICAL).
//!      Reported, not used for the verdict: a beat never co-fires with an
//!      anchor, so `d²→NORMAL − d²→ANOMALY` is the same for every beat (see
//!      `galileo_core::criterion`).

use crate::sensor::Wavelet1DSensor;
use crate::synth::{Beat, Kind, Patient, Rng};
use galileo_core::manifold::{MapReport, PhaseProfile};
use galileo_core::{Config, CriterionPair, Manifold, Readout, Sample, Sensor, Verdict};
use std::collections::BTreeMap;

/// The anchors, in pair order.
pub const ANCHORS: [&str; 2] = ["NORMAL_SINUS", "ANOMALY"];

/// How many beats of each role.
#[derive(Clone, Debug, PartialEq)]
pub struct Protocol {
    /// Patient seed.
    pub patient: u64,
    /// Beat-draw seed.
    pub seed: u64,
    /// Unlabelled normal baseline beats.
    pub baseline: usize,
    /// Labelled `NORMAL_SINUS` references.
    pub normal_refs: usize,
    /// Labelled `ANOMALY` references per known kind (PVC, missed, ST).
    pub anomaly_refs: usize,
    /// Held-out beats per kind.
    pub held_out: usize,
}

impl Default for Protocol {
    fn default() -> Self {
        Protocol { patient: 1, seed: 2, baseline: 200, normal_refs: 15, anomaly_refs: 5, held_out: 30 }
    }
}

/// One held-out beat's results.
#[derive(Clone, Debug)]
pub struct BeatResult {
    /// The beat.
    pub beat: Beat,
    /// Agreement per slot (index = slot).
    pub agreement: Vec<f64>,
    /// Destructive drop per slot (see `Manifold::phase_profile`).
    pub drop: Vec<f64>,
    /// `drop − ceiling` per slot: how far past anything the baseline did.
    pub excess: Vec<f64>,
    /// Slots whose drop exceeds the baseline ceiling.
    pub flagged: Vec<u32>,
    /// The decoded waveform of the events in the flagged slots.
    pub heatmap: Vec<f64>,
    /// Does the deepest drop's slot overlap the ground-truth region?
    pub hit: Option<bool>,
    /// Secondary, diagnostic: the criterion-pair geometry.
    pub readout: Readout,
    /// Largest |decode(1) − the signal's tokenized bands|, mV.
    pub error: f64,
}

impl BeatResult {
    /// The primary verdict: `ANOMALY` if any slot broke the baseline's
    /// phase ceiling, else `NORMAL_SINUS`.
    pub fn verdict(&self) -> &'static str {
        ANCHORS[!self.flagged.is_empty() as usize]
    }
}

/// Per-kind summary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KindSummary {
    /// Beats.
    pub count: usize,
    /// Mean total phase agreement (Σ over slots).
    pub mean_agreement: f64,
    /// Mean total destructive drop (Σ over slots).
    pub mean_drop: f64,
    /// Mean number of flagged slots.
    pub mean_flagged: f64,
    /// Largest |decode(1) − the signal's tokenized bands|, mV.
    pub max_reconstruction_error: f64,
    /// Beats whose deepest drop lies in the ground truth (anomalies).
    pub hits: usize,
    /// Beats with any flagged slot.
    pub any_flag: usize,
    /// Mean signed d² to NORMAL_SINUS and ANOMALY.
    pub mean_d2: [f64; 2],
    /// Beats with d² < 0 to either anchor.
    pub imaginary: usize,
    /// Primary (phase) verdict counts.
    pub verdicts: BTreeMap<String, usize>,
    /// Secondary (geometry, diagnostic) verdict counts.
    pub geometry: BTreeMap<String, usize>,
}

/// The whole evaluation.
#[derive(Clone, Debug)]
pub struct Evaluation {
    /// Geometry numbers.
    pub map: MapReport,
    /// `d²` between the anchors.
    pub d2_pair: f64,
    /// Axes the Gower placement divides by (the rest are rounding noise).
    pub axes_used: usize,
    /// Every held-out beat.
    pub beats: Vec<BeatResult>,
    /// Summaries by kind.
    pub summary: BTreeMap<Kind, KindSummary>,
}

/// Run the N = 1 test.
pub fn run(p: &Protocol, sensor: &Wavelet1DSensor, config: Config) -> Evaluation {
    let patient = Patient::new(p.patient);
    let mut rng = Rng::new(p.seed);
    let enc = |b: &Beat| sensor.encode(&b.signal);
    let mut samples: Vec<Sample> = Vec::new();
    let mut baseline_events = Vec::new();
    for b in patient.beats(&mut rng, Kind::Normal, p.baseline) {
        let e = enc(&b).events;
        baseline_events.push(e.clone());
        samples.push(Sample { events: e, label: None });
    }
    for b in patient.beats(&mut rng, Kind::Normal, p.normal_refs) {
        samples.push(Sample { events: enc(&b).events, label: Some(0) });
    }
    for kind in [Kind::Pvc, Kind::Missed, Kind::StElevation] {
        for b in patient.beats(&mut rng, kind, p.anomaly_refs) {
            samples.push(Sample { events: enc(&b).events, label: Some(1) });
        }
    }
    let m = Manifold::train(config, sensor.vocabulary(), &ANCHORS, &samples).expect("manifold");
    let pair = CriterionPair::named(&m, ANCHORS[0], ANCHORS[1]).expect("anchors");
    let rival = |t| sensor.rival_group(t);
    let baseline_drops: Vec<Vec<f64>> = baseline_events.iter().map(|e| m.phase_profile(e, rival).drop).collect();
    let ceiling = PhaseProfile::ceiling(baseline_drops.iter().map(Vec::as_slice));

    let mut beats = Vec::new();
    for kind in Kind::ALL {
        for beat in patient.beats(&mut rng, kind, p.held_out) {
            let e = enc(&beat);
            let recon = sensor.decode(&e, &vec![1.0; e.events.len()]);
            let error = recon.iter().zip(&sensor.tokenized(&beat.signal)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let PhaseProfile { agreement, drop } = m.phase_profile(&e.events, rival);
            let excess: Vec<f64> =
                drop.iter().enumerate().map(|(k, &d)| d - ceiling.get(k).copied().unwrap_or(0.0)).collect();
            let flagged: Vec<u32> = (1..excess.len()).filter(|&k| excess[k] > 0.0).map(|k| k as u32).collect();
            let weights: Vec<f64> =
                e.events.iter().map(|ev| if flagged.contains(&ev.slot) { 1.0 } else { 0.0 }).collect();
            let heatmap = sensor.decode(&e, &weights);
            let deepest = flagged.iter().copied().max_by(|&a, &b| excess[a as usize].total_cmp(&excess[b as usize]));
            let hit = beat.truth.as_ref().map(|t| {
                deepest.is_some_and(|k| {
                    let s = sensor.slot_samples(k as u32);
                    s.start < t.end && t.start < s.end
                })
            });
            let readout = pair.read(&m, &e.events);
            beats.push(BeatResult { beat, agreement, drop, excess, flagged, heatmap, hit, readout, error });
        }
    }
    let mut summary: BTreeMap<Kind, KindSummary> = BTreeMap::new();
    for r in &beats {
        let s = summary.entry(r.beat.kind).or_default();
        s.count += 1;
        s.mean_agreement += r.agreement.iter().sum::<f64>();
        s.mean_drop += r.drop.iter().sum::<f64>();
        s.mean_flagged += r.flagged.len() as f64;
        s.max_reconstruction_error = s.max_reconstruction_error.max(r.error);
        s.hits += (r.hit == Some(true)) as usize;
        s.any_flag += !r.flagged.is_empty() as usize;
        s.mean_d2[0] += r.readout.d2[0];
        s.mean_d2[1] += r.readout.d2[1];
        s.imaginary += r.readout.d2.iter().any(|&x| x < 0.0) as usize;
        let key = match &r.readout.verdict {
            Verdict::Nearer(a) => a.clone(),
            Verdict::Atypical(galileo_core::Atypical::Imaginary(_)) => "ATYPICAL(imaginary)".into(),
            Verdict::Atypical(galileo_core::Atypical::Triangle) => "ATYPICAL(triangle)".into(),
        };
        *s.geometry.entry(key).or_default() += 1;
        *s.verdicts.entry(r.verdict().to_string()).or_default() += 1;
    }
    for s in summary.values_mut() {
        let c = s.count.max(1) as f64;
        s.mean_agreement /= c;
        s.mean_drop /= c;
        s.mean_flagged /= c;
        s.mean_d2[0] /= c;
        s.mean_d2[1] /= c;
    }
    let [ia, ib] = pair.anchors.map(|k| m.anchor(k) as usize);
    let axes_used = beats.first().map_or(0, |r| r.readout.axes_used);
    Evaluation { map: m.report.clone(), d2_pair: m.points.dist2(ia, ib), axes_used, beats, summary }
}

impl Evaluation {
    /// A plain-text report.
    pub fn report(&self) -> String {
        let mut o = String::new();
        let m = &self.map;
        o += &format!(
            "MAP  concepts {}  real {}  imaginary {}  null {}  warp {:.4}  round trip max|Δd²|/max|d²| {:.2e} (passes: {})\n",
            m.concepts, m.real_axes, m.imaginary_axes, m.null_axes, m.warp, m.round_trip.relative(), m.round_trip.passes()
        );
        o += &format!(
            "RULER d²(NORMAL_SINUS, ANOMALY) = {:.4e}   Gower placement on {} axes\n",
            self.d2_pair, self.axes_used
        );
        o += "\nkind            n   Σagreement   Σdrop        flagged/beat  deepest-in-truth  max|decode−x|  verdict (phase)  | geometry (diagnostic): mean d²→NORMAL  mean d²→ANOMALY  d²<0  verdicts\n";
        for (k, s) in &self.summary {
            let hits = if *k == Kind::Normal { "—".to_string() } else { format!("{}/{}", s.hits, s.count) };
            o += &format!(
                "{:<14} {:>3}  {:>11.3e}  {:>11.3e}  {:>12.2}  {:>16}  {:>10.3} mV  {:?}  | {:>15.4e}  {:>15.4e}  {:>4}  {:?}\n",
                k.name(), s.count, s.mean_agreement, s.mean_drop, s.mean_flagged, hits, s.max_reconstruction_error, s.verdicts, s.mean_d2[0], s.mean_d2[1], s.imaginary, s.geometry
            );
        }
        o
    }
}
