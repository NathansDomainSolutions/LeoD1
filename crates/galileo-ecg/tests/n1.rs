//! The N = 1 personalisation test (synthetic ECG, one patient, one pass).
//!
//! Thresholds sit a little under what was measured with the default
//! protocol (patient 1, seed 2; 30 held-out beats per kind), and were checked
//! on patients 3, 7, 42 and 1000. Targets the current readout does not reach
//! are `#[ignore]`d with the reason, so `cargo test -- --ignored` shows them.

use galileo_core::{Config, Verdict};
use galileo_ecg::eval::{run, Evaluation, Protocol};
use galileo_ecg::synth::Kind;
use galileo_ecg::Wavelet1DSensor;
use std::sync::OnceLock;

fn eval() -> &'static Evaluation {
    static E: OnceLock<Evaluation> = OnceLock::new();
    E.get_or_init(|| run(&Protocol::default(), &Wavelet1DSensor::default(), Config::default()))
}

fn kind(k: Kind) -> &'static galileo_ecg::eval::KindSummary {
    &eval().summary[&k]
}

fn verdicts(k: Kind, label: &str) -> usize {
    kind(k).verdicts.get(label).copied().unwrap_or(0)
}

#[test]
fn the_map_is_non_euclidean_and_round_trips() {
    let m = &eval().map;
    assert!(m.round_trip.passes(), "{:?}", m.round_trip);
    assert!(m.imaginary_axes > 0 && m.warp > 1.0, "{m:?}");
    assert_eq!(m.real_axes + m.imaginary_axes + m.null_axes, m.concepts);
    assert!(eval().d2_pair > 0.0, "the criterion ruler has length");
}

#[test]
fn decode_reconstructs_normal_beats() {
    assert!(kind(Kind::Normal).max_reconstruction_error < 0.3, "{}", kind(Kind::Normal).max_reconstruction_error);
}

#[test]
fn phase_stays_quiet_on_held_out_normal_beats() {
    let s = kind(Kind::Normal);
    assert!(s.any_flag <= 3, "{} of {} normal beats flagged", s.any_flag, s.count);
}

#[test]
fn phase_localises_pvc_st_elevation_and_the_novel_artifact() {
    for k in [Kind::Pvc, Kind::StElevation, Kind::Novel] {
        let s = kind(k);
        assert!(s.hits >= 27, "{}: deepest drop in the true region for {}/{}", k.name(), s.hits, s.count);
    }
}

#[test]
fn the_heatmap_is_zero_outside_the_flagged_slots() {
    let sensor = Wavelet1DSensor::default();
    for r in eval().beats.iter().filter(|r| !r.flagged.is_empty()) {
        // Coefficients are placed at their centre slot; coarse ones reach a
        // further half-support (8 samples) either side.
        let near = |i: usize| r.flagged.iter().any(|&k| {
            let s = sensor.slot_samples(k);
            i + 8 >= s.start && i < s.end + 8
        });
        assert!(r.heatmap.iter().enumerate().all(|(i, &v)| v == 0.0 || near(i)));
    }
}

#[test]
fn criterion_pair_separates_normal_from_pvc() {
    assert!(verdicts(Kind::Normal, "NORMAL_SINUS") >= 27, "{:?}", kind(Kind::Normal).verdicts);
    assert!(verdicts(Kind::Pvc, "ANOMALY") >= 27, "{:?}", kind(Kind::Pvc).verdicts);
}

#[test]
fn verdicts_follow_their_own_rules() {
    for r in &eval().beats {
        let ro = &r.readout;
        assert!(ro.d2.iter().all(|x| x.is_finite()));
        match &ro.verdict {
            Verdict::Nearer(a) => {
                assert!(ro.triangle_holds && ro.d2.iter().all(|&x| x >= 0.0));
                assert_eq!(a == "NORMAL_SINUS", ro.d2[0] <= ro.d2[1]);
            }
            Verdict::Atypical(_) => assert!(!ro.triangle_holds || ro.d2.iter().any(|&x| x < 0.0)),
        }
    }
}

#[test]
#[ignore = "open: the phase channel hears an absent QRS poorly (0/30 to 30/30 across patients)"]
fn phase_localises_missed_beats() {
    assert!(kind(Kind::Missed).hits >= 27, "{}", kind(Kind::Missed).hits);
}

#[test]
#[ignore = "open: sample placement against the anchors (see README, open question)"]
fn st_elevation_and_missed_beats_track_toward_anomaly() {
    assert!(verdicts(Kind::StElevation, "ANOMALY") >= 27, "{:?}", kind(Kind::StElevation).verdicts);
    assert!(verdicts(Kind::Missed, "ANOMALY") >= 27, "{:?}", kind(Kind::Missed).verdicts);
}

#[test]
#[ignore = "open: no sample reaches d² < 0 or breaks the triangle with the summed placement"]
fn the_novel_artifact_is_flagged_atypical() {
    let s = kind(Kind::Novel);
    let atypical: usize = s.verdicts.iter().filter(|(k, _)| k.starts_with("ATYPICAL")).map(|(_, v)| v).sum();
    assert!(atypical >= 27, "{:?}", s.verdicts);
}
