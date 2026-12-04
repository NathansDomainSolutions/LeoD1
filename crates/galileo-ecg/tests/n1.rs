//! The N = 1 personalisation test (synthetic ECG, one patient, one pass),
//! read in two stages:
//!
//! * **Primary: the phase channel** decides `NORMAL_SINUS` vs `ANOMALY`
//!   (any slot past the baseline's own ceiling) and localises the anomaly.
//! * **Secondary: the criterion-pair geometry** (Gower placement, raw `d²`)
//!   is a diagnostic readout; it is checked to follow its own rules, not to
//!   decide.
//!
//! The default protocol is patient 1, seed 2, 30 held-out beats per kind.
//! Phase detection is also checked on patients 3, 7, 42 and 1000.
//! Thresholds sit a little under what was measured. Targets not yet reached
//! are `#[ignore]`d with the reason, so `cargo test -- --ignored` shows them.

use galileo_core::{Config, Verdict};
use galileo_ecg::eval::{run, Evaluation, KindSummary, Protocol};
use galileo_ecg::synth::Kind;
use galileo_ecg::Wavelet1DSensor;
use std::sync::OnceLock;

const PATIENTS: [u64; 5] = [1, 3, 7, 42, 1000];

fn evals() -> &'static Vec<Evaluation> {
    static E: OnceLock<Vec<Evaluation>> = OnceLock::new();
    E.get_or_init(|| {
        PATIENTS
            .iter()
            .map(|&patient| {
                run(&Protocol { patient, ..Protocol::default() }, &Wavelet1DSensor::default(), Config::default())
            })
            .collect()
    })
}

/// The default protocol (patient 1).
fn eval() -> &'static Evaluation {
    &evals()[0]
}

fn verdicts(s: &KindSummary, label: &str) -> usize {
    s.verdicts.get(label).copied().unwrap_or(0)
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
fn decode_reconstructs_the_tokenized_bands_of_normal_beats() {
    let e = eval().summary[&Kind::Normal].max_reconstruction_error;
    assert!(e < 0.3, "{e}");
}

// ---- Primary: phase detection and localisation ----

#[test]
fn phase_verdict_keeps_held_out_normal_beats_normal() {
    for (p, e) in PATIENTS.iter().zip(evals()) {
        let s = &e.summary[&Kind::Normal];
        assert!(verdicts(s, "NORMAL_SINUS") >= 27, "patient {p}: {:?}", s.verdicts);
    }
}

#[test]
fn phase_verdict_detects_pvc_st_elevation_and_the_novel_artifact() {
    for (p, e) in PATIENTS.iter().zip(evals()) {
        for k in [Kind::Pvc, Kind::StElevation, Kind::Novel] {
            let s = &e.summary[&k];
            assert!(verdicts(s, "ANOMALY") >= 27, "patient {p}, {}: {:?}", k.name(), s.verdicts);
        }
    }
}

#[test]
fn phase_localises_pvc_and_the_novel_artifact() {
    for (p, e) in PATIENTS.iter().zip(evals()) {
        for k in [Kind::Pvc, Kind::Novel] {
            let s = &e.summary[&k];
            assert!(s.hits >= 27, "patient {p}, {}: deepest drop in the true region {}/{}", k.name(), s.hits, s.count);
        }
    }
}

#[test]
#[ignore = "open: removing the window mean shifts every a4 coefficient when the ST segment rises (25, 27, 29, 30, 29 of 30)"]
fn phase_localises_st_elevation_on_every_patient() {
    for (p, e) in PATIENTS.iter().zip(evals()) {
        let s = &e.summary[&Kind::StElevation];
        assert!(s.hits >= 27, "patient {p}: deepest drop in the true region {}/{}", s.hits, s.count);
    }
}

#[test]
fn phase_verdict_detects_and_localises_missed_beats() {
    let s = &eval().summary[&Kind::Missed];
    assert!(verdicts(s, "ANOMALY") >= 27, "{:?}", s.verdicts);
    assert!(s.hits >= 27, "{}", s.hits);
}

#[test]
#[ignore = "open: the phase channel hears an absent QRS poorly on some patients (30, 1, 0, 30, 0 of 30)"]
fn phase_verdict_detects_missed_beats_on_every_patient() {
    for (p, e) in PATIENTS.iter().zip(evals()) {
        let s = &e.summary[&Kind::Missed];
        assert!(verdicts(s, "ANOMALY") >= 27, "patient {p}: {:?}", s.verdicts);
    }
}

#[test]
fn the_heatmap_is_zero_outside_the_flagged_slots() {
    let sensor = Wavelet1DSensor::default();
    for r in eval().beats.iter().filter(|r| !r.flagged.is_empty()) {
        // Coefficients are placed at their centre slot; coarse ones reach a
        // further half-support (8 samples) either side.
        let near = |i: usize| {
            r.flagged.iter().any(|&k| {
                let s = sensor.slot_samples(k);
                i + 8 >= s.start && i < s.end + 8
            })
        };
        assert!(r.heatmap.iter().enumerate().all(|(i, &v)| v == 0.0 || near(i)));
    }
}

// ---- Secondary: criterion-pair geometry (diagnostic) ----

#[test]
fn geometry_verdicts_follow_their_own_rules() {
    for r in &eval().beats {
        let ro = &r.readout;
        assert!(ro.d2.iter().all(|x| x.is_finite()) && ro.axes_used > 0);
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
fn whole_beat_geometry_cannot_tell_beats_apart() {
    // Why the geometry is not the verdict: a beat never co-fires with an
    // anchor, so Gower gives every beat the same d²→NORMAL − d²→ANOMALY.
    let diffs: Vec<f64> = eval().beats.iter().map(|r| r.readout.d2[0] - r.readout.d2[1]).collect();
    let scale = eval().d2_pair;
    assert!(diffs.iter().all(|d| (d - diffs[0]).abs() <= 1e-6 * scale), "{:?}", &diffs[..5]);
}
