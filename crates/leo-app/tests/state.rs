//! Headless state tests for Leo's ECG workflow: no window, the real worker.

use leo_app::app::{AppState, Filter, Tab};
use leo_app::session::{self, synthetic_code};
use galileo_ecg::mitdb::NORMAL;
use galileo_ecg::synth::{Kind, LEN};
use std::path::Path;

fn synthetic() -> AppState {
    let mut st = AppState::new();
    assert!(st.start_synthetic(), "the worker was idle");
    assert!(st.worker.busy() && st.progress.is_some(), "the job runs in the background");
    st.wait_for_worker();
    assert!(st.error.is_none(), "{:?}", st.error);
    st
}

#[test]
fn the_synthetic_patient_loads_and_is_read_by_the_phase_channel() {
    let st = synthetic();
    let s = st.session.as_ref().expect("a session");
    assert_eq!(s.eval.beats.len(), 30 * 4 + 30 * 5, "every held-out beat is read, the baseline is not");
    assert_eq!(s.baseline, 400);
    // The map keeps every axis, real and imaginary, and round-trips.
    let m = &s.eval.map;
    assert!(m.round_trip.passes() && m.imaginary_axes > 0, "{m:?}");
    assert_eq!(m.real_axes + m.imaginary_axes + m.null_axes, m.concepts);
    assert!(!s.live.is_empty() && s.live.len() < s.manifold.n(), "only linked concepts are drawn");
    // The phase channel finds the anomalies the generator injected.
    // Measured (patient 1, seed 2, 400 baseline beats): PVC, ST elevation and
    // the unseen artifact 30/30 each, N 149/150 passed. Missed beats are
    // 0/30 at 400 (and 300) baseline beats but 30/30 at 100 and 200: the
    // per-slot ceiling is the baseline's maximum, and a longer baseline
    // reaches an absent QRS's drop (open, as in galileo-ecg's n1 tests).
    let br = s.eval.breakdown();
    for kind in [Kind::Pvc, Kind::StElevation, Kind::Novel] {
        let (n, flagged) = br[&synthetic_code(kind)];
        assert_eq!((n, flagged), (30, 30), "{kind:?}");
    }
    let ((_, _), (tn, neg)) = s.eval.sens_spec();
    assert!(tn * 100 >= neg * 98, "specificity {tn}/{neg}");
    assert_eq!(s.eval.quarter_specificity().iter().map(|q| q.1).sum::<usize>(), neg);
    assert_eq!(s.label(synthetic_code(Kind::Missed)), "Missed");
    // Launch selects the first flagged beat and shows it.
    let i = st.selected.expect("a selection");
    assert!(!s.eval.beats[i].flagged.is_empty());
    assert_eq!(st.detail.as_ref().map(|d| d.beat), Some(i));
}

#[test]
fn selecting_a_beat_builds_its_heatmap_on_demand() {
    let mut st = synthetic();
    let s = st.session.clone().unwrap();
    let flagged = s.eval.beats.iter().position(|b| !b.flagged.is_empty() && b.code != NORMAL).unwrap();
    let normal = s.eval.beats.iter().position(|b| b.flagged.is_empty()).unwrap();
    st.select(flagged);
    let d = st.detail.clone().unwrap();
    let b = &s.eval.beats[flagged];
    assert_eq!((d.raw.len(), d.heat.len()), (LEN, LEN));
    assert!(b.max_excess > 0.0 && b.drop.len() == s.sensor.slots() + 1);
    assert!(d.heat.iter().any(|&h| h != 0.0), "a flagged beat decodes to something");
    assert!(!d.flagged_tokens.is_empty() && d.flagged_tokens.iter().all(|t| d.active.binary_search(t).is_ok()));
    // The heatmap lives where the flagged slots are (coarse bands spread at
    // most one 16-sample support around them).
    for (i, &h) in d.heat.iter().enumerate() {
        if h != 0.0 {
            let near = b.flagged.iter().any(|&k| {
                let r = s.sensor.slot_samples(k);
                i + 16 >= r.start && i < r.end + 16
            });
            assert!(near, "heat at sample {i}, flagged {:?}", b.flagged);
        }
    }
    // The strip follows the selection.
    let t = b.sample as f64 / s.record.fs;
    assert!(st.strip.start <= t && t <= st.strip.start + st.strip.span);
    st.select(normal);
    let d = st.detail.clone().unwrap();
    assert!(d.heat.iter().all(|&h| h == 0.0) && d.flagged_tokens.is_empty());
    assert!(s.eval.beats[normal].max_excess <= 0.0);
    // Out of range is ignored.
    st.select(usize::MAX);
    assert_eq!(st.selected, Some(normal));
}

#[test]
fn filters_list_the_right_beats_and_keep_a_valid_selection() {
    let mut st = synthetic();
    let s = st.session.clone().unwrap();
    let all = st.filtered();
    assert_eq!(all.len(), s.eval.beats.len());
    st.set_filter(Filter::Flagged);
    let f = st.filtered();
    assert!(!f.is_empty() && f.iter().all(|&i| !s.eval.beats[i].flagged.is_empty()));
    assert!(f.contains(&st.selected.unwrap()));
    let v = synthetic_code(Kind::Pvc);
    st.set_filter(Filter::Label(v));
    let l = st.filtered();
    assert_eq!(l.len(), 30);
    assert!(l.iter().all(|&i| s.eval.beats[i].code == v));
    assert!(l.contains(&st.selected.unwrap()), "the selection moves into the filter");
    // Stepping stays inside the list.
    let first = l[0];
    st.select(first);
    st.step(-1);
    assert_eq!(st.selected, Some(first));
    st.step(1);
    assert_eq!(st.selected, Some(l[1]));
    st.set_filter(Filter::All);
    assert_eq!(st.selected, Some(l[1]), "kept when still listed");
    st.tab = Tab::Manifold;
    assert_eq!(s.codes()[0], NORMAL, "N first in the breakdown");
}

#[test]
fn the_synthetic_strip_holds_exactly_the_generated_beats() {
    let rec = session::synthetic_record(1, 2, 50, 3);
    assert_eq!(rec.annotations.len(), 50 + 3 * 4 + 3 * 5);
    assert_eq!(rec.signals[0].len(), rec.annotations.len() * LEN + 2);
    assert_eq!(rec.annotations.iter().take(50).filter(|a| a.1 == NORMAL).count(), 50, "baseline first");
    assert_eq!(rec, session::synthetic_record(1, 2, 50, 3), "deterministic");
}

#[test]
fn wfdb_record_119_loads_if_present() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/mitdb/119");
    if !base.with_extension("dat").exists() {
        eprintln!("data/mitdb/119 not downloaded; skipped");
        return;
    }
    let mut st = AppState::new();
    st.start_wfdb(&base.with_extension("hea"));
    st.wait_for_worker();
    assert!(st.error.is_none(), "{:?}", st.error);
    let s = st.session.clone().unwrap();
    assert!(s.checksum_verified && s.record.fs == 360.0 && s.lead() == "MLII");
    let (v, flagged) = s.eval.breakdown()[&5];
    assert_eq!((v, flagged), (323, 323), "every V beat after the baseline is flagged");
    let ((_, _), (tn, neg)) = s.eval.sens_spec();
    assert_eq!((tn, neg), (1078, 1142), "the published N = 1 numbers");
    assert_eq!(session::default_record().map(|p| p.file_name().unwrap().to_owned()), Some("119".into()));
    // Lead switch re-evaluates on V1.
    assert!(st.set_channel(1));
    st.wait_for_worker();
    let s = st.session.clone().unwrap();
    assert_eq!((s.channel, s.lead()), (1, "V1"));
    // A missing record is an error in the status line, not a crash.
    st.start_wfdb(Path::new("no/such/record.hea"));
    st.wait_for_worker();
    assert!(st.error.is_some() && st.session.is_some());
}

