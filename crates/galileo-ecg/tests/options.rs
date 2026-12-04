//! The reading options: rank-order ceiling, RR-interval token and causal
//! drift adaptation. Numbers are the measured ones (400-beat baseline).

use galileo_core::Config;
use galileo_ecg::mitdb::{evaluate_full, Adapt, Options, RecordEval, RrBins, BASELINE};
use galileo_ecg::synth::{self, Kind, LEN};
use galileo_ecg::wfdb::Record;
use galileo_ecg::Wavelet1DSensor;
use std::path::Path;

fn read(rec: &Record, opts: &Options) -> RecordEval {
    evaluate_full(rec, 0, &Wavelet1DSensor::default(), Config::default(), BASELINE, opts, &|_, _| {}).0
}

fn flagged(e: &RecordEval, code: u8) -> (usize, usize) {
    e.breakdown().get(&code).copied().unwrap_or_default()
}

#[test]
fn rr_bins_are_fixed_and_clamped() {
    let rr = RrBins::default();
    assert_eq!(rr.count(), 46);
    assert_eq!((rr.bin(0.0), rr.bin(200.0), rr.bin(239.9), rr.bin(240.0)), (0, 0, 0, 1));
    assert_eq!((rr.bin(1000.0), rr.bin(2000.0), rr.bin(9000.0)), (20, 45, 45));
}

#[test]
fn a_rank_two_ceiling_hears_missed_beats_at_a_400_beat_baseline() {
    let rec = synth::record(1, 2, BASELINE, 30);
    let missed = synth::code(Kind::Missed);
    let original = read(&rec, &Options::original());
    assert_eq!(flagged(&original, missed), (30, 0), "one baseline outlier blinds the max ceiling");
    let ranked = read(&rec, &Options { rank: 2, ..Options::original() });
    assert_eq!(flagged(&ranked, missed), (30, 30));
    for kind in [Kind::Pvc, Kind::StElevation, Kind::Novel] {
        assert_eq!(flagged(&ranked, synth::code(kind)), (30, 30), "{kind:?}");
    }
    assert_eq!(flagged(&ranked, synth::code(Kind::Normal)), (150, 4), "specificity 146/150");
}

#[test]
fn adaptation_is_causal() {
    // Cutting the strip after a beat cannot change any earlier verdict.
    let full = synth::record(1, 2, BASELINE, 30);
    let keep = BASELINE + 170;
    let mut cut = full.clone();
    cut.annotations.truncate(keep);
    cut.signals[0].truncate(keep * LEN + 2);
    for adapt in [Adapt::Grow { every: 50 }, Adapt::Ceiling { window: 400 }, Adapt::Phase { window: 400, every: 50 }] {
        let opts = Options { rank: 2, rr: Some(RrBins::default()), adapt };
        let (a, b) = (read(&full, &opts), read(&cut, &opts));
        assert_eq!(b.beats.len(), 170);
        for (x, y) in a.beats.iter().zip(&b.beats) {
            assert_eq!((x.sample, &x.flagged), (y.sample, &y.flagged), "{adapt:?}");
        }
        assert!(a.adapted > 0);
    }
}

#[test]
fn record_100_rr_token_catches_every_atrial_beat() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/mitdb/100");
    if !base.with_extension("dat").exists() {
        eprintln!("data/mitdb/100 not downloaded; skipped");
        return;
    }
    let rec = Record::open(&base).unwrap();
    let original = read(&rec, &Options::original());
    let rr = read(&rec, &Options { rr: Some(RrBins::default()), ..Options::original() });
    assert_eq!((flagged(&original, 8), flagged(&rr, 8)), ((29, 22), (29, 29)), "A beats");
    assert_eq!((original.sens_spec().1, rr.sens_spec().1), ((1651, 1837), (1554, 1837)), "N passed");
}
