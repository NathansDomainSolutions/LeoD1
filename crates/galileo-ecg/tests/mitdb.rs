//! Real MIT-BIH records, if present in `data/mitdb/` (gitignored; download
//! `100` and `119` from https://physionet.org/files/mitdb/1.0.0/). Without
//! the files these tests print a note and pass.

use galileo_core::Config;
use galileo_ecg::mitdb::{evaluate, BASELINE};
use galileo_ecg::wfdb::{is_beat, symbol, Record};
use galileo_ecg::Wavelet1DSensor;
use std::collections::BTreeMap;
use std::path::Path;

fn open(name: &str) -> Option<Record> {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/mitdb").join(name);
    if !base.with_extension("dat").exists() {
        eprintln!("data/mitdb/{name}.* not downloaded; skipped");
        return None;
    }
    Some(Record::open(&base).expect("header first value and checksum must match"))
}

fn beat_counts(r: &Record) -> BTreeMap<char, usize> {
    let mut c = BTreeMap::new();
    for &(_, code) in r.annotations.iter().filter(|a| is_beat(a.1)) {
        *c.entry(symbol(code)).or_default() += 1;
    }
    c
}

#[test]
fn records_load_in_millivolts_with_physionets_beat_counts() {
    for (name, want) in [("100", vec![('A', 33), ('N', 2239), ('V', 1)]), ("119", vec![('N', 1543), ('V', 444)])] {
        let Some(r) = open(name) else { continue };
        assert_eq!((r.fs, r.signals[0].len(), r.channels[0].name.as_str()), (360.0, 650_000, "MLII"));
        assert_eq!(beat_counts(&r), want.into_iter().collect());
        // Physical units: an R wave is around a millivolt, not an ADC count or [0, 1].
        let (lo, hi) = r.signals[0].iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(lo < -1.0 && hi > 1.0 && hi < 5.0, "{lo}..{hi}");
    }
}

#[test]
fn record_119_pvcs_are_all_flagged_out_of_the_box() {
    let Some(r) = open("119") else { return };
    let e = evaluate(&r, 0, &Wavelet1DSensor::default(), Config::default(), BASELINE);
    let (n, k) = e.breakdown()[&5];
    assert_eq!(k, n, "V beats flagged {k}/{n}");
}
