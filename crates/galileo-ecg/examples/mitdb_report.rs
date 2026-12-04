//! The N = 1 pipeline on real MIT-BIH records.
//!
//! Download `<rec>.hea`, `<rec>.dat`, `<rec>.atr` from
//! https://physionet.org/files/mitdb/1.0.0/ into `data/mitdb/`, then
//! `cargo run --release -p galileo-ecg --example mitdb_report -- 100 119`.

use galileo_core::Config;
use galileo_ecg::mitdb::{evaluate_full, Adapt, Options, BASELINE};
use galileo_ecg::wfdb::{is_beat, symbol, Record};
use galileo_ecg::Wavelet1DSensor;
use std::collections::BTreeMap;
use std::path::Path;

fn main() {
    let records: Vec<String> = std::env::args().skip(1).collect();
    let records = if records.is_empty() { vec!["100".into(), "119".into()] } else { records };
    let baseline = std::env::var("GALILEO_BASELINE").ok().map_or(BASELINE, |v| v.parse().expect("baseline"));
    let mut sensor = Wavelet1DSensor::default();
    // Comparison hooks: GALILEO_APPROX=0 drops a4 tokens; GALILEO_DC=0 keeps the mean; GALILEO_BINS=10.
    if std::env::var("GALILEO_APPROX").is_ok_and(|v| v == "0") {
        sensor.approx = false;
    }
    if std::env::var("GALILEO_DC").is_ok_and(|v| v == "0") {
        sensor.remove_dc = false;
    }
    if let Ok(v) = std::env::var("GALILEO_BINS") {
        sensor.bins = v.parse().expect("bins");
    }
    // Reading options: GALILEO_RANK=k, GALILEO_RR=1, GALILEO_ADAPT=ceiling:400 or phase:400:50.
    let mut opts = Options::default();
    if let Ok(v) = std::env::var("GALILEO_RANK") {
        opts.rank = v.parse().expect("rank");
    }
    if let Ok(v) = std::env::var("GALILEO_RR") {
        opts.rr = (v == "1").then(Default::default);
    }
    if let Ok(v) = std::env::var("GALILEO_ADAPT") {
        let f: Vec<usize> = v.split(':').skip(1).map(|x| x.parse().expect("number")).collect();
        opts.adapt = match v.split(':').next() {
            Some("ceiling") => Adapt::Ceiling { window: f[0] },
            Some("phase") => Adapt::Phase { window: f[0], every: f[1] },
            _ => Adapt::Off,
        };
    }
    println!("options {opts:?}");
    for name in records {
        let rec = match Record::open(&Path::new("data/mitdb").join(&name)) {
            Ok(r) => r,
            Err(e) => {
                println!("record {name}: {e}");
                continue;
            }
        };
        let s = &rec.signals[0];
        let (lo, hi) = s.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let mut counts: BTreeMap<char, usize> = BTreeMap::new();
        for &(_, c) in rec.annotations.iter().filter(|a| is_beat(a.1)) {
            *counts.entry(symbol(c)).or_default() += 1;
        }
        println!("=== record {name}");
        println!(
            "loader  fs {} Hz  {} samples ({:.1} min)  lead {} gain {} baseline {}  first value + checksum verified",
            rec.fs,
            s.len(),
            s.len() as f64 / rec.fs / 60.0,
            rec.channels[0].name,
            rec.channels[0].gain,
            rec.channels[0].baseline
        );
        println!("        {}: {lo:.3} .. {hi:.3} mV   beat annotations {counts:?}", rec.channels[0].name);
        let (e, _) = evaluate_full(&rec, 0, &sensor, Config::default(), baseline, &opts, &|_, _| {});
        // GALILEO_DUMP=dir writes every beat's verdict (sample, code, flagged slots) to dir/<rec>.txt.
        if let Ok(dir) = std::env::var("GALILEO_DUMP") {
            let lines: Vec<String> = e.beats.iter().map(|b| format!("{} {} {:?}", b.sample, b.code, b.flagged)).collect();
            std::fs::write(Path::new(&dir).join(format!("{name}.txt")), lines.join("\n")).expect("dump");
        }
        let m = &e.map;
        println!(
            "map     {} N beats, trained through sample {} ({:.1} min); tokens used {} of {}; real {} imaginary {} warp {:.4} round trip {:.1e}",
            baseline,
            e.trained_through,
            e.trained_through as f64 / rec.fs / 60.0,
            e.tokens_used,
            m.concepts - 2,
            m.real_axes,
            m.imaginary_axes,
            m.warp,
            m.round_trip.relative()
        );
        let f = &e.fit;
        let bands = ["a4", "d4", "d3", "d2", "d1"];
        let clamp: Vec<String> = (0..bands.len())
            .map(|b| {
                let note = if b == 0 && !sensor.approx { ", not tokenized" } else { "" };
                format!("{} {}/{} (max |bin| {}{note})", bands[b], f.clamped[b], f.coefficients[b], f.max_bin[b])
            })
            .collect();
        println!("fit     clamped at ±{}: {}", sensor.bins, clamp.join(", "));
        println!(
            "        max |decode − x| {:.3} mV (vs tokenized bands {:.3} mV); mean level before P {:+.3} mV; mean R above it {:.3} mV",
            f.max_error, f.max_error_kept, f.mean_level, f.mean_r
        );
        println!("\n  label  beats  flagged ANOMALY");
        for (code, (n, k)) in e.breakdown() {
            println!("  {:>5}  {:>5}  {:>5}  ({:.1}%)", symbol(code), n, k, 100.0 * k as f64 / n as f64);
        }
        let ((tp, pos), (tn, neg)) = e.sens_spec();
        let pct = |a: usize, b: usize| if b == 0 { f64::NAN } else { 100.0 * a as f64 / b as f64 };
        println!(
            "\n  sensitivity (non-N flagged) {tp}/{pos} = {:.1}%   specificity (N not flagged) {tn}/{neg} = {:.1}%   skipped {}",
            pct(tp, pos),
            pct(tn, neg),
            e.skipped
        );
        // Does specificity drift across the strip?
        let quarters: Vec<String> = e.quarter_specificity().iter().map(|&(a, b)| format!("{:.1}%", pct(a, b))).collect();
        println!("  specificity by quarter of the remaining strip: {}\n", quarters.join(", "));
    }
}
