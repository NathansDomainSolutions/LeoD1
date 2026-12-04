//! Benchmark the reading options on MIT-BIH records and the synthetic
//! N = 1 patient, all with a 400-beat baseline.
//!
//! `cargo run --release -p galileo-ecg --example benchmark -- [records…]`
//! (default 100 119 208 213; records not in `data/mitdb/` are skipped).
//! `GALILEO_CONFIGS=original,rank3,…` limits the configurations.

use galileo_core::Config;
use galileo_ecg::mitdb::{evaluate_full, Adapt, Options, RecordEval, BASELINE, NORMAL};
use galileo_ecg::synth::{self, Kind};
use galileo_ecg::wfdb::Record;
use galileo_ecg::Wavelet1DSensor;
use std::path::Path;
use std::time::Instant;

fn configs() -> Vec<(String, Options)> {
    let rr = Some(Default::default());
    let mut v: Vec<(String, Options)> = vec![("original".into(), Options::original())];
    for k in [2, 3, 5, 9] {
        v.push((format!("rank{k}"), Options { rank: k, ..Options::original() }));
    }
    v.push(("rr".into(), Options { rr, ..Options::original() }));
    for k in [1, 3, 5] {
        v.push((format!("ceil400-rank{k}"), Options { rank: k, adapt: Adapt::Ceiling { window: 400 }, ..Options::original() }));
    }
    for (k, every) in [(1, 50), (3, 50), (5, 50), (3, 100)] {
        v.push((
            format!("phase400/{every}-rank{k}"),
            Options { rank: k, adapt: Adapt::Phase { window: 400, every }, ..Options::original() },
        ));
    }
    for k in [1, 2, 3] {
        v.push((format!("grow/200-rank{k}"), Options { rank: k, adapt: Adapt::Grow { every: 200 }, ..Options::original() }));
        v.push((format!("rr-grow/200-rank{k}"), Options { rank: k, rr, adapt: Adapt::Grow { every: 200 } }));
    }
    v.push(("rr-rank2".into(), Options { rank: 2, rr, ..Options::original() }));
    for k in [3, 5] {
        v.push((format!("rr-rank{k}"), Options { rank: k, rr, ..Options::original() }));
        v.push((
            format!("rr-phase400/50-rank{k}"),
            Options { rank: k, rr, adapt: Adapt::Phase { window: 400, every: 50 } },
        ));
    }
    match std::env::var("GALILEO_CONFIGS") {
        Ok(only) => {
            let keep: Vec<&str> = only.split(',').collect();
            v.into_iter().filter(|(n, _)| keep.contains(&n.as_str())).collect()
        }
        Err(_) => v,
    }
}

fn pct(a: usize, b: usize) -> String {
    if b == 0 {
        "—".into()
    } else {
        format!("{:.1}", 100.0 * a as f64 / b as f64)
    }
}

fn recall(e: &RecordEval, code: u8) -> String {
    e.breakdown().get(&code).map_or("—".into(), |&(n, k)| format!("{k}/{n}"))
}

fn main() {
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names = if names.is_empty() { ["100", "119", "208", "213"].map(String::from).to_vec() } else { names };
    let sensor = Wavelet1DSensor::default();
    let mut records: Vec<(String, Record)> = Vec::new();
    for n in &names {
        match Record::open(&Path::new("data/mitdb").join(n)) {
            Ok(r) => records.push((n.clone(), r)),
            Err(e) => eprintln!("record {n}: {e} (skipped)"),
        }
    }
    records.push(("synthetic".into(), synth::record(1, 2, BASELINE, 30)));
    println!(
        "{:<10} {:<22} {:>6} {:>6}  {:>9} {:>9} {:>9}  {:<27} {:>6} {:>5}",
        "record", "config", "sens%", "spec%", "V", "A", "F", "spec% Q1/Q2/Q3/Q4", "adapt", "s"
    );
    for (name, rec) in &records {
        for (label, opts) in configs() {
            let t = Instant::now();
            let (e, _) = evaluate_full(rec, 0, &sensor, Config::default(), BASELINE, &opts, &|_, _| {});
            let secs = t.elapsed().as_secs_f64();
            let ((tp, pos), (tn, neg)) = e.sens_spec();
            let q: Vec<String> = e.quarter_specificity().iter().map(|&(a, b)| pct(a, b)).collect();
            if name == "synthetic" {
                let kinds: Vec<String> = [Kind::Pvc, Kind::Missed, Kind::StElevation, Kind::Novel]
                    .iter()
                    .map(|&k| format!("{}={}", synth::code_name(synth::code(k)).unwrap_or("V"), recall(&e, synth::code(k))))
                    .collect();
                println!(
                    "{:<10} {:<22} {:>6} {:>6}  {:<29}  N {:>9}  {:>6} {:>5.1}",
                    name,
                    label,
                    pct(tp, pos),
                    pct(tn, neg),
                    kinds.join(" "),
                    recall(&e, NORMAL),
                    e.adapted,
                    secs
                );
            } else {
                println!(
                    "{:<10} {:<22} {:>6} {:>6}  {:>9} {:>9} {:>9}  {:<27} {:>6} {:>5.1}",
                    name,
                    label,
                    pct(tp, pos),
                    pct(tn, neg),
                    recall(&e, 5),
                    recall(&e, 8),
                    recall(&e, 6),
                    q.join(" / "),
                    e.adapted,
                    secs
                );
            }
        }
        println!();
    }
}
