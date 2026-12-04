//! Run the N = 1 ECG test and print the two-stage readout.
//!
//! `cargo run --release -p galileo-ecg --example n1_report`

use galileo_core::Config;
use galileo_ecg::eval::{run, Protocol};
use galileo_ecg::Wavelet1DSensor;

fn main() {
    let mut sensor = Wavelet1DSensor::default();
    // Exploration hook: GALILEO_STEPS="a4,d4,d3,d2,d1" overrides the fixed steps.
    if let Ok(v) = std::env::var("GALILEO_STEPS") {
        sensor.steps = v.split(',').map(|x| x.trim().parse().expect("step")).collect();
    }
    let mut protocol = Protocol::default();
    if let Ok(v) = std::env::var("GALILEO_PATIENT") {
        protocol.patient = v.parse().expect("patient seed");
    }
    if let Ok(v) = std::env::var("GALILEO_SEED") {
        protocol.seed = v.parse().expect("seed");
    }
    let e = run(&protocol, &sensor, Config::default());
    print!("{}", e.report());
    for kind in galileo_ecg::synth::Kind::ALL {
        let d: Vec<String> = e
            .beats
            .iter()
            .filter(|r| r.beat.kind == kind)
            .take(4)
            .map(|r| {
                format!(
                    "[{:.3e}, {:.3e}] direct [{:.3e}, {:.3e}]",
                    r.readout.d2[0], r.readout.d2[1], r.readout.direct_d2[0], r.readout.direct_d2[1]
                )
            })
            .collect();
        println!("d² {:<14} {}", kind.name(), d.join("  "));
    }
    println!("\nexamples (first beat of each kind):");
    let mut seen = std::collections::BTreeSet::new();
    for r in &e.beats {
        if !seen.insert(r.beat.kind) {
            continue;
        }
        let peak =
            r.heatmap.iter().enumerate().fold((0, 0.0f64), |m, (i, &v)| if v.abs() > m.1 { (i, v.abs()) } else { m });
        println!(
            "  {:<14} truth {:?}  flagged slots {:?}  heatmap peak at sample {}  verdict {}  | geometry d² = [{:.3e}, {:.3e}]  {}",
            r.beat.kind.name(),
            r.beat.truth,
            r.flagged,
            peak.0,
            r.verdict(),
            r.readout.d2[0],
            r.readout.d2[1],
            r.readout.verdict.label()
        );
    }
}
