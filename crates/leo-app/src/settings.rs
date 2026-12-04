//! Settings: the evaluation protocol, and (read-only) the sensor and the
//! manifold's fixed constants.

use crate::app::AppState;
use crate::theme;
use eframe::egui::{self, RichText};
use galileo_core::Config;

fn row(ui: &mut egui::Ui, k: &str, v: String) {
    ui.label(RichText::new(k).color(theme::MUTED));
    ui.label(RichText::new(v).monospace().color(theme::TEXT));
    ui.end_row();
}

/// Draw the Settings window's contents.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        theme::section(ui, "N = 1 protocol");
        ui.horizontal(|ui| {
            ui.label("Baseline N beats");
            ui.add(egui::DragValue::new(&mut st.baseline).range(20..=5000).speed(5));
        });
        theme::note(ui, "The patient's first N normal beats train the manifold in one unlabelled Hebbian pass; every later beat is read against them.");
        theme::section(ui, "Reading options (benchmarked; see README)");
        ui.horizontal(|ui| {
            ui.label("Ceiling rank k");
            ui.add(egui::DragValue::new(&mut st.options.rank).range(1..=20));
        });
        theme::note(ui, "Per slot, the k-th largest baseline drop (k = 1: the largest). k = 2 recovers synthetic missed beats at a 400-beat baseline but lowers specificity on real records.");
        let mut rr = st.options.rr.is_some();
        if ui.checkbox(&mut rr, "RR-interval token (40 ms bins, 200–2000 ms, slot 1)").changed() {
            st.options.rr = rr.then(Default::default);
        }
        let grow = matches!(st.options.adapt, galileo_ecg::mitdb::Adapt::Grow { .. });
        let mut on = grow;
        if ui.checkbox(&mut on, "Follow drift: relearn from baseline + passed beats every 200 beats (causal)").changed() {
            st.options.adapt = if on { galileo_ecg::mitdb::Adapt::Grow { every: 200 } } else { galileo_ecg::mitdb::Adapt::Off };
        }
        if ui.button("Original reading").on_hover_text("k = 1, no RR token, no adaptation").clicked() {
            st.options = galileo_ecg::mitdb::Options::original();
        }
        let busy = st.worker.busy();
        if ui.add_enabled(!busy, egui::Button::new("Re-evaluate with these settings")).clicked() {
            st.rerun();
        }

        theme::section(ui, "Wavelet sensor (fixed, training-free)");
        let s = crate::session::sensor();
        egui::Grid::new("sensor").num_columns(2).spacing([14.0, 3.0]).show(ui, |ui| {
            row(ui, "Window", format!("{} samples @ 250 Hz, R at 100", s.len));
            row(ui, "Haar levels", s.levels.to_string());
            row(ui, "Slot", format!("{} samples (32 ms)", s.frame));
            row(ui, "Segments", s.segments.to_string());
            row(ui, "Bins", format!("−{0}..=+{0}", s.bins));
            row(ui, "Steps a4 d4 d3 d2 d1 (mV)", format!("{:?}", s.steps));
            row(ui, "Remove window DC", s.remove_dc.to_string());
            row(ui, "Vocabulary", galileo_core::Sensor::vocabulary(&s).to_string());
        });

        theme::section(ui, "Manifold invariants (SPEC.md)");
        let c = Config::default();
        egui::Grid::new("config").num_columns(2).spacing([14.0, 3.0]).show(ui, |ui| {
            row(ui, "Tent kernel radius R", c.link_radius.to_string());
            row(ui, "Learning rate", c.learning_rate.to_string());
            row(ui, "Activation cut-off", c.activation_threshold.to_string());
            row(ui, "Criterion unit", c.criterion_distance.to_string());
            row(ui, "Phase reach / colors", format!("{} / {}", c.phase_reach, c.phase_colors));
            row(ui, "Phase order decay", c.order_decay.to_string());
        });
        theme::note(
            ui,
            "Single pass, no back-propagation, no divisive normalisation. Every eigenvalue is kept: real and imaginary axes. \
             The phase channel (START anchor, agreeing pairs) gives the verdict: a beat with any slot past the baseline's own \
             ceiling is ANOMALY.",
        );

        theme::section(ui, "Display");
        ui.checkbox(&mut st.camera.labels, "Label tokens in the manifold");
        ui.checkbox(&mut st.camera.auto_rotate, "Rotate the manifold");
        theme::note(ui, "F11: fullscreen · ←/→: previous / next beat in the navigator");
    });
}
