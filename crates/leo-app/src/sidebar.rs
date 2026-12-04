//! The left sidebar: record card, metrics, specificity drift, annotation
//! breakdown and the filterable beat navigator.

use crate::app::{AppState, Filter};
use crate::session::{Session, Source};
use crate::theme;
use eframe::egui::{self, RichText, Sense, Stroke, StrokeKind, Vec2};
use galileo_ecg::mitdb::NORMAL;

fn pct(a: usize, b: usize) -> String {
    if b == 0 {
        "—".into()
    } else {
        format!("{:.1}%", 100.0 * a as f64 / b as f64)
    }
}

fn row(ui: &mut egui::Ui, key: &str, value: impl Into<String>) {
    ui.label(RichText::new(key).color(theme::MUTED));
    ui.label(RichText::new(value.into()).color(theme::TEXT));
    ui.end_row();
}

/// Draw the sidebar.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    let Some(s) = st.session.clone() else {
        theme::section(ui, "Record");
        theme::note(ui, if st.worker.busy() { "Evaluating…" } else { "No record loaded." });
        return;
    };
    let list_min = 270.0;
    egui::ScrollArea::vertical()
        .id_salt("summary")
        .max_height((ui.available_height() - list_min).max(160.0))
        .auto_shrink([false, true])
        .show(ui, |ui| summary(ui, st, &s));
    navigator(ui, st, &s);
}

fn summary(ui: &mut egui::Ui, st: &mut AppState, s: &Session) {
    theme::section(ui, "Record / Patient");
    ui.horizontal(|ui| {
        ui.label(RichText::new(&s.name).strong().size(16.0).color(theme::TEXT));
        if s.checksum_verified {
            theme::chip(ui, "CHECKSUM VERIFIED", egui::Color32::from_rgb(0x1f, 0x3a, 0x2b), theme::OK)
                .on_hover_text("Header first value and 16-bit checksum match the decoded samples");
        } else if matches!(s.source, Source::Synthetic { .. }) {
            theme::chip(ui, "SYNTHETIC", theme::RAISED, theme::MUTED);
        }
    });
    let ch = &s.record.channels[s.channel];
    let secs = s.duration();
    egui::Grid::new("card").num_columns(2).spacing([14.0, 1.0]).show(ui, |ui| {
        row(ui, "Sampling rate", format!("{} Hz", s.record.fs));
        row(ui, "Duration", format!("{:.0} min {:02.0} s ({} samples)", (secs / 60.0).floor(), secs % 60.0, s.signal().len()));
        row(ui, "Lead", format!("{} ({} of {})", ch.name, s.channel + 1, s.record.channels.len()));
        row(ui, "Gain / baseline", format!("{} adu/mV · {} adu", ch.gain, ch.baseline));
        row(ui, "N=1 baseline", format!("{} N beats → {:.1} min", s.baseline, s.eval.trained_through as f64 / s.record.fs / 60.0));
    });

    theme::section(ui, "Metrics");
    let ((tp, pos), (tn, neg)) = s.eval.sens_spec();
    let flagged = s.eval.beats.iter().filter(|b| !b.flagged.is_empty()).count();
    ui.columns(2, |c| {
        big(&mut c[0], "Sensitivity", &pct(tp, pos), &format!("{tp}/{pos} non-N flagged"));
        big(&mut c[1], "Specificity", &pct(tn, neg), &format!("{tn}/{neg} N passed"));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Evaluated").color(theme::MUTED));
        ui.label(RichText::new(s.eval.beats.len().to_string()).color(theme::TEXT));
        ui.label(RichText::new("· Flagged").color(theme::MUTED));
        ui.label(RichText::new(format!("{flagged} ({})", pct(flagged, s.eval.beats.len()))).color(theme::ACCENT));
        if s.eval.skipped > 0 {
            ui.label(RichText::new(format!("· {} skipped", s.eval.skipped)).color(theme::MUTED));
        }
    });

    theme::section(ui, "Specificity drift (Q1–Q4)");
    let q = s.eval.quarter_specificity();
    ui.horizontal(|ui| {
        for (k, &(ok, n)) in q.iter().enumerate() {
            let frac = if n == 0 { 0.0 } else { ok as f32 / n as f32 };
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new(format!("Q{}", k + 1)).small().color(theme::MUTED));
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(66.0, 28.0), Sense::hover());
                let p = ui.painter();
                p.rect_filled(rect, 0.0, theme::CANVAS);
                // Bar from 50 % to 100 % so drift is visible.
                let h = ((frac - 0.5) / 0.5).clamp(0.0, 1.0) * rect.height();
                let bar = egui::Rect::from_min_max(egui::pos2(rect.left(), rect.bottom() - h), rect.max);
                let color = if frac >= 0.9 { theme::OK } else if frac >= 0.75 { theme::BANDS[2] } else { theme::ACCENT };
                p.rect_filled(bar, 0.0, color.gamma_multiply(0.55));
                p.text(rect.center(), egui::Align2::CENTER_CENTER, pct(ok, n), egui::FontId::monospace(11.5), theme::TEXT);
                p.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
                resp.on_hover_text(format!("Quarter {} of the N beats after the baseline: {ok}/{n} not flagged (bar: 50–100 %)", k + 1));
            });
        }
    });

    theme::section(ui, "Annotation breakdown");
    let br = s.eval.breakdown();
    egui::Grid::new("breakdown").num_columns(4).striped(true).spacing([22.0, 1.0]).show(ui, |ui| {
        for h in ["Label", "Beats", "Flagged", "%"] {
            ui.label(RichText::new(h).small().strong().color(theme::MUTED));
        }
        ui.end_row();
        for code in s.codes() {
            let (n, k) = br[&code];
            let tint = if code == NORMAL { theme::TEXT } else { theme::ACCENT };
            if ui.selectable_label(st.filter == Filter::Label(code), RichText::new(s.label(code)).strong().color(tint)).clicked() {
                st.set_filter(Filter::Label(code));
            }
            ui.label(RichText::new(n.to_string()).monospace());
            ui.label(RichText::new(k.to_string()).monospace());
            ui.label(RichText::new(pct(k, n)).monospace());
            ui.end_row();
        }
    });
}

fn big(ui: &mut egui::Ui, title: &str, value: &str, sub: &str) {
    ui.label(RichText::new(title).small().color(theme::MUTED));
    ui.add_space(-4.0);
    ui.label(RichText::new(value).size(21.0).strong().color(theme::TEXT));
    ui.label(RichText::new(sub).small().color(theme::MUTED));
}

fn navigator(ui: &mut egui::Ui, st: &mut AppState, s: &Session) {
    theme::section(ui, "Beat navigator");
    ui.horizontal_wrapped(|ui| {
        let mut f = st.filter;
        ui.selectable_value(&mut f, Filter::All, "All");
        ui.selectable_value(&mut f, Filter::Flagged, RichText::new("Flagged").color(theme::ACCENT));
        for code in s.codes() {
            ui.selectable_value(&mut f, Filter::Label(code), s.label(code));
        }
        if f != st.filter {
            st.set_filter(f);
        }
    });
    let list = st.filtered();
    theme::note(ui, format!("{} beats", list.len()));
    let row_h = 22.0;
    let mut area = egui::ScrollArea::vertical().id_salt("beats").auto_shrink([false, false]);
    if std::mem::take(&mut st.scroll_list) {
        if let Some(k) = st.selected.and_then(|i| list.iter().position(|&j| j == i)) {
            let spacing = ui.spacing().item_spacing.y;
            area = area.vertical_scroll_offset(((k as f32) * (row_h + spacing) - 3.0 * row_h).max(0.0));
        }
    }
    let mut clicked = None;
    area.show_rows(ui, row_h, list.len(), |ui, range| {
        for &i in &list[range] {
            let b = &s.eval.beats[i];
            let flagged = !b.flagged.is_empty();
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), row_h), Sense::click());
            let p = ui.painter();
            let sel = st.selected == Some(i);
            if sel {
                p.rect_filled(rect, 0.0, theme::ACCENT_DARK);
            } else if resp.hovered() {
                p.rect_filled(rect, 0.0, theme::RAISED);
            }
            if flagged {
                p.rect_filled(egui::Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height())), 0.0, theme::ACCENT);
            }
            let t = b.sample as f64 / s.record.fs;
            let mono = egui::FontId::monospace(12.0);
            let y = rect.center().y;
            let at = |x: f32| egui::pos2(rect.left() + x, y);
            p.text(at(10.0), egui::Align2::LEFT_CENTER, format!("#{:<5}", i + 1), mono.clone(), theme::MUTED);
            p.text(at(64.0), egui::Align2::LEFT_CENTER, format!("{:02}:{:04.1}", (t / 60.0).floor() as u64, t % 60.0), mono.clone(), theme::TEXT);
            p.text(at(134.0), egui::Align2::LEFT_CENTER, s.label(b.code), egui::FontId::proportional(12.5), if b.code == NORMAL { theme::TEXT } else { theme::ACCENT });
            let (v, c) = if flagged { ("ANOMALY", theme::ACCENT) } else { ("normal", theme::DIM) };
            p.text(at(184.0), egui::Align2::LEFT_CENTER, v, egui::FontId::proportional(12.0), if sel { theme::TEXT } else { c });
            if flagged {
                p.text(egui::pos2(rect.right() - 6.0, y), egui::Align2::RIGHT_CENTER, format!("{} sl", b.flagged.len()), mono, theme::MUTED);
            }
            if resp.clicked() {
                clicked = Some(i);
            }
        }
    });
    if let Some(i) = clicked {
        st.select(i);
        st.scroll_list = false;
    }
}
