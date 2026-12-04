//! Tab 1: the raw ECG strip on clinical paper, and the selected beat's
//! detail (waveform with Leo's decoded anomaly heatmap, and the per-slot
//! destructive drop against the patient's own ceiling).

use crate::app::AppState;
use crate::session::Session;
use crate::theme;
use eframe::egui::{self, Align2, Color32, FontId, PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use galileo_ecg::synth::{FS, LEN, R_AT};

/// Draw tab 1.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    let Some(s) = st.session.clone() else {
        empty(ui, st);
        return;
    };
    let h = ui.available_height();
    let pad = egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 10));
    egui::Panel::bottom("beat_detail")
        .frame(pad.fill(theme::BG))
        .resizable(true)
        .default_size((h * 0.52).max(220.0))
        .min_size(200.0)
        .show(ui, |ui| detail(ui, st, &s));
    egui::CentralPanel::default().frame(pad.fill(theme::CANVAS)).show(ui, |ui| strip(ui, st, &s));
}

/// Nothing loaded yet.
pub fn empty(ui: &mut egui::Ui, st: &AppState) {
    let rect = ui.available_rect_before_wrap();
    let msg = match (&st.progress, &st.error) {
        (Some((_, what)), _) => format!("{what}…"),
        (_, Some(e)) => e.clone(),
        _ => "Open a WFDB record or run the synthetic N=1 patient.".into(),
    };
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, msg, FontId::proportional(15.0), theme::MUTED);
}

fn mmss(t: f64) -> String {
    format!("{:02}:{:04.1}", (t / 60.0).floor() as u64, t % 60.0)
}

/// Fine and bold paper grid over `rect`, mapping seconds `t0..t1` and mV `v0..v1`.
fn paper(p: &egui::Painter, rect: Rect, (t0, t1): (f64, f64), (v0, v1): (f64, f64)) {
    p.rect_filled(rect, 0.0, theme::CANVAS);
    let x = |t: f64| rect.left() + ((t - t0) / (t1 - t0)) as f32 * rect.width();
    let y = |v: f64| rect.bottom() - ((v - v0) / (v1 - v0)) as f32 * rect.height();
    for (dt, dv, color) in [(0.04, 0.1, theme::GRID_MINOR), (0.2, 0.5, theme::GRID_MAJOR)] {
        let px_t = (dt / (t1 - t0)) as f32 * rect.width();
        let px_v = (dv / (v1 - v0)) as f32 * rect.height();
        if px_t >= 4.0 {
            let mut k = (t0 / dt).ceil() as i64;
            while (k as f64) * dt <= t1 {
                let xx = x(k as f64 * dt);
                p.line_segment([Pos2::new(xx, rect.top()), Pos2::new(xx, rect.bottom())], Stroke::new(1.0, color));
                k += 1;
            }
        }
        if px_v >= 4.0 {
            let mut k = (v0 / dv).ceil() as i64;
            while (k as f64) * dv <= v1 {
                let yy = y(k as f64 * dv);
                p.line_segment([Pos2::new(rect.left(), yy), Pos2::new(rect.right(), yy)], Stroke::new(1.0, color));
                k += 1;
            }
        }
    }
}

/// The record's vertical range on paper, rounded out to 0.5 mV.
fn mv_range(s: &Session) -> (f64, f64) {
    let (lo, hi) = s.range;
    let (lo, hi) = (lo.max(-5.0), hi.min(5.0));
    ((lo / 0.5).floor() * 0.5 - 0.25, (hi / 0.5).ceil() * 0.5 + 0.5)
}

fn strip(ui: &mut egui::Ui, st: &mut AppState, s: &Session) {
    let duration = s.duration();
    st.strip.clamp(duration);
    // Header: where we are and how to move.
    ui.horizontal(|ui| {
        ui.label(RichText::new("ECG STRIP").small().strong().color(theme::MUTED));
        ui.label(RichText::new(format!("{} · {}", s.lead(), s.name)).color(theme::TEXT));
        theme::note(ui, format!("{} – {} of {}", mmss(st.strip.start), mmss(st.strip.start + st.strip.span), mmss(duration)));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for span in [60.0, 30.0, 10.0, 5.0] {
                if ui.selectable_label((st.strip.span - span).abs() < 1e-6, format!("{span:.0} s")).clicked() {
                    let mid = st.strip.start + st.strip.span / 2.0;
                    st.strip.span = span;
                    st.strip.centre_on(mid, duration);
                }
            }
            theme::note(ui, "Drag to pan · Scroll to zoom · Click a beat · ←/→ step");
        });
    });
    let avail = ui.available_size();
    let (outer, response) = ui.allocate_exact_size(Vec2::new(avail.x, (avail.y - 26.0).max(80.0)), Sense::click_and_drag());
    let rect = Rect::from_min_max(outer.min + Vec2::new(40.0, 22.0), outer.max - Vec2::new(0.0, 18.0));
    let (v0, v1) = mv_range(s);
    let (t0, t1) = (st.strip.start, st.strip.start + st.strip.span);
    // Mouse.
    if response.dragged_by(PointerButton::Primary) || response.dragged_by(PointerButton::Secondary) {
        st.strip.start -= response.drag_delta().x as f64 / rect.width() as f64 * st.strip.span;
        st.strip.clamp(duration);
    }
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta);
        let wheel = if scroll.y != 0.0 { scroll.y } else { 0.0 };
        if wheel != 0.0 {
            let at = response.hover_pos().map_or(0.5, |p| ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64);
            let t_at = t0 + at * st.strip.span;
            st.strip.span *= (-wheel as f64 * 0.003).exp();
            st.strip.clamp(duration);
            st.strip.start = t_at - at * st.strip.span;
            st.strip.clamp(duration);
        }
        if scroll.x != 0.0 {
            st.strip.start -= scroll.x as f64 / rect.width() as f64 * st.strip.span;
            st.strip.clamp(duration);
        }
    }
    let (t0, t1) = if (t0, t1) != (st.strip.start, st.strip.start + st.strip.span) {
        (st.strip.start, st.strip.start + st.strip.span)
    } else {
        (t0, t1)
    };
    let p = ui.painter_at(outer);
    paper(&p, rect, (t0, t1), (v0, v1));
    let x = |t: f64| rect.left() + ((t - t0) / (t1 - t0)) as f32 * rect.width();
    let y = |v: f64| rect.bottom() - ((v - v0) / (v1 - v0)) as f32 * rect.height();
    // Axis labels: mV on the left, seconds below.
    let mut v = (v0 / 0.5).ceil() * 0.5;
    while v <= v1 {
        p.text(Pos2::new(rect.left() - 6.0, y(v)), Align2::RIGHT_CENTER, format!("{v:+.1}"), FontId::monospace(10.0), theme::MUTED);
        v += 0.5;
    }
    p.text(Pos2::new(outer.left() + 2.0, rect.top() - 4.0), Align2::LEFT_BOTTOM, "mV", FontId::proportional(10.0), theme::MUTED);
    let tick = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0].into_iter().find(|&d| (d / (t1 - t0)) as f32 * rect.width() >= 70.0).unwrap_or(60.0);
    let mut k = (t0 / tick).ceil() as i64;
    while k as f64 * tick <= t1 {
        let t = k as f64 * tick;
        p.text(Pos2::new(x(t), rect.bottom() + 3.0), Align2::CENTER_TOP, mmss(t), FontId::monospace(10.0), theme::MUTED);
        k += 1;
    }
    // Baseline region: the patient's own training beats.
    let fs = s.record.fs;
    let trained = s.eval.trained_through as f64 / fs;
    if trained > t0 {
        let r = Rect::from_min_max(Pos2::new(rect.left(), rect.top()), Pos2::new(x(trained.min(t1)), rect.bottom()));
        p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(0x5b, 0x8d, 0xef, 10));
        if trained < t1 {
            p.line_segment([Pos2::new(x(trained), rect.top()), Pos2::new(x(trained), rect.bottom())], Stroke::new(1.0, theme::BANDS[0]));
        }
        p.text(Pos2::new(rect.left() + 6.0, rect.bottom() - 6.0), Align2::LEFT_BOTTOM, "N=1 BASELINE (training)", FontId::proportional(10.0), theme::BANDS[0]);
    }
    // Selected beat's window.
    if let Some(b) = st.selected.and_then(|i| s.eval.beats.get(i)) {
        let c = b.sample as f64 / fs;
        let (a, z) = (c - R_AT as f64 / FS, c + (LEN - R_AT) as f64 / FS);
        if z > t0 && a < t1 {
            let r = Rect::from_min_max(Pos2::new(x(a).max(rect.left()), rect.top()), Pos2::new(x(z).min(rect.right()), rect.bottom()));
            p.rect_filled(r, 0.0, theme::accent_alpha(22));
            p.rect_stroke(r, 0.0, Stroke::new(1.0, theme::accent_alpha(120)), StrokeKind::Inside);
        }
    }
    // The trace: every sample when zoomed in, min/max per pixel column when not.
    let sig = s.signal();
    let i0 = ((t0 * fs).floor().max(0.0) as usize).min(sig.len());
    let i1 = (((t1 * fs).ceil() as usize) + 1).min(sig.len());
    let cols = rect.width().max(1.0) as usize;
    let stroke = Stroke::new(1.2, theme::TRACE);
    if i1 > i0 + 1 {
        if i1 - i0 <= 2 * cols {
            let pts: Vec<Pos2> = (i0..i1).map(|i| Pos2::new(x(i as f64 / fs), y(sig[i]))).collect();
            p.add(egui::Shape::line(pts, stroke));
        } else {
            let per = (i1 - i0) as f64 / cols as f64;
            let mut prev: Option<(f32, f32)> = None;
            for c in 0..cols {
                let a = i0 + (c as f64 * per) as usize;
                let z = (i0 + ((c + 1) as f64 * per) as usize).min(i1).max(a + 1);
                let (lo, hi) = sig[a..z].iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
                let xx = rect.left() + c as f32 + 0.5;
                let (ylo, yhi) = (y(lo), y(hi));
                let (ya, yb) = match prev {
                    Some((pl, ph)) => (yhi.min(pl), ylo.max(ph)),
                    None => (yhi, ylo),
                };
                p.line_segment([Pos2::new(xx, ya), Pos2::new(xx, yb.max(ya + 1.0))], stroke);
                prev = Some((yhi, ylo));
            }
        }
    }
    // Beat markers along the top: annotation symbol, coloured by Leo's verdict.
    let a = s.beats.partition_point(|b| (b.0 as f64) < t0 * fs);
    let z = s.beats.partition_point(|b| (b.0 as f64) <= t1 * fs);
    let visible = &s.beats[a..z];
    let dense = visible.len() as f32 > rect.width() / 14.0;
    let mut hits: Vec<(f32, usize)> = Vec::new();
    for &(sample, code) in visible {
        let xx = x(sample as f64 / fs);
        let eval = s.beat_at_sample(sample);
        let flagged = eval.is_some_and(|i| !s.eval.beats[i].flagged.is_empty());
        let selected = eval.is_some() && eval == st.selected;
        let color = match (eval, flagged) {
            (None, _) => theme::BANDS[0].gamma_multiply(0.7),
            (Some(_), true) => theme::ACCENT,
            (Some(_), false) => theme::DIM,
        };
        let top = outer.top() + 2.0;
        p.line_segment([Pos2::new(xx, rect.top()), Pos2::new(xx, rect.top() + 6.0)], Stroke::new(1.0, color));
        if flagged || selected {
            p.line_segment([Pos2::new(xx, rect.top()), Pos2::new(xx, rect.bottom())], Stroke::new(1.0, color.gamma_multiply(0.35)));
        }
        if !dense || flagged || selected {
            let g = p.layout_no_wrap(s.label(code), FontId::proportional(11.0), if flagged { theme::TEXT } else { color });
            let r = Rect::from_center_size(Pos2::new(xx, top + 8.0), g.size() + Vec2::new(6.0, 2.0));
            if flagged {
                p.rect_filled(r, 0.0, theme::ACCENT_DARK);
            }
            if selected {
                p.rect_stroke(r, 0.0, Stroke::new(1.0, theme::TEXT), StrokeKind::Outside);
            }
            p.galley(r.min + Vec2::new(3.0, 1.0), g, theme::TEXT);
        }
        if let Some(i) = eval {
            hits.push((xx, i));
        }
    }
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    // Click: select the nearest evaluated beat.
    let near = |at: Pos2| hits.iter().map(|&(xx, i)| ((xx - at.x).abs(), i)).filter(|h| h.0 < 14.0).min_by(|a, b| a.0.total_cmp(&b.0)).map(|h| h.1);
    if let Some(i) = response.hover_pos().and_then(near) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        let b = &s.eval.beats[i];
        response.clone().on_hover_text(format!(
            "{} at {} · {} · {} flagged slot(s)",
            s.label(b.code),
            mmss(b.sample as f64 / fs),
            b.verdict(),
            b.flagged.len()
        ));
    }
    if response.clicked() {
        if let Some(i) = response.interact_pointer_pos().and_then(near) {
            st.select(i);
            st.scroll_list = true;
        }
    }
    // Scroll bar.
    let mut start = st.strip.start;
    let max = (duration - st.strip.span).max(0.0);
    ui.spacing_mut().slider_width = ui.available_width() - 70.0;
    if ui.add(egui::Slider::new(&mut start, 0.0..=max.max(1e-9)).show_value(false).trailing_fill(false)).changed() {
        st.strip.start = start;
        st.strip.clamp(duration);
    }
}

/// Map `log10(1 + x)` for the drop chart (a display scale only).
fn lg(x: f64) -> f64 {
    (1.0 + x.max(0.0)).log10()
}

fn detail(ui: &mut egui::Ui, st: &mut AppState, s: &Session) {
    let Some(d) = st.detail.clone() else {
        theme::note(ui, "Select a beat in the strip or the navigator.");
        return;
    };
    let b = &s.eval.beats[d.beat];
    let flagged = !b.flagged.is_empty();
    // Readout line.
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("BEAT INSPECTOR").small().strong().color(theme::MUTED));
        ui.label(RichText::new(format!("#{}", d.beat + 1)).strong().color(theme::TEXT));
        if flagged {
            theme::chip(ui, "ANOMALY", theme::ACCENT_DARK, theme::TEXT);
        } else {
            theme::chip(ui, "NORMAL_SINUS", theme::RAISED, theme::OK);
        }
        ui.label(RichText::new(format!("Annotation {}", s.label(b.code))).color(theme::TEXT));
        theme::note(ui, format!("at {} (sample {})", mmss(b.sample as f64 / s.record.fs), b.sample));
        let slots = if flagged { b.flagged.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(", ") } else { "none".into() };
        ui.label(RichText::new(format!("Flagged slots: {slots}")).color(if flagged { theme::ACCENT } else { theme::MUTED }));
        ui.label(RichText::new(format!("Max excess over ceiling: {:+.3e}", b.max_excess)).monospace().color(theme::TEXT));
    });
    ui.add_space(4.0);
    let avail = ui.available_size();
    let left_w = (avail.x * 0.56).max(200.0);
    ui.horizontal_top(|ui| {
        let (r1, _) = ui.allocate_exact_size(Vec2::new(left_w - 8.0, avail.y - 4.0), Sense::hover());
        waveform(ui, r1, s, &d, b);
        let (r2, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), avail.y - 4.0), Sense::hover());
        drops(ui, r2, &resp, s, b);
    });
}

/// The beat's raw waveform with the decoded anomaly overlaid in red.
fn waveform(ui: &egui::Ui, outer: Rect, s: &Session, d: &crate::session::BeatDetail, b: &galileo_ecg::mitdb::BeatRead) {
    let p = ui.painter_at(outer);
    p.text(outer.min, Align2::LEFT_TOP, "Raw beat (mV) with Leo's explainable heatmap", FontId::proportional(11.0), theme::MUTED);
    let ly = outer.top() + 16.0;
    p.line_segment([Pos2::new(outer.left(), ly + 6.0), Pos2::new(outer.left() + 12.0, ly + 6.0)], Stroke::new(1.6, theme::TRACE));
    p.text(Pos2::new(outer.left() + 16.0, ly - 1.0), Align2::LEFT_TOP, "raw", FontId::proportional(10.5), theme::MUTED);
    p.rect_filled(Rect::from_min_size(Pos2::new(outer.left() + 48.0, ly + 1.0), Vec2::new(10.0, 9.0)), 0.0, theme::accent_alpha(110));
    p.text(Pos2::new(outer.left() + 62.0, ly - 1.0), Align2::LEFT_TOP, "inverse-wavelet decode() of the flagged slots", FontId::proportional(10.5), theme::MUTED);
    let rect = Rect::from_min_max(outer.min + Vec2::new(36.0, 38.0), outer.max - Vec2::new(4.0, 16.0));
    let mean = d.raw.iter().sum::<f64>() / d.raw.len() as f64;
    let over: Vec<f64> = d.heat.iter().map(|h| mean + h).collect();
    let (lo, hi) = d.raw.iter().chain(over.iter()).fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    let (v0, v1) = ((lo / 0.5).floor() * 0.5 - 0.1, (hi / 0.5).ceil() * 0.5 + 0.1);
    let ms = |i: usize| i as f64 / FS;
    let t1 = LEN as f64 / FS;
    paper(&p, rect, (0.0, t1), (v0, v1));
    let x = |i: f64| rect.left() + (i / LEN as f64) as f32 * rect.width();
    let y = |v: f64| rect.bottom() - ((v - v0) / (v1 - v0)) as f32 * rect.height();
    // Flagged slots as columns.
    let frame = s.sensor.frame as f64;
    for &k in &b.flagged {
        let a = (k as f64 - 1.0) * frame;
        let r = Rect::from_min_max(Pos2::new(x(a), rect.top()), Pos2::new(x(a + frame), rect.bottom()));
        p.rect_filled(r, 0.0, theme::accent_alpha(28));
    }
    // R peak.
    p.line_segment([Pos2::new(x(R_AT as f64), rect.top()), Pos2::new(x(R_AT as f64), rect.bottom())], Stroke::new(1.0, theme::BORDER));
    p.text(Pos2::new(x(R_AT as f64) + 3.0, rect.top() + 2.0), Align2::LEFT_TOP, "R", FontId::proportional(10.0), theme::MUTED);
    // Heat: translucent red between the window's mean and mean + decode.
    for (i, &h) in d.heat.iter().enumerate() {
        if h.abs() > 1e-12 {
            let xx = x(i as f64 + 0.5);
            p.line_segment([Pos2::new(xx, y(mean)), Pos2::new(xx, y(mean + h))], Stroke::new(rect.width() / LEN as f32 + 0.5, theme::accent_alpha(70)));
        }
    }
    let raw: Vec<Pos2> = d.raw.iter().enumerate().map(|(i, &v)| Pos2::new(x(i as f64 + 0.5), y(v))).collect();
    p.add(egui::Shape::line(raw, Stroke::new(1.6, theme::TRACE)));
    if !b.flagged.is_empty() {
        let mut seg: Vec<Pos2> = Vec::new();
        for (i, &h) in d.heat.iter().enumerate() {
            if h.abs() > 1e-12 {
                seg.push(Pos2::new(x(i as f64 + 0.5), y(mean + h)));
            } else if !seg.is_empty() {
                p.add(egui::Shape::line(std::mem::take(&mut seg), Stroke::new(2.0, theme::ACCENT)));
            }
        }
        if !seg.is_empty() {
            p.add(egui::Shape::line(seg, Stroke::new(2.0, theme::ACCENT)));
        }
    }
    let mut v = (v0 / 0.5).ceil() * 0.5;
    while v <= v1 {
        p.text(Pos2::new(rect.left() - 4.0, y(v)), Align2::RIGHT_CENTER, format!("{v:+.1}"), FontId::monospace(10.0), theme::MUTED);
        v += 0.5;
    }
    for k in (0..=LEN).step_by(50) {
        let label = format!("{:.0} ms", (ms(k) - R_AT as f64 / FS) * 1000.0);
        p.text(Pos2::new(x(k as f64), rect.bottom() + 2.0), Align2::CENTER_TOP, label, FontId::monospace(10.0), theme::MUTED);
    }
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
}

/// Per-slot destructive drop against the patient's own ceiling.
fn drops(ui: &egui::Ui, outer: Rect, resp: &egui::Response, s: &Session, b: &galileo_ecg::mitdb::BeatRead) {
    let p = ui.painter_at(outer);
    p.text(outer.min, Align2::LEFT_TOP, "Destructive drop vs. patient ceiling, per slot", FontId::proportional(11.0), theme::MUTED);
    // Legend on its own row under the title, drawn (not glyphs), left to
    // right, so it never collides with the title at any panel width.
    let ly = outer.top() + 16.0;
    let mut lx = outer.left();
    for (label, color, tick) in [("ceiling", theme::OK, true), ("drop", theme::DIM, false), ("over ceiling", theme::ACCENT, false)] {
        let sw = if tick {
            Rect::from_min_size(Pos2::new(lx, ly + 5.0), Vec2::new(10.0, 2.0))
        } else {
            Rect::from_min_size(Pos2::new(lx + 2.0, ly + 1.0), Vec2::new(7.0, 9.0))
        };
        p.rect_filled(sw, 0.0, color);
        lx += 14.0;
        let g = p.layout_no_wrap(label.into(), FontId::proportional(10.5), theme::MUTED);
        let w = g.size().x;
        p.galley(Pos2::new(lx, ly - 1.0), g, theme::MUTED);
        lx += w + 14.0;
    }
    p.text(Pos2::new(lx + 6.0, ly - 1.0), Align2::LEFT_TOP, "· log₁₀(1 + x) scale", FontId::proportional(10.5), theme::MUTED);
    let rect = Rect::from_min_max(outer.min + Vec2::new(34.0, 38.0), outer.max - Vec2::new(4.0, 16.0));
    p.rect_filled(rect, 0.0, theme::CANVAS);
    let slots = s.sensor.slots();
    let ceil = |k: usize| s.eval.ceiling.get(k).copied().unwrap_or(0.0);
    let drop = |k: usize| b.drop.get(k).copied().unwrap_or(0.0);
    let top = (1..=slots).map(|k| lg(drop(k)).max(lg(ceil(k)))).fold(1.0f64, f64::max).ceil();
    let y = |v: f64| rect.bottom() - (v / top) as f32 * rect.height();
    for dec in 0..=top as i64 {
        let yy = y(dec as f64);
        p.line_segment([Pos2::new(rect.left(), yy), Pos2::new(rect.right(), yy)], Stroke::new(1.0, theme::GRID_MINOR));
        p.text(Pos2::new(rect.left() - 4.0, yy), Align2::RIGHT_CENTER, format!("1e{dec}"), FontId::monospace(9.5), theme::MUTED);
    }
    let w = rect.width() / slots as f32;
    let mut hover: Option<usize> = None;
    for k in 1..=slots {
        let x0 = rect.left() + (k - 1) as f32 * w;
        let over = drop(k) > ceil(k);
        let bar = Rect::from_min_max(Pos2::new(x0 + w * 0.18, y(lg(drop(k)))), Pos2::new(x0 + w * 0.82, rect.bottom()));
        p.rect_filled(bar, 0.0, if over { theme::ACCENT } else { theme::DIM });
        let cy = y(lg(ceil(k)));
        p.line_segment([Pos2::new(x0 + 1.0, cy), Pos2::new(x0 + w - 1.0, cy)], Stroke::new(2.0, theme::OK));
        if k % 4 == 0 || k == 1 {
            p.text(Pos2::new(x0 + w / 2.0, rect.bottom() + 2.0), Align2::CENTER_TOP, k.to_string(), FontId::monospace(9.5), theme::MUTED);
        }
        if resp.hover_pos().is_some_and(|h| h.x >= x0 && h.x < x0 + w && rect.contains(h)) {
            hover = Some(k);
            p.rect_stroke(Rect::from_min_max(Pos2::new(x0, rect.top()), Pos2::new(x0 + w, rect.bottom())), 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
        }
    }
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    if let Some(k) = hover {
        let r = s.sensor.slot_samples(k as u32);
        resp.clone().on_hover_text(format!(
            "Slot {k} (samples {}–{}, {:+.0}…{:+.0} ms from R)\ndrop      {:.4e}\nceiling   {:.4e}\nexcess    {:+.4e}{}",
            r.start,
            r.end - 1,
            (r.start as f64 - R_AT as f64) / FS * 1000.0,
            (r.end as f64 - R_AT as f64) / FS * 1000.0,
            drop(k),
            ceil(k),
            drop(k) - ceil(k),
            if drop(k) > ceil(k) { "   ← broke the N=1 baseline" } else { "" }
        ));
    }
}
