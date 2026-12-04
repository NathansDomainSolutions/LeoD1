//! Tab 2: the patient's non-Euclidean Galileo manifold in 3-D (ThoughtView).
//!
//! Three chosen axes of the space (real `1, 2, …` or imaginary `i1, i2, …`;
//! every axis is kept, the view only picks three) seen in perspective. Only
//! linked concepts are drawn (never-fired tokens sit together at one point).
//! Tokens are coloured by wavelet band; the selected beat's tokens are lit,
//! and those in its phase-flagged slots are red. Drag to rotate, scroll to
//! zoom, right-drag to pan, double-click to reset. The camera is a display
//! transform only; the space keeps its own origin and every axis.

use crate::app::AppState;
use crate::session::Session;
use crate::theme;
use eframe::egui::{self, Align2, Color32, FontId, PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use galileo_core::Sensor;

/// How the space is looked at.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    /// Rotation applied to the three chosen axes.
    pub rotation: [[f64; 3]; 3],
    /// Size multiplier (scroll).
    pub zoom: f64,
    /// Pan in screen points.
    pub pan: Vec2,
    /// The axes shown as X, Y, Z (0-based; real axes first, then imaginary).
    pub dims: [usize; 3],
    /// Show concept names.
    pub labels: bool,
    /// Keep turning slowly.
    pub auto_rotate: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            // A slight turn so the third axis is visible from the start.
            rotation: mul(&rot(0, -0.35), &rot(1, 0.55)),
            zoom: 1.0,
            pan: Vec2::ZERO,
            dims: [0, 1, 2],
            labels: true,
            auto_rotate: false,
        }
    }
}

/// Distance from the eye to the centre, in units of the cloud's radius.
const EYE: f64 = 3.2;

fn rot(axis: usize, a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

impl Camera {
    /// Turn about the screen's X (0) or Y (1) axis.
    pub fn rotate(&mut self, axis: usize, angle: f64) {
        self.rotation = mul(&rot(axis, angle), &self.rotation);
    }

    /// Back to the starting view (the chosen axes and labels stay).
    pub fn reset(&mut self) {
        let keep = (self.dims, self.labels, self.auto_rotate);
        *self = Camera::default();
        (self.dims, self.labels, self.auto_rotate) = keep;
    }

    /// The chosen axes, kept inside a space of `dims` axes. The choice
    /// itself is kept, so a later, larger space shows the chosen axes again.
    pub fn shown_dims(&self, dims: usize) -> [usize; 3] {
        self.dims.map(|d| d.min(dims.saturating_sub(1)))
    }

    /// Project a point of the unit cloud: screen position (relative to the
    /// centre, y down, in units of the view's half size) and depth.
    pub fn project(&self, p: [f64; 3]) -> Option<(f64, f64, f64)> {
        let r = &self.rotation;
        let q = [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
        ];
        let depth = EYE - q[2];
        (depth > 0.1).then(|| {
            let persp = EYE / depth;
            (q[0] * persp, -q[1] * persp, depth)
        })
    }
}

/// An axis's name: real axes 1, 2, …; imaginary axes i1, i2, ….
pub fn axis_name(k: usize, real: usize) -> String {
    if k < real {
        format!("{}", k + 1)
    } else {
        format!("i{}", k - real + 1)
    }
}

/// The three chosen axes of every concept, zoomed by one factor so the
/// farthest is at distance 1 (missing axes count as 0). A view transform
/// only: the space itself is untouched and keeps its own origin.
pub fn cloud(rows: &[&[f64]], dims: [usize; 3]) -> Vec<[f64; 3]> {
    let get = |r: &[f64], d: usize| r.get(d).copied().unwrap_or(0.0);
    let mut pts: Vec<[f64; 3]> = rows.iter().map(|r| [get(r, dims[0]), get(r, dims[1]), get(r, dims[2])]).collect();
    let radius = pts.iter().map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()).fold(1e-12, f64::max);
    for p in &mut pts {
        p.iter_mut().for_each(|x| *x /= radius);
    }
    pts
}

/// Which labels to show: take the boxes in priority order and keep each one
/// that overlaps none kept before it. A uniform grid keeps this linear.
pub fn declutter(boxes: &[Rect]) -> Vec<bool> {
    const CELL: f32 = 32.0;
    let mut grid: std::collections::HashMap<(i32, i32), Vec<Rect>> = std::collections::HashMap::new();
    let cells = |b: &Rect| {
        let (x0, y0) = ((b.min.x / CELL).floor() as i32, (b.min.y / CELL).floor() as i32);
        let (x1, y1) = ((b.max.x / CELL).floor() as i32, (b.max.y / CELL).floor() as i32);
        (x0..=x1).flat_map(move |x| (y0..=y1).map(move |y| (x, y)))
    };
    boxes
        .iter()
        .map(|b| {
            let free = cells(b).all(|k| grid.get(&k).is_none_or(|v| v.iter().all(|o| !o.intersects(*b))));
            if free {
                cells(b).for_each(|k| grid.entry(k).or_default().push(*b));
            }
            free
        })
        .collect()
}

/// Draw tab 2: the manifold, with the Geometry Inspector below it.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    let Some(s) = st.session.clone() else {
        crate::strip::empty(ui, st);
        return;
    };
    let pad = egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 8)).fill(theme::BG);
    let h = ui.available_height();
    egui::Panel::bottom("geometry")
        .frame(pad)
        .resizable(st.geometry_open)
        .default_size(if st.geometry_open { (h * 0.34).max(190.0) } else { 34.0 })
        .min_size(if st.geometry_open { 150.0 } else { 30.0 })
        .max_size(if st.geometry_open { h * 0.7 } else { 34.0 })
        .show(ui, |ui| geometry(ui, st, &s));
    egui::CentralPanel::default().frame(egui::Frame::new().fill(theme::CANVAS)).show(ui, |ui| cloud_view(ui, st, &s));
}

/// The Geometry Inspector: the map's report and its eigenvalue spectrum.
fn geometry(ui: &mut egui::Ui, st: &mut AppState, s: &Session) {
    ui.horizontal(|ui| {
        let text = if st.geometry_open { "GEOMETRY INSPECTOR  −" } else { "GEOMETRY INSPECTOR  +" };
        if ui.selectable_label(st.geometry_open, text).on_hover_text("Show or hide the map's report and spectrum").clicked() {
            st.geometry_open = !st.geometry_open;
        }
        let r = &s.eval.map;
        let rt = r.round_trip.passes();
        theme::note(ui, format!("{} concepts · {} real · {} imaginary · warp {:.4}", r.concepts, r.real_axes, r.imaginary_axes, r.warp));
        if rt {
            theme::chip(ui, "ROUND TRIP PASS", Color32::from_rgb(0x1f, 0x3a, 0x2b), theme::OK);
        } else {
            theme::chip(ui, "ROUND TRIP FAIL", theme::ACCENT_DARK, theme::TEXT);
        }
    });
    if !st.geometry_open {
        return;
    }
    let r = &s.eval.map;
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_width(300.0);
            egui::Grid::new("map").num_columns(2).spacing([14.0, 2.0]).show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(RichText::new(k).color(theme::MUTED));
                    ui.label(RichText::new(v).monospace().color(theme::TEXT));
                    ui.end_row();
                };
                row("Concepts", format!("{} ({} linked)", r.concepts, s.live.len()));
                row("Real axes (λ > 0)", r.real_axes.to_string());
                row("Imaginary axes (λ < 0)", r.imaginary_axes.to_string());
                row("Null axes", r.null_axes.to_string());
                row("Warp Σλ⁺ / Σλ", format!("{:.6}", r.warp));
                row("Round trip max|Δd²|/max|d²|", format!("{:.2e}", r.round_trip.relative()));
                row("Round trip RMS", format!("{:.2e}", r.round_trip.rms_error));
                row("Tokens used by baseline", format!("{} of {}", s.eval.tokens_used, s.sensor.vocabulary()));
                row("Phase links", format!("{} ({} KB)", s.manifold.phase.target.len(), s.manifold.phase.bytes() / 1024));
            });
        });
        ui.separator();
        let size = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(size.x, size.y.max(80.0)), Sense::hover());
        spectrum(ui, rect, &resp, &s.manifold.space.eigenvalues);
    });
}

/// Every eigenvalue, sorted, on a signed log axis (display only; the map
/// keeps every value as measured).
fn spectrum(ui: &egui::Ui, outer: Rect, resp: &egui::Response, ev: &[f64]) {
    let p = ui.painter_at(outer);
    p.text(outer.min, Align2::LEFT_TOP, "Eigenvalue spectrum · every axis kept · signed log₁₀ display", FontId::proportional(11.0), theme::MUTED);
    let rect = Rect::from_min_max(outer.min + Vec2::new(40.0, 18.0), outer.max - Vec2::new(4.0, 4.0));
    p.rect_filled(rect, 0.0, theme::CANVAS);
    if ev.is_empty() {
        return;
    }
    let max = ev.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
    let floor = max * 1e-12;
    let decades = 12.0;
    let f = |x: f64| x.signum() * (x.abs() / floor).max(1.0).log10();
    let mid = rect.center().y;
    let y = |v: f64| mid - (v / decades) as f32 * (rect.height() / 2.0 - 2.0);
    p.line_segment([Pos2::new(rect.left(), mid), Pos2::new(rect.right(), mid)], Stroke::new(1.0, theme::BORDER));
    let n = ev.len();
    let w = rect.width() / n as f32;
    for (k, &l) in ev.iter().enumerate() {
        let x = rect.left() + (k as f32 + 0.5) * w;
        let color = if l > 0.0 { theme::BANDS[0] } else { theme::ACCENT };
        p.line_segment([Pos2::new(x, mid), Pos2::new(x, y(f(l)))], Stroke::new(w.max(1.0), color));
    }
    for (v, label) in [(decades, format!("+{max:.1e}")), (0.0, "0".into()), (-decades, format!("−{max:.1e}"))] {
        p.text(Pos2::new(rect.left() - 4.0, y(v)), Align2::RIGHT_CENTER, label, FontId::monospace(9.0), theme::MUTED);
    }
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    if let Some(h) = resp.hover_pos().filter(|h| rect.contains(*h)) {
        let k = (((h.x - rect.left()) / w) as usize).min(n - 1);
        let (pos, neg) = (ev.iter().filter(|&&x| x > 0.0).count(), ev.iter().filter(|&&x| x < 0.0).count());
        resp.clone().on_hover_text(format!("λ[{k}] = {:+.6e}\n{pos} positive (real axes), {neg} negative (imaginary axes)", ev[k]));
    }
}

/// The 3-D cloud.
fn cloud_view(ui: &mut egui::Ui, st: &mut AppState, s: &Session) {
    let m = &s.manifold;
    let pts_all = &m.points;
    let (real, dims) = (pts_all.real_dims, pts_all.dims());
    egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 8)).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("NON-EUCLIDEAN MANIFOLD").small().strong().color(theme::MUTED));
            theme::note(ui, format!("{} linked tokens of {} · axes:", s.live.len(), m.n()));
            for a in 0..3 {
                let cur = st.camera.shown_dims(dims)[a];
                egui::ComboBox::from_id_salt(("axis", a)).width(56.0).selected_text(axis_name(cur, real)).show_ui(ui, |ui| {
                    for k in (0..real.min(12)).chain(real..dims.min(real + 12)) {
                        if ui.selectable_label(cur == k, axis_name(k, real)).clicked() {
                            st.camera.dims[a] = k;
                        }
                    }
                });
            }
            ui.checkbox(&mut st.camera.labels, "Labels");
            ui.checkbox(&mut st.camera.auto_rotate, "Rotate");
        });
        ui.horizontal_wrapped(|ui| {
            for (b, name) in ["a4", "d4", "d3", "d2", "d1"].iter().enumerate() {
                ui.label(RichText::new("■").color(theme::BANDS[b]));
                ui.label(RichText::new(*name).small().color(theme::MUTED));
            }
            ui.label(RichText::new("■").color(theme::TEXT));
            ui.label(RichText::new("in selected beat").small().color(theme::MUTED));
            ui.label(RichText::new("■").color(theme::ACCENT));
            ui.label(RichText::new("phase-flagged").small().color(theme::MUTED));
            theme::note(ui, "· Drag to rotate · Scroll to zoom · Double-click to reset");
        });
    });
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::CANVAS);
    let live = &s.live;
    if live.is_empty() {
        painter.text(rect.center(), Align2::CENTER_CENTER, "No linked concepts", FontId::proportional(14.0), theme::MUTED);
        return;
    }
    let shown = st.camera.shown_dims(dims);
    let cam = &mut st.camera;
    if response.dragged_by(PointerButton::Primary) {
        let delta = response.drag_delta();
        cam.rotate(1, delta.x as f64 * 0.008);
        cam.rotate(0, delta.y as f64 * 0.008);
    }
    if response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle) {
        cam.pan += response.drag_delta();
    }
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            cam.zoom = (cam.zoom * (scroll as f64 * 0.0015).exp()).clamp(0.15, 60.0);
        }
    }
    if response.double_clicked() {
        cam.reset();
    }
    if cam.auto_rotate {
        let dt = ui.input(|i| i.stable_dt).min(0.1) as f64;
        cam.rotate(1, 0.35 * dt);
        ui.ctx().request_repaint();
    }
    let pts = cloud(&live.iter().map(|&i| pts_all.row(i)).collect::<Vec<_>>(), shown);
    let px = rect.width().min(rect.height()) as f64 * 0.42 * st.camera.zoom;
    let centre = rect.center() + st.camera.pan;
    let to_screen = |x: f64, y: f64| centre + Vec2::new((x * px) as f32, (y * px) as f32);
    let projected: Vec<Option<(Pos2, f64)>> =
        pts.iter().map(|&p| st.camera.project(p).map(|(x, y, depth)| (to_screen(x, y), depth))).collect();
    draw_axes(&painter, &st.camera, shown, &to_screen, real);

    let detail = st.detail.as_ref();
    let active = |t: usize| detail.is_some_and(|d| d.active.binary_search(&(t as u32)).is_ok());
    let flagged = |t: usize| detail.is_some_and(|d| d.flagged_tokens.binary_search(&(t as u32)).is_ok());
    let tokens = m.tokens;
    let band = |t: usize| if t < tokens { s.sensor.parts(t as u32).0.min(4) } else { 4 };
    let name = |t: usize| if t < tokens { s.sensor.describe(t as u32) } else { m.anchors.get(t - tokens).cloned().unwrap_or_else(|| format!("#{t}")) };

    let mut order: Vec<usize> = (0..live.len()).filter(|&k| projected[k].is_some()).collect();
    order.sort_by(|&a, &b| {
        let (da, db) = (projected[a].map_or(0.0, |p| p.1), projected[b].map_or(0.0, |p| p.1));
        // Lit points last (on top), then far to near.
        (active(live[a]) as u8, flagged(live[a]) as u8).cmp(&(active(live[b]) as u8, flagged(live[b]) as u8)).then(db.total_cmp(&da))
    });
    let (near, far) = order.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &k| {
        let d = projected[k].map_or(0.0, |p| p.1);
        (lo.min(d), hi.max(d))
    });
    let mut mesh = egui::Mesh::default();
    for &k in &order {
        let Some((p, depth)) = projected[k] else { continue };
        let t = live[k];
        let fade = if far > near { ((depth - near) / (far - near)) as f32 } else { 0.0 };
        let persp = (EYE / depth) as f32;
        let base = theme::BANDS[band(t)];
        if flagged(t) {
            painter.rect_filled(Rect::from_center_size(p, Vec2::splat(13.0 * persp)), 0.0, theme::accent_alpha(45));
            mesh.add_colored_rect(Rect::from_center_size(p, Vec2::splat(6.0 * persp)), theme::ACCENT);
        } else if active(t) {
            mesh.add_colored_rect(Rect::from_center_size(p, Vec2::splat(6.0 * persp)), theme::TEXT);
            mesh.add_colored_rect(Rect::from_center_size(p, Vec2::splat(3.6 * persp)), base);
        } else {
            let dim = if detail.is_some() { 0.45 } else { 0.85 };
            let c = base.gamma_multiply(dim * (1.0 - 0.5 * fade));
            mesh.add_colored_rect(Rect::from_center_size(p, Vec2::splat(3.2 * persp)), c);
        }
    }
    painter.add(egui::Shape::mesh(mesh));

    // Labels: flagged, then active tokens.
    if st.camera.labels {
        let mut first: Vec<usize> = order.iter().rev().copied().filter(|&k| flagged(live[k])).collect();
        first.extend(order.iter().rev().copied().filter(|&k| active(live[k]) && !flagged(live[k])));
        first.retain(|&k| projected[k].is_some_and(|(p, _)| rect.contains(p)));
        first.truncate(160);
        let font = FontId::proportional(11.5);
        let galleys: Vec<_> = first
            .iter()
            .map(|&k| painter.layout_no_wrap(name(live[k]), font.clone(), if flagged(live[k]) { theme::ACCENT } else { theme::MUTED }))
            .collect();
        let boxes: Vec<Rect> = first
            .iter()
            .zip(&galleys)
            .map(|(&k, g)| Rect::from_min_size(projected[k].expect("kept").0 + Vec2::new(6.0, -g.size().y / 2.0), g.size()))
            .collect();
        for ((b, g), keep) in boxes.iter().zip(galleys).zip(declutter(&boxes)) {
            if keep {
                painter.galley(b.min, g, theme::TEXT);
            }
        }
    }
    // Hover: the token, its band and mass.
    let hovered = response.hover_pos().and_then(|at| {
        (0..live.len())
            .filter_map(|k| projected[k].map(|(p, _)| (k, p.distance(at))))
            .filter(|&(_, d)| d < 9.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k)
    });
    if let Some(k) = hovered {
        let t = live[k];
        let (p, _) = projected[k].expect("hovered points are projected");
        let text = format!(
            "{}  · mass √S = {:.4e}{}{}",
            name(t),
            m.lengths[t].max(0.0).sqrt(),
            if active(t) { " · in beat" } else { "" },
            if flagged(t) { " · FLAGGED" } else { "" }
        );
        let g = painter.layout_no_wrap(text, FontId::proportional(12.5), theme::TEXT);
        let b = Rect::from_min_size(p + Vec2::new(8.0, -g.size().y - 6.0), g.size()).expand(3.0);
        painter.rect_filled(b, 0.0, theme::RAISED);
        painter.rect_stroke(b, 0.0, Stroke::new(1.0, theme::ACCENT), StrokeKind::Inside);
        painter.galley(b.min + Vec2::splat(3.0), g, theme::TEXT);
    }
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
}

/// The three axes through the space's origin, named at their ends.
fn draw_axes(painter: &egui::Painter, cam: &Camera, dims: [usize; 3], to_screen: &dyn Fn(f64, f64) -> Pos2, real: usize) {
    for tick in -4..=4 {
        let t = f64::from(tick) * 0.25;
        for (a, b) in [([t, 0.0, -1.0], [t, 0.0, 1.0]), ([-1.0, 0.0, t], [1.0, 0.0, t])] {
            if let (Some(a), Some(b)) = (cam.project(a), cam.project(b)) {
                painter.line_segment([to_screen(a.0, a.1), to_screen(b.0, b.1)], Stroke::new(1.0, Color32::from_gray(30)));
            }
        }
    }
    for (a, &dim) in dims.iter().enumerate() {
        let mut tip = [0.0; 3];
        tip[a] = 1.05;
        let mut tail = [0.0; 3];
        tail[a] = -1.05;
        if let (Some(t), Some(b)) = (cam.project(tip), cam.project(tail)) {
            let (pt, pb) = (to_screen(t.0, t.1), to_screen(b.0, b.1));
            painter.line_segment([pb, pt], Stroke::new(1.0, Color32::from_rgb(0x2c, 0x2d, 0x31)));
            let color = if dim < real { theme::MUTED } else { theme::ACCENT };
            painter.text(pt, Align2::CENTER_CENTER, axis_name(dim, real), FontId::proportional(12.0), color);
        }
    }
    if let Some(o) = cam.project([0.0; 3]) {
        painter.rect_filled(Rect::from_center_size(to_screen(o.0, o.1), Vec2::splat(3.0)), 0.0, theme::BORDER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_keeps_the_origin_and_fits_the_unit_ball() {
        let rows: Vec<Vec<f64>> = vec![vec![2.0, 0.0, 0.0, 9.0], vec![0.0, -4.0, 0.0, 1.0], vec![1.0, 1.0, 1.0, 0.0]];
        let refs: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
        let c = cloud(&refs, [0, 1, 2]);
        assert_eq!(c[1], [0.0, -1.0, 0.0], "the farthest point is at distance 1, origin kept");
        assert_eq!(c[0], [0.5, 0.0, 0.0]);
        let c = cloud(&refs, [3, 0, 7]);
        let r = 85f64.sqrt();
        assert_eq!(c[0], [9.0 / r, 2.0 / r, 0.0], "a missing axis counts as 0");
    }

    #[test]
    fn projection_is_perspective_and_rotation_turns() {
        let mut cam = Camera { rotation: rot(0, 0.0), ..Camera::default() };
        let (x, y, depth) = cam.project([0.0, 0.0, 0.0]).unwrap();
        assert_eq!((x, y, depth), (0.0, 0.0, EYE));
        let near = cam.project([0.5, 0.0, 1.0]).unwrap();
        let far = cam.project([0.5, 0.0, -1.0]).unwrap();
        assert!(near.0 > far.0 && near.2 < far.2, "nearer points spread wider");
        cam.rotate(1, std::f64::consts::FRAC_PI_2);
        let turned = cam.project([1.0, 0.0, 0.0]).unwrap();
        assert!(turned.0.abs() < 1e-12, "a quarter turn about Y sends X into depth");
        assert_eq!(axis_name(0, 2), "1");
        assert_eq!(axis_name(3, 2), "i2");
    }

    #[test]
    fn declutter_keeps_the_first_and_drops_overlaps() {
        let r = |x: f32| Rect::from_min_size(Pos2::new(x, 0.0), Vec2::new(40.0, 12.0));
        assert_eq!(declutter(&[r(0.0), r(20.0), r(60.0)]), vec![true, false, true]);
    }

    #[test]
    fn reset_keeps_the_chosen_axes() {
        let mut cam = Camera { dims: [2, 0, 5], zoom: 7.0, ..Camera::default() };
        cam.reset();
        assert_eq!((cam.dims, cam.zoom), ([2, 0, 5], 1.0));
        assert_eq!(cam.shown_dims(3), [2, 0, 2], "a smaller space shows its last axis");
        assert_eq!(cam.dims, [2, 0, 5], "and the choice comes back with a larger one");
    }
}
