//! The eframe application: top bar, clinical sidebar on the left, the
//! tabbed clinical workspace in the centre, Settings when open, and a
//! status line.

use crate::app::{pick_record, AppState, Tab};
use crate::{settings, sidebar, strip, theme, view};
use eframe::egui::{self, Key, Modifiers, RichText, ViewportCommand};
use std::sync::Arc;

/// The Leo desktop application.
pub struct LeoApp {
    /// All state (testable without a window).
    pub state: AppState,
}

impl LeoApp {
    /// Create the app: apply the theme and start the first record.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply(&cc.egui_ctx);
        let mut state = AppState::new();
        let ctx = cc.egui_ctx.clone();
        let waker: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx.request_repaint());
        state.worker.set_waker(waker);
        state.start_default();
        LeoApp { state }
    }

    /// An app around existing state, without a native window.
    pub fn from_state(state: AppState) -> Self {
        LeoApp { state }
    }

    fn logo(ui: &mut egui::Ui) {
        let (mark, _) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::hover());
        let at = |x, y| mark.min + egui::vec2(x, y);
        let stroke = egui::Stroke::new(3.0, theme::ACCENT);
        // Leo's mark: an L whose foot carries one heartbeat (P, QRS, T).
        ui.painter().line_segment([at(4., 2.), at(4., 23.)], stroke);
        let foot = [(4., 23.), (10., 23.), (12., 20.), (14., 23.), (15., 23.), (17., 5.), (19., 26.), (21., 23.), (25., 23.)];
        ui.painter().add(egui::Shape::line(foot.iter().map(|&(x, y)| at(x, y)).collect(), stroke));
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let st = &mut self.state;
        let busy = st.worker.busy();
        ui.horizontal(|ui| {
            Self::logo(ui);
            ui.label(RichText::new("Leo").strong().size(24.0).color(theme::TEXT));
            ui.label(RichText::new("N=1 ECG WORKSTATION").small().color(theme::MUTED));
            ui.add_space(18.0);
            if ui.add_enabled(!busy, egui::Button::new("Open WFDB Record (.hea)…")).clicked() {
                if let Some(path) = pick_record() {
                    st.channel = 0;
                    st.start_wfdb(&path);
                }
            }
            if ui.add_enabled(!busy, egui::Button::new("Run Synthetic N=1")).clicked() {
                st.start_synthetic();
            }
            ui.separator();
            ui.label(RichText::new("Lead").color(theme::MUTED));
            let leads: Vec<String> =
                st.session.as_ref().map(|s| s.record.channels.iter().map(|c| c.name.clone()).collect()).unwrap_or_default();
            let mut ch = st.channel;
            ui.add_enabled_ui(!busy && leads.len() > 1, |ui| {
                egui::ComboBox::from_id_salt("lead")
                    .width(80.0)
                    .selected_text(leads.get(ch).cloned().unwrap_or_else(|| "—".into()))
                    .show_ui(ui, |ui| {
                        for (k, name) in leads.iter().enumerate() {
                            ui.selectable_value(&mut ch, k, name);
                        }
                    });
            });
            if ch != st.channel {
                st.set_channel(ch);
            }
            ui.label(RichText::new("Baseline").color(theme::MUTED));
            let r = ui.add_enabled(!busy, egui::DragValue::new(&mut st.baseline).range(20..=5000).speed(5).suffix(" beats"));
            let changed = st.session.as_ref().is_some_and(|s| s.baseline != st.baseline);
            if ui.add_enabled(!busy && changed, egui::Button::new("Apply")).on_hover_text("Re-train on the new baseline").clicked()
                || (r.lost_focus() && changed && ui.input(|i| i.key_pressed(Key::Enter)))
            {
                st.rerun();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(st.settings_open, "Settings").clicked() {
                    st.settings_open = !st.settings_open;
                }
            });
        });
    }

    fn status_line(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some((f, what)) = &self.state.progress {
                ui.add(egui::ProgressBar::new(*f).desired_width(160.0).corner_radius(0));
                ui.label(what);
                ui.spinner();
            } else {
                let color = if self.state.error.is_some() { theme::ACCENT } else { theme::MUTED };
                ui.add(egui::Label::new(RichText::new(&self.state.status).color(color)).truncate()).on_hover_text(&self.state.status);
            }
        });
    }

    /// F11 fullscreen, Esc leaves it, ←/→ step through the navigator.
    fn keyboard(&mut self, ctx: &egui::Context) {
        let typing = ctx.memory(|m| m.focused().is_some());
        let (f11, esc, left, right, actual) = ctx.input_mut(|i| {
            (
                i.consume_key(Modifiers::NONE, Key::F11),
                i.key_pressed(Key::Escape),
                !typing && i.key_pressed(Key::ArrowLeft),
                !typing && i.key_pressed(Key::ArrowRight),
                i.viewport().fullscreen,
            )
        });
        if let Some(fs) = actual {
            self.state.fullscreen = fs;
        }
        if f11 {
            let fs = self.state.toggle_fullscreen();
            ctx.send_viewport_cmd(ViewportCommand::Fullscreen(fs));
        }
        if esc && self.state.exit_fullscreen() {
            ctx.send_viewport_cmd(ViewportCommand::Fullscreen(false));
        }
        if left {
            self.state.step(-1);
        }
        if right {
            self.state.step(1);
        }
    }

    fn tabs(&mut self, ui: &mut egui::Ui) {
        let st = &mut self.state;
        ui.horizontal(|ui| {
            for (tab, name) in [(Tab::Strip, "ECG Strip & Beat Inspector"), (Tab::Manifold, "Non-Euclidean Manifold")] {
                let on = st.tab == tab;
                let text = RichText::new(name).color(if on { theme::TEXT } else { theme::MUTED });
                let r = ui.selectable_label(on, text);
                if on {
                    let rect = r.rect;
                    ui.painter().rect_filled(
                        egui::Rect::from_min_max(egui::pos2(rect.left(), rect.bottom() - 2.0), rect.max),
                        0.0,
                        theme::ACCENT,
                    );
                }
                if r.clicked() {
                    st.tab = tab;
                }
            }
        });
    }

    /// Draw one frame of the whole main window.
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.state.poll();
        self.keyboard(&ctx);
        let bar = egui::Frame::new().fill(theme::RAISED).inner_margin(egui::Margin::symmetric(16, 8));
        egui::Panel::top("top").frame(bar).show(ui, |ui| self.top_bar(ui));
        let line = egui::Frame::new().fill(theme::BG).inner_margin(egui::Margin::symmetric(16, 4));
        egui::Panel::bottom("status").frame(line).show(ui, |ui| self.status_line(ui));
        let side = egui::Frame::new().fill(theme::BG).inner_margin(egui::Margin::same(14));
        egui::Panel::left("sidebar")
            .frame(side)
            .resizable(true)
            .default_size(350.0)
            .min_size(290.0)
            .show(ui, |ui| sidebar::show(ui, &mut self.state));
        let tabs = egui::Frame::new().fill(theme::RAISED).inner_margin(egui::Margin::symmetric(12, 4));
        egui::Panel::top("tabs").frame(tabs).show(ui, |ui| self.tabs(ui));
        egui::CentralPanel::default().frame(egui::Frame::new().fill(theme::CANVAS)).show(ui, |ui| match self.state.tab {
            Tab::Strip => strip::show(ui, &mut self.state),
            Tab::Manifold => view::show(ui, &mut self.state),
        });
        if self.state.settings_open {
            let mut open = true;
            egui::Window::new("Settings")
                .open(&mut open)
                .anchor(egui::Align2::RIGHT_TOP, [-12.0, 56.0])
                .default_width(380.0)
                .max_height((ctx.content_rect().height() - 120.0).max(180.0))
                .collapsible(false)
                .show(&ctx, |ui| settings::show(ui, &mut self.state));
            self.state.settings_open = open;
        }
    }
}

impl eframe::App for LeoApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }
}
