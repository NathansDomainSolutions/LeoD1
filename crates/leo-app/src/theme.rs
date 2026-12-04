//! The look: a dark, square-cornered clinical workstation in graphite greys
//! with one red accent (what Leo flags). Flat fills, thin 1-px borders, no rounding, no shadows; Segoe UI
//! for text and Consolas for numbers where Windows has them.

use eframe::egui::{self, Color32, CornerRadius, FontData, FontFamily, FontId, Shadow, Stroke, TextStyle, Theme};
use std::sync::Arc;

/// Window and panel background.
pub const BG: Color32 = Color32::from_rgb(0x1e, 0x1f, 0x22);
/// Raised surfaces: the top bar, buttons, headers.
pub const RAISED: Color32 = Color32::from_rgb(0x2a, 0x2b, 0x2f);
/// The 3-D canvas and text fields.
pub const CANVAS: Color32 = Color32::from_rgb(0x14, 0x15, 0x17);
/// Text.
pub const TEXT: Color32 = Color32::from_rgb(0xe4, 0xe4, 0xe6);
/// Secondary text (5.3:1 on the background).
pub const MUTED: Color32 = Color32::from_rgb(0x96, 0x98, 0x9e);
/// Points and lines at rest.
pub const DIM: Color32 = Color32::from_rgb(0x6e, 0x70, 0x76);
/// Thin borders and separators.
pub const BORDER: Color32 = Color32::from_rgb(0x3a, 0x3b, 0x40);
/// The accent: what is lit, selected or Leo's own.
pub const ACCENT: Color32 = Color32::from_rgb(0xf4, 0x60, 0x63);
/// The accent, darker, for fills behind text and pressed buttons.
pub const ACCENT_DARK: Color32 = Color32::from_rgb(0x8f, 0x1d, 0x22);

/// The accent with an alpha, for glows and links over the canvas.
pub fn accent_alpha(alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), alpha)
}

/// Windows fonts ahead of egui's own (which stay as fallbacks for symbols
/// such as Σ and √, and on other systems).
fn fonts() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    let dir = std::env::var_os("WINDIR").map_or_else(|| r"C:\Windows".into(), std::path::PathBuf::from).join("Fonts");
    for (name, file, family) in
        [("consolas", "consola.ttf", FontFamily::Monospace), ("segoe-ui", "segoeui.ttf", FontFamily::Proportional)]
    {
        if let Ok(bytes) = std::fs::read(dir.join(file)) {
            fonts.font_data.insert(name.into(), Arc::new(FontData::from_owned(bytes)));
            fonts.families.entry(family).or_default().insert(0, name.into());
        }
    }
    fonts
}

/// Apply the theme to every viewport.
pub fn apply(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    ctx.set_theme(Theme::Dark);
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = BG;
    v.extreme_bg_color = CANVAS;
    v.faint_bg_color = RAISED;
    v.code_bg_color = CANVAS;
    v.override_text_color = None;
    v.hyperlink_color = ACCENT;
    v.selection.bg_fill = ACCENT_DARK;
    v.selection.stroke = Stroke::new(1.0, TEXT);
    v.window_corner_radius = CornerRadius::ZERO;
    v.menu_corner_radius = CornerRadius::ZERO;
    v.window_shadow = Shadow::NONE;
    v.popup_shadow = Shadow::NONE;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.text_cursor.stroke = Stroke::new(1.5, ACCENT);
    v.slider_trailing_fill = true;
    v.striped = false;
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = CornerRadius::ZERO;
        w.expansion = 0.0;
        w.fg_stroke = Stroke::new(1.0, TEXT);
    }
    v.widgets.noninteractive.bg_fill = BG;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.inactive.bg_fill = RAISED;
    v.widgets.inactive.weak_bg_fill = RAISED;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.hovered.bg_fill = Color32::from_rgb(0x34, 0x35, 0x3a);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x34, 0x35, 0x3a);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.active.bg_fill = ACCENT_DARK;
    v.widgets.active.weak_bg_fill = ACCENT_DARK;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.open.bg_fill = RAISED;
    v.widgets.open.weak_bg_fill = RAISED;
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    ctx.set_visuals_of(Theme::Dark, v);
    ctx.style_mut_of(Theme::Dark, |s| {
        s.text_styles = [
            (TextStyle::Small, FontId::proportional(11.5)),
            (TextStyle::Body, FontId::proportional(14.5)),
            (TextStyle::Button, FontId::proportional(13.0)),
            (TextStyle::Heading, FontId::proportional(19.0)),
            (TextStyle::Monospace, FontId::monospace(12.5)),
        ]
        .into();
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.spacing.button_padding = egui::vec2(10.0, 4.0);
        s.spacing.interact_size.y = 24.0;
        s.spacing.window_margin = egui::Margin::same(10);
    });
}

/// A section heading: small caps-style label with a red rule under it.
pub fn section(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(egui::RichText::new(text.to_uppercase()).small().strong().color(MUTED));
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, ACCENT_DARK);
    ui.add_space(2.0);
}

/// Muted explanatory text.
pub fn note(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(egui::RichText::new(text.into()).small().color(MUTED));
}

/// A horizontal level bar (0–1) in the accent.
pub fn bar(ui: &mut egui::Ui, level: f32, width: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 10.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, CANVAS);
    let mut fill = rect;
    fill.set_width(rect.width() * level.clamp(0.0, 1.0));
    p.rect_filled(fill, 0.0, ACCENT);
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, BORDER), egui::StrokeKind::Inside);
}

/// ECG paper: the fine grid (1 mm: 0.04 s, 0.1 mV).
pub const GRID_MINOR: Color32 = Color32::from_rgb(0x22, 0x1f, 0x21);
/// ECG paper: the bold grid (5 mm: 0.2 s, 0.5 mV).
pub const GRID_MAJOR: Color32 = Color32::from_rgb(0x38, 0x2b, 0x2e);
/// The ECG trace.
pub const TRACE: Color32 = Color32::from_rgb(0xd8, 0xdc, 0xe2);
/// A verdict that passed: `NORMAL_SINUS`.
pub const OK: Color32 = Color32::from_rgb(0x6f, 0xb3, 0x8b);

/// One colour per wavelet band, `a4, d4, d3, d2, d1` (red is kept for
/// what the phase channel flags).
pub const BANDS: [Color32; 5] = [
    Color32::from_rgb(0x5b, 0x8d, 0xef),
    Color32::from_rgb(0x3f, 0xb9, 0xa8),
    Color32::from_rgb(0xd9, 0xa4, 0x41),
    Color32::from_rgb(0xa0, 0x7b, 0xe0),
    Color32::from_rgb(0x8a, 0x8f, 0x98),
];

/// A small filled chip with text (verdicts, badges).
pub fn chip(ui: &mut egui::Ui, text: &str, fill: Color32, fg: Color32) -> egui::Response {
    let g = ui.painter().layout_no_wrap(text.to_string(), FontId::proportional(11.0), fg);
    let (rect, resp) = ui.allocate_exact_size(g.size() + egui::vec2(12.0, 6.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 0.0, fill);
    ui.painter().galley(rect.min + egui::vec2(6.0, 3.0), g, fg);
    resp
}
