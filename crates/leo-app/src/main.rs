#![forbid(unsafe_code)]
// No console window behind the GUI in Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
//! `leo`: the Leo N = 1 ECG workstation.

use eframe::egui;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Leo — N=1 ECG Workstation")
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([1024.0, 640.0]),
        ..Default::default()
    };
    eframe::run_native("Leo", options, Box::new(|cc| Ok(Box::new(leo_app::gui::LeoApp::new(cc)))))
}
