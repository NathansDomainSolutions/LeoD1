//! Everything Leo knows and shows, apart from drawing (testable without a
//! window).

use crate::session::{self, BeatDetail, Session, Source};
use crate::view::Camera;
use crate::worker::{Event, Worker};
use galileo_ecg::mitdb::{Options, BASELINE};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The centre workspace's tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    /// ECG strip and beat inspector.
    Strip,
    /// The non-Euclidean manifold in 3-D.
    Manifold,
}

/// Which beats the navigator lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// Every evaluated beat.
    All,
    /// Beats Leo flagged `ANOMALY`.
    Flagged,
    /// Beats with this annotation code.
    Label(u8),
}

/// The visible part of the ECG strip.
#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    /// Left edge, seconds.
    pub start: f64,
    /// Width, seconds.
    pub span: f64,
}

impl Default for StripView {
    fn default() -> Self {
        StripView { start: 0.0, span: 8.0 }
    }
}

impl StripView {
    /// Shortest and longest spans, seconds.
    pub const SPANS: (f64, f64) = (1.0, 120.0);

    /// Keep the view inside a record `duration` seconds long.
    pub fn clamp(&mut self, duration: f64) {
        self.span = self.span.clamp(Self::SPANS.0, Self::SPANS.1.min(duration.max(Self::SPANS.0)));
        self.start = self.start.clamp(0.0, (duration - self.span).max(0.0));
    }

    /// Centre the view on `t` seconds.
    pub fn centre_on(&mut self, t: f64, duration: f64) {
        self.start = t - self.span / 2.0;
        self.clamp(duration);
    }
}

/// The application state.
pub struct AppState {
    /// The evaluated recording on screen.
    pub session: Option<Arc<Session>>,
    /// The background thread.
    pub worker: Worker<Session>,
    /// Progress of the running job.
    pub progress: Option<(f32, String)>,
    /// The status line.
    pub status: String,
    /// Baseline `N` beats for the next evaluation.
    pub baseline: usize,
    /// Lead for the next evaluation of a WFDB record.
    pub channel: usize,
    /// Reading options for the next evaluation.
    pub options: Options,
    /// The centre tab.
    pub tab: Tab,
    /// The navigator's filter.
    pub filter: Filter,
    /// The selected beat (index into `eval.beats`).
    pub selected: Option<usize>,
    /// Its detail (raw window, heatmap, tokens).
    pub detail: Option<BeatDetail>,
    /// The ECG strip's view.
    pub strip: StripView,
    /// The manifold's camera.
    pub camera: Camera,
    /// Is the Geometry Inspector open?
    pub geometry_open: bool,
    /// Is Settings open?
    pub settings_open: bool,
    /// Should the beat list scroll to the selection?
    pub scroll_list: bool,
    /// Fullscreen?
    pub fullscreen: bool,
    /// Last error, shown until the next job.
    pub error: Option<String>,
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppState {
    /// Empty state; nothing loaded.
    pub fn new() -> Self {
        AppState {
            session: None,
            worker: Worker::default(),
            progress: None,
            status: "Ready".into(),
            baseline: BASELINE,
            channel: 0,
            options: Options::default(),
            tab: Tab::Strip,
            filter: Filter::All,
            selected: None,
            detail: None,
            strip: StripView::default(),
            camera: Camera::default(),
            geometry_open: true,
            settings_open: false,
            scroll_list: false,
            fullscreen: false,
            error: None,
        }
    }

    /// State at launch: record 119 if it is on disk, else the synthetic
    /// patient, already started on the worker.
    pub fn first_launch() -> Self {
        let mut st = AppState::new();
        st.start_default();
        st
    }

    /// Start record 119 if present, else the synthetic patient.
    pub fn start_default(&mut self) -> bool {
        match session::default_record() {
            Some(path) => self.start_wfdb(&path),
            None => self.start_synthetic(),
        }
    }

    fn start(&mut self, what: String, job: crate::worker::Job<Session>) -> bool {
        self.worker.cancel();
        self.error = None;
        self.progress = Some((0.0, what.clone()));
        self.status = what;
        self.worker.start(job)
    }

    /// Generate and evaluate the synthetic N = 1 patient.
    pub fn start_synthetic(&mut self) -> bool {
        let (baseline, opts) = (self.baseline, self.options.clone());
        self.start(
            "Running the synthetic N = 1 patient".into(),
            Box::new(move |p| session::run_synthetic(1, 2, baseline, &opts, p)),
        )
    }

    /// Load and evaluate a WFDB record (`.hea` path or base) on the current lead.
    pub fn start_wfdb(&mut self, path: &Path) -> bool {
        let (path, channel, baseline, opts) = (path.to_path_buf(), self.channel, self.baseline, self.options.clone());
        let name = path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        self.start(format!("Loading record {name}"), Box::new(move |p| session::load_wfdb(&path, channel, baseline, &opts, p)))
    }

    /// Evaluate the current source again (new lead or baseline).
    pub fn rerun(&mut self) -> bool {
        match self.session.as_ref().map(|s| s.source.clone()) {
            Some(Source::Wfdb(path)) => self.start_wfdb(&path),
            Some(Source::Synthetic { .. }) => self.start_synthetic(),
            None => self.start_default(),
        }
    }

    /// Switch leads (re-evaluates a WFDB record).
    pub fn set_channel(&mut self, channel: usize) -> bool {
        if channel == self.channel {
            return false;
        }
        self.channel = channel;
        matches!(self.session.as_ref().map(|s| &s.source), Some(Source::Wfdb(_))) && self.rerun()
    }

    /// Handle what the worker reported.
    pub fn poll(&mut self) {
        for e in self.worker.poll() {
            self.handle(e);
        }
    }

    /// Block until the running job is done (tests, screenshots).
    pub fn wait_for_worker(&mut self) {
        for e in self.worker.wait() {
            self.handle(e);
        }
    }

    fn handle(&mut self, e: Event<Session>) {
        match e {
            Event::Progress(f, what) => self.progress = Some((f, what)),
            Event::Done(Ok(s)) => {
                self.progress = None;
                let ((tp, pos), (tn, neg)) = s.eval.sens_spec();
                self.status = format!(
                    "{} · lead {} · {} beats read in {:.1} s · sensitivity {tp}/{pos} · specificity {tn}/{neg}",
                    s.name,
                    s.lead(),
                    s.eval.beats.len(),
                    s.seconds
                );
                self.channel = s.channel;
                self.baseline = s.baseline;
                self.install(Arc::new(*s));
            }
            Event::Done(Err(msg)) => {
                self.progress = None;
                self.status = msg.clone();
                self.error = Some(msg);
            }
        }
    }

    /// Show a session: select its first flagged beat (else its first beat).
    pub fn install(&mut self, s: Arc<Session>) {
        let first = s.eval.beats.iter().position(|b| !b.flagged.is_empty()).or((!s.eval.beats.is_empty()).then_some(0));
        self.session = Some(s);
        self.filter = Filter::All;
        self.selected = None;
        self.detail = None;
        self.strip = StripView::default();
        self.camera.reset();
        if let Some(i) = first {
            self.select(i);
        }
    }

    /// Select beat `i`: compute its heatmap and bring it into the strip.
    pub fn select(&mut self, i: usize) {
        let Some(s) = self.session.clone() else { return };
        let Some(b) = s.eval.beats.get(i) else { return };
        self.selected = Some(i);
        self.detail = s.detail(i);
        let t = b.sample as f64 / s.record.fs;
        if t < self.strip.start + 0.1 * self.strip.span || t > self.strip.start + 0.9 * self.strip.span {
            self.strip.centre_on(t, s.duration());
        }
        self.scroll_list = true;
    }

    /// Beats the navigator lists under the current filter.
    pub fn filtered(&self) -> Vec<usize> {
        let Some(s) = &self.session else { return Vec::new() };
        s.eval
            .beats
            .iter()
            .enumerate()
            .filter(|(_, b)| match self.filter {
                Filter::All => true,
                Filter::Flagged => !b.flagged.is_empty(),
                Filter::Label(c) => b.code == c,
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Change the filter; the selection is kept if it still shows, else the
    /// first listed beat is selected.
    pub fn set_filter(&mut self, f: Filter) {
        self.filter = f;
        let list = self.filtered();
        if !self.selected.is_some_and(|i| list.contains(&i)) {
            if let Some(&i) = list.first() {
                self.select(i);
            }
        }
        self.scroll_list = true;
    }

    /// Step to the next (`+1`) or previous (`−1`) listed beat.
    pub fn step(&mut self, dir: i32) {
        let list = self.filtered();
        if list.is_empty() {
            return;
        }
        let at = self.selected.and_then(|s| list.iter().position(|&i| i == s));
        let k = match at {
            Some(k) => (k as i64 + dir as i64).clamp(0, list.len() as i64 - 1) as usize,
            None => 0,
        };
        self.select(list[k]);
    }

    /// Toggle fullscreen; returns the new state.
    pub fn toggle_fullscreen(&mut self) -> bool {
        self.fullscreen = !self.fullscreen;
        self.fullscreen
    }

    /// Leave fullscreen; `true` if it was on.
    pub fn exit_fullscreen(&mut self) -> bool {
        std::mem::replace(&mut self.fullscreen, false)
    }
}

/// Ask for a `.hea` file.
pub fn pick_record() -> Option<PathBuf> {
    rfd::FileDialog::new().set_title("Open WFDB record").add_filter("WFDB header", &["hea"]).pick_file()
}
