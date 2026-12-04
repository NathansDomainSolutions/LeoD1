//! Long work (reading records, training, evaluating) runs here, never on the UI thread.

use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;

/// A job: gets a progress callback, returns an outcome or an error message.
pub type Job<T> = Box<dyn FnOnce(&dyn Fn(f32, &str)) -> Result<T, String> + Send>;

/// Something that happened on the worker.
pub enum Event<T> {
    /// Fraction done and what is happening.
    Progress(f32, String),
    /// The job finished.
    Done(Result<Box<T>, String>),
}

/// A single background thread slot.
pub struct Worker<T> {
    rx: Option<Receiver<Event<T>>>,
    waker: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl<T> Default for Worker<T> {
    fn default() -> Self {
        Worker { rx: None, waker: None }
    }
}

impl<T: Send + 'static> Worker<T> {
    /// Called whenever the worker has news (the GUI asks for a repaint).
    pub fn set_waker(&mut self, waker: Arc<dyn Fn() + Send + Sync>) {
        self.waker = Some(waker);
    }

    /// Is a job running?
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    /// Start a job; returns `false` if one is already running.
    pub fn start(&mut self, job: Job<T>) -> bool {
        if self.busy() {
            return false;
        }
        let (tx, rx) = channel();
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let wake = || {
                if let Some(w) = &waker {
                    w();
                }
            };
            let progress = |f: f32, what: &str| {
                let _ = tx.send(Event::Progress(f, what.to_string()));
                wake();
            };
            let result = job(&progress).map(Box::new);
            let _ = tx.send(Event::Done(result));
            wake();
        });
        self.rx = Some(rx);
        true
    }

    /// Forget the running job: its result will be thrown away, so it cannot
    /// overwrite what replaced it (a loaded state, a reset).
    // Note: the thread still runs to the end (CPU/GPU and memory stay busy
    // until then); add a cancel flag checked between stages if that matters.
    pub fn cancel(&mut self) {
        self.rx = None;
    }

    /// Everything that happened since the last poll (never blocks).
    pub fn poll(&mut self) -> Vec<Event<T>> {
        let mut out = Vec::new();
        while let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(e) => {
                    let done = matches!(e, Event::Done(_));
                    out.push(e);
                    if done {
                        self.rx = None;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    out.push(Event::Done(Err("the worker stopped unexpectedly".into())));
                    self.rx = None;
                }
            }
        }
        out
    }

    /// Block until the running job finishes (for tests and the CLI).
    pub fn wait(&mut self) -> Vec<Event<T>> {
        let mut out = Vec::new();
        while let Some(rx) = &self.rx {
            match rx.recv() {
                Ok(e) => {
                    let done = matches!(e, Event::Done(_));
                    out.push(e);
                    if done {
                        self.rx = None;
                    }
                }
                Err(_) => {
                    out.push(Event::Done(Err("the worker stopped unexpectedly".into())));
                    self.rx = None;
                }
            }
        }
        out
    }
}
