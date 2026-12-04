#![forbid(unsafe_code)]
// Plain index loops mirror the maths; keep them readable.
#![allow(clippy::needless_range_loop)]
#![deny(missing_docs)]
//! Leo: the N = 1 ECG workstation on the galileo-signal Hebbian core.
//! State ([`app::AppState`]) is kept apart from drawing so that it can be
//! tested without a window; all loading, single-pass training and
//! evaluation run on the background [`worker`].

pub mod app;
pub mod gui;
pub mod session;
pub mod settings;
pub mod sidebar;
pub mod strip;
pub mod theme;
pub mod view;
pub mod worker;
