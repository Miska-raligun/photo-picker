//! photo-pick HTTP server (M4.2).
//!
//! Exposes a small axum-backed API for triggering scans and polling their
//! status, plus a single-page HTML UI. Pipeline work runs in a blocking task
//! pool so the async runtime stays responsive.

pub mod app;
pub mod assets;
pub mod config;
pub mod decisions;
pub mod handlers;
pub mod review;
pub mod state;
pub mod style;

pub use app::router;
pub use state::{AppState, RunRecord, RunStatus};
pub mod companion;
